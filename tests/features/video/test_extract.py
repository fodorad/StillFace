"""Tests of the resumable extraction scheduler, with fake models and a fake frame source."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from stillface.config import DatasetPaths
from stillface.features.video.config import RunConfig, VideoConfig
from stillface.features.video.extract import (
    BUSY,
    DONE,
    FAILED,
    NO_SPACE,
    PAUSED,
    Extractor,
    camera_setup,
    nearest_anchor,
    session_order,
)
from stillface.features.video.frames import Clip, FrameMap, save_frame_map
from stillface.features.video.models import dependency_order
from stillface.features.video.store import Claim, Manifest, SessionStore
from tests.features.video.fakes import FakeModel, FakeSource

CLIPS = {"baby_play": FrameMap(60.0, 600, 60.0), "door_play": FrameMap(60.0, 600, 25.0, 1.0)}


def chain(**overrides: dict) -> list[FakeModel]:
    """Anchor + a two-step chain, as the real pipeline: anchors -> pose -> gaze."""
    return [
        FakeModel("anchors", anchor=True, **overrides.get("anchors", {})),
        FakeModel("pose", **overrides.get("pose", {})),
        FakeModel("gaze", requires=("pose",), **overrides.get("gaze", {})),
    ]


class ExtractCase(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.paths = DatasetPaths(self.root / "raw", self.root / "out")
        self.config = VideoConfig(run=RunConfig(chunk_frames=50, disk_reserve_gb=0.0))
        self.counts: dict[Path, tuple[float, int]] = {}
        for sid in ("1", "2"):
            self.make_session(sid)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def make_session(self, sid: str, clips: dict[str, FrameMap] = CLIPS) -> None:
        folder = self.root / "raw" / "Sessions" / sid / "processed"
        folder.mkdir(parents=True, exist_ok=True)
        store = SessionStore(self.video_root(), sid)
        for key, frame_map in clips.items():
            (folder / f"{key}.mp4").touch()
            self.counts[folder / f"{key}.mp4"] = (frame_map.processed_fps, frame_map.n_frames)
            save_frame_map(frame_map, store.frames_path(key))

    def video_root(self, name: str = "video") -> Path:
        return self.root / name

    def extractor(self, models: list[FakeModel], root: Path | None = None, **kwargs) -> Extractor:
        return Extractor(
            self.paths,
            root or self.video_root(),
            self.config,
            models,
            FakeSource(self.counts),
            "sha",
            **kwargs,
        )

    def raw(self, root: Path, sid: str, step: str, key: str) -> pd.DataFrame:
        return SessionStore(root, sid).read(step, key)


class TestAddedStep(ExtractCase):
    def test_a_step_added_to_a_finished_level_survives_an_interruption(self) -> None:
        self.extractor(chain()[:2]).run("10hz", ["1"])
        broken = chain(gaze={"fail_after": 1})
        broken[2].run = self.killed(broken[2].run)  # a kill, not an error the run could record
        with self.assertRaises(KeyboardInterrupt):
            self.extractor(broken).run("10hz", ["1"])
        again = self.extractor(chain())
        self.assertFalse(again.is_complete("1", "10hz"))
        self.assertEqual([r.status for r in again.run("10hz", ["1"])], [DONE])
        store = SessionStore(self.video_root(), "1")
        for key in CLIPS:
            self.assertEqual(store.done("gaze", key), store.done("pose", key))

    @staticmethod
    def killed(run):
        def wrapped(frames, context):
            try:
                return run(frames, context)
            except RuntimeError as error:
                raise KeyboardInterrupt from error

        return wrapped


class TestInvariance(ExtractCase):
    def assert_same_raw(self, first: Path, second: Path) -> None:
        for sid in ("1", "2"):
            for step in ("anchors", "pose", "gaze"):
                for key in CLIPS:
                    pd.testing.assert_frame_equal(
                        self.raw(first, sid, step, key), self.raw(second, sid, step, key)
                    )

    def test_sparse_then_dense_equals_dense(self) -> None:
        sparse = self.extractor(chain())
        self.assertEqual({r.status for r in sparse.run("2hz", ["1", "2"])}, {DONE})
        self.assertEqual({r.status for r in sparse.run("10hz", ["1", "2"])}, {DONE})
        for sid in ("1", "2"):
            self.make_session(sid)  # same frame maps under the second root
            store_a, store_b = (
                SessionStore(self.video_root(), sid),
                SessionStore(self.video_root("direct"), sid),
            )
            for key in CLIPS:
                store_b.frames_path(key).parent.mkdir(parents=True, exist_ok=True)
                store_b.frames_path(key).write_text(store_a.frames_path(key).read_text())
        direct = self.extractor(chain(), root=self.video_root("direct"))
        direct.run("10hz", ["1", "2"])
        self.assert_same_raw(self.video_root(), self.video_root("direct"))

    def test_densifying_computes_only_new_frames(self) -> None:
        models = chain()
        extractor = self.extractor(models)
        extractor.run("2hz", ["1"])
        first = sum(len(c) for c in models[1].calls)
        extractor.run("10hz", ["1"])
        total = sum(len(c) for c in models[1].calls)
        grid = self.config.grid
        self.assertEqual(first, sum(len(m.level_frames("2hz", grid)) for m in CLIPS.values()))
        self.assertEqual(total, sum(len(m.level_frames("10hz", grid)) for m in CLIPS.values()))

    def test_cpu_bound_steps_give_the_same_output_and_feed_their_dependents(self) -> None:
        cpu = chain()
        cpu[1].cpu_bound = True  # pose in a worker thread; gaze needs it and must wait
        self.extractor(cpu).run("10hz", ["1"])
        self.make_session("1")
        root = self.video_root("serial")
        for key in CLIPS:
            source = SessionStore(self.video_root(), "1").frames_path(key)
            target = SessionStore(root, "1").frames_path(key)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(source.read_text())
        self.extractor(chain(), root=root).run("10hz", ["1"])
        for step in ("pose", "gaze"):
            for key in CLIPS:
                pd.testing.assert_frame_equal(
                    self.raw(self.video_root(), "1", step, key), self.raw(root, "1", step, key)
                )

    def test_native_level_uses_canonical_frames_only(self) -> None:
        models = chain()
        self.extractor(models).run("native", ["1"])
        door = SessionStore(self.video_root(), "1").done("pose", "door_play")
        self.assertEqual(
            door, set(CLIPS["door_play"].level_frames("native", self.config.grid).tolist())
        )
        self.assertLess(len(door), 600 * 25 / 60 + 2)


class TestResume(ExtractCase):
    def test_crash_then_resume_computes_only_the_rest(self) -> None:
        crashing = chain(gaze={"fail_after": 2})
        result = self.extractor(crashing).run("10hz", ["1"])[0]
        self.assertEqual(result.status, FAILED)
        manifest = Manifest.load(SessionStore(self.video_root(), "1").root / "manifest.json", "1")
        self.assertIn("simulated crash", manifest.errors[0]["error"])
        healthy = chain()
        self.assertEqual(self.extractor(healthy).run("10hz", ["1"])[0].status, DONE)
        self.assertEqual(healthy[0].calls, [])  # anchors were complete
        manifest = Manifest.load(SessionStore(self.video_root(), "1").root / "manifest.json", "1")
        self.assertTrue(manifest.levels["10hz"]["platform"].strip())  # which machine computed it
        for step in (1, 2):
            before = [f for call in crashing[step].calls for f in call]
            after = [f for call in healthy[step].calls for f in call]
            self.assertEqual(
                len(before) + len(after),
                sum(len(m.level_frames("10hz", self.config.grid)) for m in CLIPS.values()),
            )

    def test_failed_session_is_retried_once_at_the_end_of_the_pass(self) -> None:
        flaky = chain(gaze={"fail_after": 1})
        results = self.extractor(flaky).run("2hz", ["1", "2"])
        self.assertEqual([r.session for r in results], ["1", "2", "1", "2"])
        self.assertEqual(results[0].status, FAILED)

    def test_finished_session_is_skipped(self) -> None:
        models = chain()
        self.extractor(models).run("2hz", ["1"])
        again = chain()
        self.extractor(again).run("2hz", ["1"])
        self.assertEqual(again[1].calls, [])

    def test_unavailable_step_is_filled_later_without_recomputing_others(self) -> None:
        first = chain(gaze={"available": False})
        result = self.extractor(first).run("2hz", ["1"])[0]
        self.assertEqual((result.status, result.unavailable), (DONE, ["gaze"]))
        second = chain()
        self.extractor(second).run("2hz", ["1"])
        self.assertEqual(second[1].calls, [])
        self.assertGreater(len(second[2].calls), 0)

    def test_step_enabled_later_is_filled_for_finished_sessions(self) -> None:
        self.extractor(chain()[:2]).run("2hz", ["1"])
        later = chain()
        self.extractor(later).run("2hz", ["1"])
        self.assertEqual(later[1].calls, [])
        self.assertGreater(len(later[2].calls), 0)

    def test_identity_change_recomputes_the_step_and_its_dependents(self) -> None:
        self.extractor(chain()).run("2hz", ["1"])
        changed = chain(pose={"version": "2"})
        self.extractor(changed).run("2hz", ["1"])
        self.assertEqual(changed[0].calls, [])
        self.assertGreater(len(changed[1].calls), 0)
        self.assertGreater(len(changed[2].calls), 0)
        self.assertTrue((SessionStore(self.video_root(), "1").root / "stale").exists())

    def test_pause_stops_after_the_chunk_and_resumes(self) -> None:
        root = self.video_root()
        root.mkdir(parents=True, exist_ok=True)

        class PausingModel(FakeModel):
            def run(inner, frames, context):  # noqa: N805 - test helper
                (root / "PAUSE").touch()
                return super().run(frames, context)

        models = [FakeModel("anchors", anchor=True), PausingModel("pose")]
        results = self.extractor(models).run("10hz", ["1", "2"])
        self.assertEqual([r.status for r in results], [PAUSED])
        self.assertFalse((SessionStore(root, "1").root / "claim.json").exists())
        (root / "PAUSE").unlink()
        results = self.extractor(chain()).run("10hz", ["1", "2"])
        self.assertEqual([r.status for r in results], [DONE, DONE])

    def test_busy_session_is_left_alone(self) -> None:
        store = SessionStore(self.video_root(), "1")
        claim = Claim.acquire(store.root / "claim.json", 60)
        self.assertEqual(self.extractor(chain()).run("2hz", ["1"])[0].status, BUSY)
        claim.release()

    def test_disk_reserve_stops_the_run(self) -> None:
        self.config = VideoConfig(run=RunConfig(disk_reserve_gb=1e9))
        self.assertEqual(self.extractor(chain()).run("2hz", ["1"])[0].status, NO_SPACE)

    def test_after_session_hook_runs_for_finished_sessions(self) -> None:
        seen: list[str] = []
        self.extractor(chain(), after_session=seen.append).run("2hz", ["1", "2"])
        self.assertEqual(seen, ["1", "2"])

    def test_model_returning_wrong_count_fails_the_clip(self) -> None:
        class Short(FakeModel):
            def run(inner, frames, context):  # noqa: N805 - test helper
                return super().run(frames, context)[:-1]

        result = self.extractor([FakeModel("anchors", anchor=True), Short("pose")]).run(
            "2hz", ["1"]
        )[0]
        self.assertEqual(result.status, FAILED)


class TestOrderAndHelpers(unittest.TestCase):
    def test_order_puts_first_sessions_first_and_interleaves_strata(self) -> None:
        setups = {
            "a": "4cam",
            "b": "4cam",
            "c": "4cam",
            "d": "window_only",
            "e": "close_only",
            "f": "4cam",
        }
        order = session_order(setups, first=("c", "zz"), seed=11)
        self.assertEqual(order[0], "c")
        self.assertEqual(sorted(order), sorted(setups))
        self.assertEqual({setups[s] for s in order[1:4]}, {"4cam", "window_only", "close_only"})
        self.assertEqual(order, session_order(setups, first=("c",), seed=11))

    def test_camera_setup(self) -> None:
        def clips(*cams: str) -> list[Clip]:
            return [Clip("1", c, "play", Path(f"{c}.mp4")) for c in cams]

        self.assertEqual(camera_setup(clips("mother", "baby", "window", "door")), "4cam")
        self.assertEqual(camera_setup(clips("window_1", "window_2")), "window_only")
        self.assertEqual(camera_setup(clips("baby", "door")), "other")

    def test_nearest_anchor_at_or_before_else_after(self) -> None:
        anchors = np.array([30, 60])
        self.assertEqual(
            nearest_anchor(anchors, np.array([0, 30, 45, 90])).tolist(), [30, 30, 30, 60]
        )

    def test_dependency_order_and_errors(self) -> None:
        models = [
            FakeModel("gaze", requires=("pose",)),
            FakeModel("pose"),
            FakeModel("anchors", anchor=True),
        ]
        self.assertEqual([m.name for m in dependency_order(models)], ["anchors", "pose", "gaze"])
        with self.assertRaises(ValueError):
            dependency_order([FakeModel("gaze", requires=("pose",))])
        with self.assertRaises(ValueError):
            dependency_order([FakeModel("a", requires=("b",)), FakeModel("b", requires=("a",))])


if __name__ == "__main__":
    unittest.main()
