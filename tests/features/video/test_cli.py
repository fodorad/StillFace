"""Tests of the ``stillface video`` commands: status, pause / resume, supervise, run with fakes."""

import argparse
import tempfile
import unittest
from pathlib import Path

from stillface.config import DatasetPaths
from stillface.features.video.cli import (
    EXIT_PAUSED,
    analysed_sessions,
    ordered_sessions,
    run_video,
    status_rows,
    summarize,
    supervise,
)
from stillface.features.video.config import DEFAULT_CONFIG_PATH, load_video_config
from stillface.features.video.frames import FrameMap, save_frame_map
from stillface.features.video.store import Claim, Manifest, SessionStore
from tests.features.video.fakes import FakeModel, FakeSource


class CliCase(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.paths = DatasetPaths(self.root / "raw", self.root / "out")
        self.counts: dict[Path, tuple[float, int]] = {}
        for sid in ("585803", "111111"):
            folder = self.root / "raw" / "Sessions" / sid / "processed"
            folder.mkdir(parents=True)
            clip = folder / "baby_play.mp4"
            clip.touch()
            self.counts[clip] = (60.0, 240)
            save_frame_map(
                FrameMap(60.0, 240, 60.0),
                SessionStore(self.paths.video_dir, sid).frames_path("baby_play"),
            )

        self.config_path = self.root / "video.toml"
        text = DEFAULT_CONFIG_PATH.read_text().replace(
            "disk_reserve_gb = 20.0", "disk_reserve_gb = 0.0"
        )
        self.config_path.write_text(text)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def args(self, command: str, **extra: object) -> argparse.Namespace:
        values = {
            "command": command,
            "level": "2hz",
            "session_id": None,
            "config": self.config_path,
            "steps": None,
        }
        values.update(extra)
        return argparse.Namespace(**values)


class TestCommands(CliCase):
    def test_sessions_without_metadata_are_all_folders_first_sessions_first(self) -> None:
        self.assertEqual(analysed_sessions(self.paths, "Analysis"), ["111111", "585803"])
        order = ordered_sessions(self.paths, load_video_config(), None)
        self.assertEqual(order, ["585803", "111111"])
        self.assertEqual(ordered_sessions(self.paths, load_video_config(), ["111111"]), ["111111"])

    def test_run_with_fakes_then_status(self) -> None:
        models = [FakeModel("anchors", anchor=True), FakeModel("pose")]
        code = run_video(
            self.args("run"), self.paths, lambda config: models, lambda: FakeSource(self.counts)
        )
        self.assertEqual(code, 0)
        rows = status_rows(self.paths.video_dir, ["585803", "111111"], "2hz")
        self.assertEqual([r["status"] for r in rows], ["done", "done"])
        self.assertIn("done 2", summarize(rows))
        self.assertEqual(run_video(self.args("status"), self.paths), 0)

    def test_steps_filter_and_unknown_level(self) -> None:
        models = [FakeModel("anchors", anchor=True), FakeModel("pose")]
        run_video(
            self.args("run", steps=["anchors"]),
            self.paths,
            lambda config: models,
            lambda: FakeSource(self.counts),
        )
        self.assertEqual(models[1].calls, [])
        self.assertEqual(run_video(self.args("run", level="7hz"), self.paths), 2)

    def test_pause_and_resume(self) -> None:
        self.assertEqual(run_video(self.args("pause"), self.paths), 0)
        self.assertTrue((self.paths.video_dir / "PAUSE").exists())
        models = [FakeModel("anchors", anchor=True)]
        code = run_video(
            self.args("run"), self.paths, lambda config: models, lambda: FakeSource(self.counts)
        )
        self.assertEqual(code, EXIT_PAUSED)
        run_video(self.args("resume"), self.paths)
        self.assertFalse((self.paths.video_dir / "PAUSE").exists())

    def test_status_shows_running_failed_and_eta(self) -> None:
        store = SessionStore(self.paths.video_dir, "585803")
        claim = Claim.acquire(store.root / "claim.json", 60)
        manifest = Manifest("111111")
        manifest.levels["2hz"] = {"status": "done", "seconds": 3600.0, "unavailable": ["blink"]}
        manifest.save(SessionStore(self.paths.video_dir, "111111").root / "manifest.json")
        rows = status_rows(self.paths.video_dir, ["585803", "111111"], "2hz")
        self.assertEqual([r["status"] for r in rows], ["running", "done"])
        self.assertEqual(rows[1]["unavailable"], "blink")
        self.assertIn("ETA 1.0 h", summarize(rows))
        claim.release()


class TestSupervise(CliCase):
    def supervise_args(self) -> argparse.Namespace:
        return argparse.Namespace(level="2hz", config=DEFAULT_CONFIG_PATH, wait=0.0, max_restarts=3)

    def test_restarts_after_crashes_until_done(self) -> None:
        codes = iter([1, -9, 0])
        launched: list[list[str]] = []
        code = supervise(
            self.supervise_args(),
            self.paths,
            lambda cmd: launched.append(cmd) or next(codes),
            lambda s: None,
        )
        self.assertEqual((code, len(launched)), (0, 3))
        self.assertIn("run", launched[0])

    def test_stops_on_pause_and_gives_up_after_the_limit(self) -> None:
        self.assertEqual(
            supervise(self.supervise_args(), self.paths, lambda cmd: EXIT_PAUSED, lambda s: None),
            EXIT_PAUSED,
        )
        self.paths.video_dir.mkdir(parents=True, exist_ok=True)
        (self.paths.video_dir / "PAUSE").touch()
        self.assertEqual(
            supervise(self.supervise_args(), self.paths, lambda cmd: 1, lambda s: None), EXIT_PAUSED
        )
        (self.paths.video_dir / "PAUSE").unlink()
        calls: list[int] = []
        self.assertEqual(
            supervise(
                self.supervise_args(), self.paths, lambda cmd: calls.append(1) or 1, lambda s: None
            ),
            1,
        )
        self.assertEqual(len(calls), 4)


if __name__ == "__main__":
    unittest.main()
