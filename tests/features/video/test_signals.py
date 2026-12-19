"""Tests of the derived per-session signal table and its legend, on a synthetic raw store."""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from stillface.features.video.config import VideoConfig
from stillface.features.video.frames import FrameMap, save_frame_map
from stillface.features.video.signals import (
    legend,
    session_signals,
    write_session_signals,
)
from stillface.features.video.store import SessionStore

NAN = float("nan")


def rotation(deg: float) -> list[float]:
    a = np.radians(deg)
    return (
        np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
        .reshape(-1)
        .tolist()
    )


def write_clip(store: SessionStore, key: str, frames: list[int], baby_on_mother: bool) -> None:
    n = len(frames)
    pose = [
        {
            "width": 1920,
            "height": 1080,
            "persons": [],
            "baby.head": [900, 500, 1000, 600],
            "mother.head": [300, 200, 420, 320],
            "baby.box": [850, 450, 1100, 900],
            "mother.box": [200, 150, 600, 1000],
            "mother.hand_left": [NAN] * 4,
            "mother.hand_right": [NAN] * 4,
            "baby.hand_left": [NAN] * 4,
            "baby.hand_right": [NAN] * 4,
            "baby.head_size": 60.0,
            "mother.head_size": 80.0,
        }
        for _ in frames
    ]
    peak = (360 / 1920, 260 / 1080) if baby_on_mother else (0.95, 0.95)
    gaze = [
        {
            "baby.peak_x": peak[0],
            "baby.peak_y": peak[1],
            "baby.inout": 0.9,
            "mother.peak_x": 950 / 1920,
            "mother.peak_y": 550 / 1080,
            "mother.inout": 0.9,
        }
        for _ in frames
    ]
    heads = [{"baby.rotation": rotation(5 * k), "mother.rotation": rotation(0.0)} for k in range(n)]
    faces = [
        {"baby.face": [910, 510, 990, 590], "mother.face": [310, 210, 410, 310]} for _ in frames
    ]
    stability = [
        {"corner": 1.0, "dx": 0.0, "dy": 0.0, "scale": 1.0, "inliers": 100.0} for _ in frames
    ]
    for step, records in (
        ("pose", pose),
        ("gazelle", gaze),
        ("headpose360", heads),
        ("faces", faces),
        ("stability", stability),
    ):
        store.write_part(step, key, frames, records)


class TestSignals(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.store = SessionStore(self.root, "1")
        self.config = VideoConfig()
        for camera, on_mother in (("window", True), ("door", False)):
            key = f"{camera}_play"
            save_frame_map(FrameMap(60.0, 600, 60.0), self.store.frames_path(key))
            write_clip(self.store, key, list(range(0, 600, 30)), on_mother)
        save_frame_map(FrameMap(60.0, 600, 60.0), self.store.frames_path("window_baseline"))
        write_clip(self.store, "window_baseline", list(range(0, 600, 30)), False)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_session_table_columns_labels_fusion_and_speed(self) -> None:
        table = session_signals(
            self.root, "1", {"play": ["window", "door"], "baseline": ["window"]}, "2hz", self.config
        )
        play = table[table.phase == "play"]
        self.assertEqual(len(play), 20)
        self.assertEqual(set(play["vfoa.label.baby.window"]), {"mother_face"})
        self.assertEqual(set(play["vfoa.label.baby.door"]), {"environment"})
        self.assertEqual(set(play["vfoa.label.mother.window"]), {"baby"})
        self.assertIn("vfoa.agreement.baby.fused", play)
        self.assertEqual(set(play["vfoa.n_cameras.baby.fused"]), {2})
        self.assertTrue(set(play["vfoa.mutual.dyad.fused"]) <= {True, False})
        self.assertAlmostEqual(
            float(play["headpose360.speed.baby.window"].dropna().iloc[0]), 10.0, places=4
        )
        baseline = table[table.phase == "baseline"]
        self.assertTrue(baseline["vfoa.label.mother.window"].isna().all())
        path = write_session_signals(self.root, "1", table, "2hz")
        self.assertTrue(path.exists())

    def test_disabled_steps_are_left_out_of_the_table(self) -> None:
        from stillface.features.video.config import RunConfig

        self.store.write_part(
            "l2cs", "window_play", list(range(0, 600, 30)), [{"baby.gaze_yaw": 0.0}] * 20
        )
        full = session_signals(self.root, "1", {"play": ["window"]}, "2hz", self.config)
        self.assertIn("l2cs.gaze_yaw.baby.window", full)
        lean = VideoConfig(run=RunConfig(disabled_steps=("l2cs", "blink")))
        table = session_signals(self.root, "1", {"play": ["window"]}, "2hz", lean)
        self.assertNotIn("l2cs.gaze_yaw.baby.window", table)

    def test_missing_clips_give_an_empty_table(self) -> None:
        self.assertTrue(
            session_signals(self.root, "1", {"play": ["mother"]}, "2hz", self.config).empty
        )

    def test_legend_describes_every_column(self) -> None:
        columns = [
            "session",
            "phase",
            "time_s",
            "gazelle.inout.baby.window",
            "vfoa.label.baby.fused",
            "stability.moving.scene.door",
        ]
        table = legend(columns, "2hz")
        self.assertEqual(list(table.signal), columns)
        text = dict(zip(table.signal, table.description, strict=True))
        self.assertIn("continuous", text["gazelle.inout.baby.window"])
        self.assertIn("thresholded", text["vfoa.label.baby.fused"])
        self.assertIn("fused over cameras", text["vfoa.label.baby.fused"])
        self.assertIn("2hz grid", text["stability.moving.scene.door"])


if __name__ == "__main__":
    unittest.main()
