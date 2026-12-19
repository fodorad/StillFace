"""Tests of clip discovery, native-frame detection and the nested level grids."""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from stillface.config import DatasetPaths
from stillface.features.video.config import GridConfig
from stillface.features.video.frames import (
    NATIVE,
    FrameMap,
    build_frame_map,
    discover_clips,
    fit_native_rate,
    grey_diffs,
    load_frame_map,
    save_frame_map,
)
from tests.features.video.fakes import FakeSource
from tests.helpers import make_video

GRID = GridConfig()


def repeat_diffs(n: int, native: float, fps: float, offset: float, seed: int = 0) -> np.ndarray:
    """Frame changes of a clip that repeats frames: tiny noise on repeats, larger on new frames."""
    rng = np.random.default_rng(seed)
    index = np.arange(n, dtype=np.float64)
    repeat = np.diff(np.floor((index + offset) * native / fps)) == 0
    return np.where(repeat, rng.uniform(0.03, 0.09, n - 1), rng.uniform(0.15, 0.4, n - 1))


class TestFitNativeRate(unittest.TestCase):
    def test_door_camcorder_25_in_60(self) -> None:
        rate, offset, contrast = fit_native_rate(repeat_diffs(3600, 25, 60, 1.0), 60.0)
        self.assertEqual(rate, 25.0)
        self.assertGreater(contrast, 2.0)
        truth = FrameMap(60.0, 3600, 25.0, 1.0)
        fitted = FrameMap(60.0, 3600, rate, offset)
        np.testing.assert_array_equal(fitted.canonical(), truth.canonical())

    def test_window_camcorder_50_in_60(self) -> None:
        rate, offset, _ = fit_native_rate(repeat_diffs(3600, 50, 60, 0.5), 60.0)
        self.assertEqual(rate, 50.0)
        np.testing.assert_array_equal(
            FrameMap(60.0, 3600, rate, offset).canonical(),
            FrameMap(60.0, 3600, 50.0, 0.5).canonical(),
        )

    def test_door_25_in_50(self) -> None:
        rate, _, _ = fit_native_rate(repeat_diffs(3000, 25, 50, 0.0), 50.0)
        self.assertEqual(rate, 25.0)

    def test_phone_without_repeats_keeps_every_frame(self) -> None:
        diffs = np.random.default_rng(3).uniform(0.1, 0.4, 3599)
        rate, offset, contrast = fit_native_rate(diffs, 60.0)
        self.assertEqual((rate, offset), (60.0, 0.0))
        self.assertLess(contrast, 1.6)


class TestFrameMap(unittest.TestCase):
    def test_canonical_points_to_first_repeat(self) -> None:
        canonical = FrameMap(60.0, 12, 25.0, 0.0).canonical()
        self.assertTrue(np.all(canonical <= np.arange(12)))
        self.assertEqual(len(np.unique(canonical)), 5)

    def test_levels_are_nested_for_60_and_50_fps(self) -> None:
        for frame_map in (
            FrameMap(60.0, 3721, 25.0, 1.0),
            FrameMap(50.0, 2950, 50.0),
            FrameMap(60.0, 3600, 60.0),
        ):
            two = set(frame_map.level_frames("2hz", GRID))
            ten = set(frame_map.level_frames("10hz", GRID))
            native = set(frame_map.level_frames(NATIVE, GRID))
            self.assertTrue(two < ten < native)

    def test_level_step_follows_the_processed_rate(self) -> None:
        self.assertEqual(list(FrameMap(60.0, 61, 60.0).level_frames("2hz", GRID)), [0, 30, 60])
        self.assertEqual(list(FrameMap(50.0, 51, 50.0).level_frames("2hz", GRID)), [0, 25, 50])

    def test_native_level_has_one_frame_per_native_frame(self) -> None:
        self.assertEqual(len(FrameMap(60.0, 600, 25.0).level_frames(NATIVE, GRID)), 250)

    def test_non_divisible_rate_is_an_error(self) -> None:
        with self.assertRaises(ValueError):
            FrameMap(25.0, 100, 25.0).level_frames("10hz", GRID)
        with self.assertRaises(ValueError):
            FrameMap(60.0, 100, 60.0).level_frames("5hz", GRID)

    def test_nominal_rate_snaps_average_rates(self) -> None:
        from stillface.features.video.frames import nominal_rate

        self.assertEqual(nominal_rate(59.965), 60.0)
        self.assertEqual(nominal_rate(50.02), 50.0)
        with self.assertRaises(ValueError):
            nominal_rate(30.0)

    def test_json_round_trip(self) -> None:
        frame_map = FrameMap(60.0, 3721, 25.0, 1.0, 9.73)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "frames" / "door_play.json"
            save_frame_map(frame_map, path)
            self.assertEqual(load_frame_map(path), frame_map)


class TestOnRealFiles(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_discover_skips_the_baseline_mother_camera_and_finds_split_windows(self) -> None:
        processed = self.root / "raw" / "Sessions" / "1" / "processed"
        for name in (
            "mother_baseline",
            "baby_baseline",
            "mother_play",
            "window_1_play",
            "window_2_play",
        ):
            processed.mkdir(parents=True, exist_ok=True)
            (processed / f"{name}.mp4").touch()
        paths = DatasetPaths(self.root / "raw", self.root / "out")
        clips = discover_clips(paths, "1", skip_baseline_cameras=("mother",))
        self.assertEqual(
            [c.key for c in clips],
            ["baby_baseline", "mother_play", "window_1_play", "window_2_play"],
        )

    def test_warm_file_cache_reads_the_whole_file(self) -> None:
        from stillface.features.video.frames import warm_file_cache

        path = self.root / "big.bin"
        path.write_bytes(b"x" * 100_000)
        warm_file_cache(path, block=4096)

    def test_build_frame_map_on_a_synthetic_clip(self) -> None:
        clip = make_video(self.root / "clip.mp4", seconds=2.0, fps=60, audio=False)
        diffs = grey_diffs(clip, (16, 9), max_frames=1000)
        self.assertEqual(len(diffs), 119)
        frame_map = build_frame_map(clip, GRID, FakeSource({clip: (60.0, 120)}))
        self.assertEqual((frame_map.processed_fps, frame_map.n_frames), (60.0, 120))


if __name__ == "__main__":
    unittest.main()
