"""Tests of the model-free parts of the real adapters and of the registry (no model weights).

The model calls themselves are checked by ``make video-contract`` in the video environment.
"""

import unittest

import cv2
import numpy as np

from stillface.features.video.adapters import (
    AnchorStep,
    BlinkStep,
    GazelleStep,
    StabilityStep,
    _box,
    _flat,
    _importable,
    _unflat,
    _version,
    torch_device,
)
from stillface.features.video.config import VideoConfig
from stillface.features.video.models import dependency_order
from stillface.features.video.registry import STEPS, build_models


def textured(width: int = 1920, height: int = 1080, seed: int = 0) -> np.ndarray:
    """A random, feature-rich RGB scene."""
    rng = np.random.default_rng(seed)
    small = rng.integers(0, 255, (height // 8, width // 8, 3), dtype=np.uint8)
    return cv2.resize(small, (width, height), interpolation=cv2.INTER_NEAREST)


class TestHelpers(unittest.TestCase):
    def test_box_flat_unflat(self) -> None:
        self.assertEqual(_box([1, 2, 3, 4]), [1.0, 2.0, 3.0, 4.0])
        self.assertIsNone(_box([1, 2, float("nan"), 4]))
        self.assertIsNone(_box(None))
        self.assertIsNone(_box([1, 2, 3]))
        flat = _flat([[1, 2, 3, 4, 0.5], [5, 6, 7, 8, 0.9]])
        self.assertEqual(_unflat(flat, 5), [[1, 2, 3, 4, 0.5], [5, 6, 7, 8, 0.9]])
        self.assertEqual(_unflat([], 5), [])
        self.assertEqual(_unflat(None, 5), [])

    def test_versions_and_imports(self) -> None:
        self.assertEqual(_version("surely-not-installed-package"), "missing")
        self.assertNotEqual(_version("numpy"), "missing")
        self.assertTrue(_importable("numpy"))
        self.assertFalse(_importable("surely_not_installed_module"))

    @unittest.skipUnless(_importable("torch"), "torch comes with the video environment")
    def test_torch_device_prefers_the_gpu(self) -> None:
        import torch

        device = torch_device()
        if torch.backends.mps.is_available():
            self.assertEqual(device, "mps")
        elif torch.cuda.is_available():
            self.assertEqual(device, "cuda")
        else:
            self.assertEqual(device, "cpu")


class TestStability(unittest.TestCase):
    def test_shift_recovers_a_translation_and_ignores_masked_people(self) -> None:
        step = StabilityStep()
        scene = textured()
        moved = np.roll(scene, 40, axis=1)
        reference = step.grey(scene, [[800, 300, 1100, 900]])
        current = step.grey(moved, [[840, 300, 1140, 900]])
        dx, dy, scale, corner, inliers = step.shift(reference, current, 1920)
        self.assertAlmostEqual(dx, 40, delta=3)
        self.assertAlmostEqual(dy, 0, delta=3)
        self.assertAlmostEqual(scale, 1.0, delta=0.02)
        self.assertGreater(inliers, 30)
        self.assertGreater(corner, 35)

    def test_run_compares_each_frame_with_its_anchor(self) -> None:
        from pathlib import Path

        from stillface.features.video.frames import Clip
        from stillface.features.video.models import ChunkContext

        scene = textured(seed=3)
        frames = {0: scene, 30: scene, 60: np.roll(scene, 60, axis=1)}
        pose = {"persons": [], "mother.box": [None], "baby.box": None}
        context = ChunkContext(
            Clip("1", "window", "play", Path("x.mp4")),
            [0, 30, 60],
            {"pose": [pose, pose, pose]},
            [{"anchor_frame": 0}, {"anchor_frame": 0}, {"anchor_frame": 0}],
            frames.__getitem__,
        )
        records = StabilityStep().run([frames[0], frames[30], frames[60]], context)
        self.assertEqual(records[0]["corner"], 0.0)
        self.assertLess(records[1]["corner"], 2.0)
        self.assertGreater(records[2]["corner"], 50.0)
        self.assertEqual([r["anchor_frame"] for r in records], [0, 0, 0])

    def test_flat_scene_has_no_estimate(self) -> None:
        step = StabilityStep()
        flat = np.full((1080, 1920, 3), 128, np.uint8)
        result = step.shift(step.grey(flat, []), step.grey(flat, []), 1920)
        self.assertTrue(np.isnan(result[0]))
        self.assertEqual(result[4], 0.0)


class TestGazelleRecord(unittest.TestCase):
    def test_role_record_from_a_heatmap(self) -> None:
        heat = np.zeros((64, 64))
        heat[10, 20] = 1.0
        pose = {
            "baby.head": [600, 160, 640, 190],
            "baby.hand_left": [None],
            "baby.hand_right": None,
            "baby.box": [0, 0, 1920, 1080],
        }
        record = GazelleStep._role("mother", "baby", heat, 0.8, pose, 1920, 1080)
        self.assertAlmostEqual(record["mother.peak_x"], 20.5 / 64)
        self.assertAlmostEqual(record["mother.mass_partner_head"], 1.0)
        self.assertAlmostEqual(record["mother.mass_partner_body"], 1.0)
        self.assertEqual(record["mother.mass_partner_hand"], 0.0)
        self.assertEqual(len(record["mother.heatmap"]), 1024)
        self.assertEqual(len(record["mother.top"]), 9)
        empty = GazelleStep._empty("baby")
        self.assertIsNone(empty["baby.heatmap"])
        self.assertTrue(np.isnan(empty["baby.inout"]))


class TestRegistry(unittest.TestCase):
    def test_every_step_is_built_with_its_options_in_dependency_order(self) -> None:
        config = VideoConfig(models={"anchors": {"gdino_size": 512}, "blink": {"eye_size": 32}})
        models = build_models(config)
        self.assertEqual([m.name for m in models], list(STEPS))
        from stillface.features.video.config import RunConfig

        fewer = build_models(VideoConfig(run=RunConfig(disabled_steps=("l2cs", "blink"))))
        self.assertNotIn("l2cs", [m.name for m in fewer])
        self.assertNotIn("blink", [m.name for m in fewer])
        self.assertEqual([m.name for m in dependency_order(list(models))][0], "anchors")
        anchors = next(m for m in models if isinstance(m, AnchorStep))
        self.assertEqual(anchors.options, {"gdino_size": 512})
        blink = next(m for m in models if isinstance(m, BlinkStep))
        self.assertEqual(blink.requires, ("faces",))
        for model in models:
            self.assertIn("model", model.identity)
            self.assertIsInstance(model.available(), bool)


if __name__ == "__main__":
    unittest.main()
