"""Every available real model step on a few frames of a real clip, against the record contract.

Local only (``make video-contract`` in the video environment): needs the model libraries and
weights, and a processed clip in ``STILLFACE_VIDEO_TEST_CLIP`` (e.g. a ``window_play.mp4``).
Skipped elsewhere.
"""

import os
import unittest
from pathlib import Path

import numpy as np

from stillface.features.video.config import load_video_config
from stillface.features.video.extract import nearest_anchor
from stillface.features.video.frames import Clip
from stillface.features.video.models import ChunkContext, dependency_order

CLIP_ENV = "STILLFACE_VIDEO_TEST_CLIP"
"""Environment variable naming the real clip of the contract test."""


@unittest.skipUnless(os.environ.get(CLIP_ENV), f"set {CLIP_ENV} to a processed clip")
class TestModelContract(unittest.TestCase):
    def test_every_available_step_returns_one_complete_record_per_frame(self) -> None:
        from stillface.features.video.frames import TorchcodecSource
        from stillface.features.video.registry import build_models

        path = Path(os.environ[CLIP_ENV])
        camera, phase = path.stem.rsplit("_", 1)
        clip = Clip("contract", camera, phase, path)
        source = TorchcodecSource()
        frames_idx = [0, 120, 240, 360]
        frames = [f for _, f in source.read(path, frames_idx)]
        models = dependency_order(list(build_models(load_video_config())))
        outputs: dict[str, list[dict]] = {}
        for model in models:
            if not model.available() or any(need not in outputs for need in model.requires):
                continue
            anchors = None
            if not model.anchor and "anchors" in outputs:
                chosen = nearest_anchor(np.array(frames_idx), np.array(frames_idx))
                anchors = [
                    {
                        "anchor_frame": int(a),
                        **{f"anchors.{k}": v for k, v in outputs["anchors"][i].items()},
                    }
                    for i, a in enumerate(chosen)
                ]
            context = ChunkContext(
                clip,
                frames_idx,
                {need: outputs[need] for need in model.requires},
                anchors,
                lambda i: dict(zip(frames_idx, frames, strict=True))[i],
            )
            first = model.run(frames, context)
            again = model.run(
                frames[:1],
                ChunkContext(
                    clip,
                    frames_idx[:1],
                    {n: v[:1] for n, v in context.inputs.items()},
                    anchors[:1] if anchors else None,
                    lambda i: dict(zip(frames_idx, frames, strict=True))[i],
                ),
            )
            with self.subTest(step=model.name):
                self.assertEqual(len(first), len(frames))
                self.assertEqual(set(first[0]), set(first[-1]), "every record has the same keys")
                for key, value in first[0].items():
                    if isinstance(value, float) and np.isfinite(value):
                        self.assertAlmostEqual(
                            value,
                            again[0][key],
                            delta=1e-2 * max(1.0, abs(value)),
                            msg=f"{key}: batch-dependent",
                        )
            outputs[model.name] = first
        self.assertIn("pose", outputs)


if __name__ == "__main__":
    unittest.main()
