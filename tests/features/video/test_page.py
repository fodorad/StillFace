"""Tests of the PaGE gaze step, its separate store and the exported gaze table.

The unit tests use synthetic images and a deterministic stand-in for the network. The parity
test needs the PaGE environment and weights (``make page-contract``); it is skipped elsewhere.
"""

import argparse
import os
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path

import numpy as np
import pandas as pd

from stillface.config import DatasetPaths
from stillface.features.video.cli import run_video
from stillface.features.video.config import DEFAULT_CONFIG_PATH
from stillface.features.video.frames import Clip, FrameMap, save_frame_map
from stillface.features.video.models import ChunkContext
from stillface.features.video.page import (
    CODE_REVISION,
    HEAD_SIZE,
    MEAN,
    REVISIONS,
    SCENE_SIZE,
    STD,
    PageStep,
    image_array,
    normalized,
    pixel_box,
    stage_session,
)
from stillface.features.video.store import Manifest, SessionStore
from tests.features.video.fakes import FakeModel, FakeSource

W, H = 1920, 1080
NAN_BOX = [float("nan")] * 4


def pose_record(mother: list[float] = NAN_BOX, baby: list[float] = NAN_BOX) -> dict:
    """Pose record with the given head boxes and no hands."""
    record: dict = {"width": W, "height": H}
    for role, head in (("mother", mother), ("baby", baby)):
        record |= {f"{role}.head": head, f"{role}.box": head}
        record |= {f"{role}.hand_left": NAN_BOX, f"{role}.hand_right": NAN_BOX}
    return record


class EchoPage(PageStep):
    """PaGE step whose "network" points at a cell given by the red value of the head crop."""

    def predict(self, scenes, crops, boxes):
        assert scenes.shape == (len(boxes), SCENE_SIZE, SCENE_SIZE, 3)
        assert crops.shape == (sum(map(len, boxes)), HEAD_SIZE, HEAD_SIZE, 3)
        self.batches = [*getattr(self, "batches", []), [len(b) for b in boxes]]
        red = np.round(crops[..., 0].mean((1, 2))).astype(int)
        heat = np.zeros((len(red), 64, 64), np.float32)
        heat[np.arange(len(red)), red // 64, red % 64] = 0.9
        ends = np.cumsum([len(b) for b in boxes])[:-1]
        return np.split(heat, ends), np.split(red / 255, ends)

    def available(self) -> bool:
        return True


class TestPreprocessing(unittest.TestCase):
    def test_box_is_rounded_and_clamped_to_the_image(self) -> None:
        self.assertEqual(pixel_box([10.4, 20.6, 99.5, 120.2], W, H), (10, 21, 100, 120))
        self.assertEqual(pixel_box([-30, -5, 50, 2000], W, H), (0, 0, 50, H))
        self.assertEqual(pixel_box([1900, 10, 2000, 60], W, H), (1900, 10, W, 60))

    def test_unusable_boxes_are_missing(self) -> None:
        for box in (None, [5.0, 5.0, 5.2, 90.0], [-50, 0, -10, 40], [10, 1090, 60, 1200]):
            self.assertIsNone(pixel_box(box, W, H), box)

    def test_crop_is_the_box_without_its_surroundings(self) -> None:
        frame = np.zeros((100, 200, 3), np.uint8)
        frame[20:40, 50:90] = (255, 0, 51)
        out = image_array(frame, 16, (50, 20, 90, 40))
        self.assertEqual((out.shape, out.dtype), ((16, 16, 3), np.uint8))
        self.assertTrue((out == (255, 0, 51)).all())
        self.assertEqual(image_array(frame, 32).shape, (32, 32, 3))

    @unittest.skipUnless(find_spec("torch"), "needs torch")
    def test_normalization_matches_the_image_processor(self) -> None:
        images = np.random.default_rng(0).integers(0, 256, (2, 8, 8, 3), np.uint8)
        expected = ((images.astype(np.float32) / 255.0 - MEAN) / STD).transpose(0, 3, 1, 2)
        np.testing.assert_allclose(normalized(images, "cpu").numpy(), expected, atol=1e-6)


class TestStep(unittest.TestCase):
    def run_step(self, batch: int) -> tuple[EchoPage, list[dict]]:
        # Every head is painted with its own red value: 100 + frame (mother), 200 + frame (baby).
        mother, baby = [100, 100, 300, 300], [1000, 500, 1200, 700]
        poses = [
            pose_record(mother, baby),
            pose_record(),
            pose_record(baby=baby),
            pose_record(mother),
            pose_record(mother, baby),
        ]
        frames = []
        for k in range(len(poses)):
            frame = np.zeros((H, W, 3), np.uint8)
            frame[100:300, 100:300, 0] = 100 + k
            frame[500:700, 1000:1200, 0] = 200 + k
            frames.append(frame)
        step = EchoPage({"batch": batch})
        clip = Clip("1", "window", "play", Path("window_play.mp4"))
        context = ChunkContext(clip, list(range(5)), {"pose": poses})
        return step, step.run(frames, context)

    def test_every_output_goes_to_its_own_frame_and_role(self) -> None:
        step, records = self.run_step(batch=2)
        self.assertEqual(step.batches, [[2, 1], [1, 2]])  # the headless frame is left out
        for k, record in enumerate(records):
            for role, base, frames in (("mother", 100, (0, 3, 4)), ("baby", 200, (0, 2, 4))):
                if k in frames:
                    self.assertAlmostEqual(record[f"{role}.inout"], (base + k) / 255)
                    self.assertAlmostEqual(record[f"{role}.peak_x"], ((base + k) % 64 + 0.5) / 64)
                    self.assertAlmostEqual(record[f"{role}.top"][2], 0.9, places=6)
                else:
                    self.assertTrue(np.isnan(record[f"{role}.inout"]))
                    self.assertIsNone(record[f"{role}.heatmap"])

    def test_batch_size_does_not_change_the_records(self) -> None:
        one, many = self.run_step(1)[1], self.run_step(16)[1]
        pd.testing.assert_frame_equal(pd.DataFrame(one), pd.DataFrame(many))
        self.assertEqual({tuple(sorted(r)) for r in one}, {tuple(sorted(one[0]))})

    def test_identity_pins_weights_and_code(self) -> None:
        for variant, revision in REVISIONS.items():
            identity = PageStep({"variant": variant}).identity
            self.assertEqual(identity["revision"], revision)
            self.assertEqual(identity["code_revision"], CODE_REVISION)
        self.assertIsInstance(PageStep().available(), bool)


class HeadPose(FakeModel):
    """Pose step that finds the baby in every frame and the mother in even frames."""

    def run(self, frames, context):
        self.calls.append(list(context.frames))
        return [
            pose_record([1.0, 1.0, 4.0, 4.0] if f % 2 == 0 else NAN_BOX, [2.0, 2.0, 6.0, 5.0])
            for f in context.frames
        ]


class TestSeparateStore(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.finished = DatasetPaths(self.root / "raw", self.root / "native")
        self.page = DatasetPaths(self.root / "raw", self.root / "page")
        folder = self.root / "raw" / "Sessions" / "1" / "processed"
        folder.mkdir(parents=True)
        self.clip = folder / "baby_play.mp4"
        self.clip.touch()
        self.source = FakeSource({self.clip: (60.0, 120)})
        save_frame_map(
            FrameMap(60.0, 120, 30.0),
            SessionStore(self.finished.video_dir, "1").frames_path("baby_play"),
        )
        self.config = self.root / "video.toml"
        self.config.write_text(
            DEFAULT_CONFIG_PATH.read_text().replace(
                "disk_reserve_gb = 20.0", "disk_reserve_gb = 0.0"
            )
        )
        self.command("run", self.finished, [HeadPose("pose")])

    def command(self, name: str, paths: DatasetPaths, models: list, **extra: object) -> int:
        args = argparse.Namespace(
            command=name, level="native", session_id=["1"], config=self.config, steps=None, **extra
        )
        return run_video(args, paths, lambda config: models, lambda: self.source)

    def run_page(self, pose: FakeModel, paths: DatasetPaths | None = None) -> int:
        return self.command(
            "page", paths or self.page, [pose, EchoPage()], pose_root=self.finished.video_dir
        )

    def snapshot(self) -> dict[str, bytes]:
        root = self.finished.video_dir
        return {str(p.relative_to(root)): p.read_bytes() for p in root.rglob("*") if p.is_file()}

    def test_run_reads_the_finished_pose_and_leaves_it_untouched(self) -> None:
        before = self.snapshot()
        pose = HeadPose("pose")
        self.assertEqual(self.run_page(pose), 0)
        self.assertEqual(self.run_page(pose), 0)  # finished: nothing to do
        self.assertEqual(pose.calls, [], "the pose must not be recomputed")
        self.assertEqual(self.snapshot(), before)
        store = SessionStore(self.page.video_dir, "1")
        self.assertFalse(os.readlink(store.root / "raw" / "pose").startswith("/"))

        table = pd.read_parquet(store.root / "derived" / "page_gaze_native.parquet")
        self.assertEqual(len(table), 2 * 60)  # 30 fps in a 60 fps clip, two people
        self.assertEqual(set(table["person"]), {"mother", "infant"})
        infant = table[table["person"] == "infant"].iloc[1]
        self.assertEqual((infant["frame"], infant["time_s"]), (2, 2 / 60))
        self.assertEqual([infant[f"bbox_{c}"] for c in ("x1", "y1", "x2", "y2")], [2, 2, 6, 5])
        # The heads are cut from the real frame: its red value is the frame index.
        self.assertAlmostEqual(infant["gaze_x"], 2.5 / 64 * W)
        self.assertAlmostEqual(infant["inout"], 2 / 255)
        self.assertEqual(infant["model_revision"], REVISIONS["vitb"])

    def test_missing_heads_stay_visible(self) -> None:
        self.command("run", self.finished, [HeadPose("pose")])
        store = SessionStore(self.finished.video_dir, "1")
        part = store.parts("pose", "baby_play")[0]
        pose = pd.read_parquet(part)
        pose["mother.head"] = [NAN_BOX] * len(pose)
        pose.to_parquet(part)
        self.assertEqual(self.run_page(HeadPose("pose")), 0)
        path = self.page.video_dir / "sessions" / "1" / "derived" / "page_gaze_native.parquet"
        table = pd.read_parquet(path)
        mother = table[table["person"] == "mother"]
        self.assertEqual(len(mother), 60)
        self.assertTrue(mother[["bbox_x1", "gaze_x", "peak", "inout"]].isna().all(axis=None))

    def test_refuses_a_run_that_would_recompute_or_overwrite_the_pose(self) -> None:
        self.assertEqual(self.run_page(HeadPose("pose", version="2")), 2)
        self.assertEqual(self.run_page(HeadPose("pose", available=False)), 2)
        self.assertEqual(self.run_page(HeadPose("pose"), self.finished), 2)
        self.assertFalse(self.page.video_dir.exists())

    def test_refuses_an_unfinished_extraction(self) -> None:
        path = self.finished.video_dir / "sessions" / "1" / "manifest.json"
        manifest = Manifest.load(path, "1")
        manifest.levels["native"]["status"] = "failed"
        manifest.save(path)
        self.assertEqual(self.run_page(HeadPose("pose")), 2)

    def test_staging_needs_a_pose(self) -> None:
        with self.assertRaises(FileNotFoundError):
            stage_session(self.root / "nowhere", self.page.video_dir, "1")


@unittest.skipUnless(os.environ.get("STILLFACE_PAGE_CONTRACT"), "set STILLFACE_PAGE_CONTRACT=1")
class TestOfficialParity(unittest.TestCase):
    """Batched frames with several heads against the published one-head image processor path."""

    def test_batched_fp32_equals_the_official_path(self) -> None:
        import torch
        from huggingface_hub import snapshot_download
        from PIL import Image
        from transformers import AutoImageProcessor

        from stillface.features.video.adapters import torch_device

        rng = np.random.default_rng(0)
        small = rng.integers(0, 255, (4, 27, 48, 3), np.uint8)
        frames = [np.asarray(Image.fromarray(s).resize((W, H))) for s in small]
        boxes = [[300.4, 200.0, 520.7, 480.0], [1500.0, -20.0, 1700.0, 210.0]]
        poses = [pose_record(*boxes), pose_record(boxes[0]), pose_record(), pose_record(*boxes)]
        step = PageStep({"batch": 4, "precision": "fp32"})
        clip = Clip("1", "window", "play", Path("window_play.mp4"))
        records = step.run(frames, ChunkContext(clip, [0, 1, 2, 3], {"pose": poses}))

        folder = snapshot_download("Octopus1/page-vitb", revision=REVISIONS["vitb"])
        processor = AutoImageProcessor.from_pretrained(
            folder, code_revision=CODE_REVISION, trust_remote_code=True
        )
        for frame, pose, record in zip(frames, poses, records, strict=True):
            for role, box in PageStep.heads(pose, W, H).items():
                scene = Image.fromarray(frame)
                unit = (box[0] / W, box[1] / H, box[2] / W, box[3] / H)
                inputs = processor(scene, head_crops=[scene.crop(box)], bboxes=[[unit]])
                inputs["images"] = inputs["images"].to(torch_device())
                inputs["head_images"] = [h.to(torch_device()) for h in inputs["head_images"]]
                with torch.inference_mode():
                    out = step._model(inputs)
                heat = out["heatmap"][0][0].cpu().numpy()
                self.assertAlmostEqual(record[f"{role}.inout"], float(out["inout"][0]), places=3)
                self.assertAlmostEqual(record[f"{role}.top"][2], float(heat.max()), places=3)
                row, col = np.unravel_index(int(heat.argmax()), heat.shape)
                self.assertAlmostEqual(record[f"{role}.peak_x"], (col + 0.5) / 64)
                self.assertAlmostEqual(record[f"{role}.peak_y"], (row + 0.5) / 64)


if __name__ == "__main__":
    unittest.main()
