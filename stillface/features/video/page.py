"""PaGE gaze target step, its separate output store and the exported gaze tables.

PaGE (Practical Gaze Estimator, https://github.com/OctopusWen/PaGE) predicts where a person
looks in an image from the image and the person's head box, like Gaze-LLE. The step reads the
head boxes stored by the pose step, so it runs without any detector and on exactly the heads
Gaze-LLE saw, and its records have the same keys as those of Gaze-LLE.

The outputs go to their own store (:func:`stage_session`): the finished extraction is only read.
"""

import shutil
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from stillface.features.io import write_atomic
from stillface.features.video.adapters import (
    NAN,
    GazelleStep,
    _box,
    _importable,
    _version,
    torch_device,
)
from stillface.features.video.frames import load_frame_map
from stillface.features.video.geometry import ROLES, Box
from stillface.features.video.models import ChunkContext, Record
from stillface.features.video.store import FRAME_COLUMN, Manifest, SessionStore

CODE_REPO: str = "Octopus1/PaGE"
"""Hugging Face repository of the model code."""

CODE_REVISION: str = "7147c67c440a110f050eb1017de50c7a1925c496"
"""Reviewed commit of :data:`CODE_REPO`; the only remote code that is ever executed."""

REVISIONS: dict[str, str] = {
    "vits": "aa8ddb4e5251b27e63a5365dc479b765c11c7296",
    "vitsplus": "6f4a84a99d7be270bb1c72282e3c87d79cb744b1",
    "vitb": "b991d8bcb2890a97db611a2080ca250ecd943952",
}
"""Pinned commit of the weights ``Octopus1/page-<variant>``."""

SCENE_SIZE: int = 512
"""Side of the resized scene image."""

HEAD_SIZE: int = 256
"""Side of the resized head crop."""

MEAN: np.ndarray = np.array([0.485, 0.456, 0.406], np.float32)
"""Channel means of the PaGE image processor."""

STD: np.ndarray = np.array([0.229, 0.224, 0.225], np.float32)
"""Channel standard deviations of the PaGE image processor."""


def pixel_box(box: Box | None, width: int, height: int) -> tuple[int, int, int, int] | None:
    """Head box rounded and clamped to the image as the official PaGE script does.

    Args:
        box: ``[x0, y0, x1, y1]`` in pixels, or None.
        width: Image width.
        height: Image height.

    Returns:
        The integer box, or None if there is no box or nothing of it is inside the image.
    """
    if box is None:
        return None
    x0, y0 = max(0, round(box[0])), max(0, round(box[1]))
    x1, y1 = min(width, round(box[2])), min(height, round(box[3]))
    return (x0, y0, x1, y1) if x1 > x0 and y1 > y0 else None


def image_array(frame: np.ndarray, size: int, box: Sequence[int] | None = None) -> np.ndarray:
    """An image, or a crop of it, resized as by the PaGE image processor.

    Args:
        frame: RGB uint8 image ``(H, W, 3)``.
        size: Output side.
        box: Integer crop ``(x0, y0, x1, y1)``; the whole image if None.

    Returns:
        Uint8 array ``(size, size, 3)``; it is normalized on the device (:func:`normalized`).
    """
    from PIL import Image

    if box is not None:
        frame = frame[box[1] : box[3], box[0] : box[2]]
    return np.asarray(Image.fromarray(frame).resize((size, size), Image.Resampling.BILINEAR))


def normalized(images: np.ndarray, device: str) -> Any:
    """Uint8 images ``(n, size, size, 3)`` as the normalized ``(n, 3, size, size)`` tensor."""
    import torch

    scaled = torch.from_numpy(images).to(device).permute(0, 3, 1, 2).float() / 255.0
    mean, std = (torch.tensor(v, device=device).view(1, 3, 1, 1) for v in (MEAN, STD))
    return (scaled - mean) / std


def load_page(variant: str, device: str) -> Any:  # pragma: no cover - needs the PaGE environment
    """Load the pinned PaGE model and prove that every weight is the published one.

    PaGE's own loader only warns when it leaves the backbone random (e.g. with another
    transformers version) and ignores the revision of a Hub id, hence the local snapshot and
    the comparison with the checkpoint.

    Args:
        variant: Key of :data:`REVISIONS`.
        device: Torch device.

    Returns:
        The model in evaluation mode.

    Raises:
        RuntimeError: If a weight is missing from the model or differs from the checkpoint.
    """
    import warnings

    import torch
    from huggingface_hub import snapshot_download
    from safetensors.torch import load_file
    from transformers import AutoModel

    folder = snapshot_download(f"Octopus1/page-{variant}", revision=REVISIONS[variant])
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message="PaGE:")  # its loader hides failures there
        model = AutoModel.from_pretrained(
            folder, code_revision=CODE_REVISION, trust_remote_code=True
        )
    nested, flat = ".model.model.layer.", ".model.layer."
    loaded = {k.replace(nested, flat): v for k, v in model.state_dict().items()}
    saved = load_file(str(Path(folder) / "model.safetensors"))
    saved = {k.replace(nested, flat): v for k, v in saved.items()}
    wrong = [k for k, v in saved.items() if k not in loaded or not torch.equal(loaded[k], v)]
    unset = [k for k, _ in model.named_parameters() if k.replace(nested, flat) not in saved]
    if wrong or unset:
        raise RuntimeError(f"PaGE weights not loaded: {wrong[:3]} differ, {unset[:3]} not set")
    return model.eval().to(device)


@dataclass
class PageStep:
    """PaGE gaze target of both role heads, several frames per forward pass.

    Options: ``variant`` (key of :data:`REVISIONS`), ``precision`` (``fp32``, ``fp16`` or
    ``bf16`` autocast), ``batch`` (frames per forward pass) and ``workers`` (threads that
    resize the images).
    """

    options: dict[str, Any] = field(default_factory=dict)
    name: str = "page"
    requires: tuple[str, ...] = ("pose",)
    anchor: bool = False

    def __post_init__(self) -> None:
        """Set the step identity; the model itself loads on first use."""
        self.variant = str(self.options.get("variant", "vitb"))
        self.identity = {
            "model": f"PaGE {self.variant}",
            "revision": REVISIONS[self.variant],
            "code_revision": CODE_REVISION,
            "adapter": "1",
            "transformers": _version("transformers"),
        }
        self._model: Any = None

    def available(self) -> bool:
        """Whether the libraries of this model are installed."""
        return _importable("torch", "timm", "transformers", "safetensors")

    @staticmethod
    def heads(pose: Record, width: int, height: int) -> dict[str, tuple[int, int, int, int]]:
        """Usable head box of every role found in a frame."""
        boxes = {role: pixel_box(_box(pose.get(f"{role}.head")), width, height) for role in ROLES}
        return {role: box for role, box in boxes.items() if box is not None}

    @staticmethod
    def record(
        heads: dict[str, tuple[int, int, int, int]],
        heatmaps: np.ndarray,
        inout: np.ndarray,
        pose: Record,
        width: int,
        height: int,
    ) -> Record:
        """One frame's record from the model outputs, with the keys of the Gaze-LLE record.

        Args:
            heads: Head box per role, in the order of the outputs.
            heatmaps: ``(heads, 64, 64)`` probabilities.
            inout: ``(heads,)`` probability that the target is inside the image.
            pose: Pose record of the frame (the partner's boxes).
            width: Image width.
            height: Image height.
        """
        record: Record = {}
        for role in ROLES:
            record.update(GazelleStep._empty(role))
        for j, role in enumerate(heads):
            partner = "baby" if role == "mother" else "mother"
            record.update(
                GazelleStep._role(role, partner, heatmaps[j], float(inout[j]), pose, width, height)
            )
        return record

    def predict(
        self, scenes: np.ndarray, crops: np.ndarray, boxes: list[list[list[float]]]
    ) -> tuple[list[np.ndarray], list[np.ndarray]]:  # pragma: no cover - needs the PaGE environment
        """One forward pass.

        Args:
            scenes: ``(frames, 512, 512, 3)`` uint8 images.
            crops: ``(heads, 256, 256, 3)`` uint8 head crops, frame by frame.
            boxes: Normalized head boxes of every frame.

        Returns:
            Heatmap probabilities ``(heads, 64, 64)`` and in / out probabilities ``(heads,)``
            of every frame.
        """
        import torch

        device = torch_device()
        if self._model is None:
            self._model = load_page(self.variant, device)
        precision = str(self.options.get("precision", "fp32"))
        dtype = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}[precision]
        with (
            torch.inference_mode(),
            torch.autocast(device, dtype=dtype, enabled=precision != "fp32"),
        ):
            out = self._model.get_logits(
                {
                    "images": normalized(scenes, device),
                    "head_images": [normalized(crops, device)],
                    "bboxes": boxes,
                }
            )
            heat = torch.cat(out["heatmap"]).float().sigmoid().cpu().numpy()
            inout = torch.cat(out["inout"]).float().sigmoid().cpu().numpy()
        if not (np.isfinite(heat).all() and np.isfinite(inout).all()):
            raise RuntimeError(f"PaGE returned non-finite values at {precision}")
        ends = np.cumsum([len(b) for b in boxes])[:-1]
        return np.split(heat, ends), np.split(inout, ends)

    def run(self, frames: list[np.ndarray], context: ChunkContext) -> list[Record]:
        """Process one chunk (see :meth:`~stillface.features.video.models.FrameModel.run`)."""
        height, width = frames[0].shape[:2]
        poses = context.inputs["pose"]
        heads = [self.heads(pose, width, height) for pose in poses]
        nothing = np.empty((0, 64, 64)), np.empty(0)
        records = [self.record({}, *nothing, pose, width, height) for pose in poses]
        todo = [k for k, found in enumerate(heads) if found]
        size = int(self.options.get("batch", 16))
        with ThreadPoolExecutor(int(self.options.get("workers", 6))) as pool:
            scenes = {k: pool.submit(image_array, frames[k], SCENE_SIZE) for k in todo}
            crops = {
                k: [pool.submit(image_array, frames[k], HEAD_SIZE, b) for b in heads[k].values()]
                for k in todo
            }
            for start in range(0, len(todo), size):
                group = todo[start : start + size]
                heatmaps, inout = self.predict(
                    np.stack([scenes.pop(k).result() for k in group]),
                    np.stack([crop.result() for k in group for crop in crops.pop(k)]),
                    [
                        [
                            [b[0] / width, b[1] / height, b[2] / width, b[3] / height]
                            for b in heads[k].values()
                        ]
                        for k in group
                    ],
                )
                for g, k in enumerate(group):
                    records[k] = self.record(
                        heads[k], heatmaps[g], inout[g], poses[k], width, height
                    )
        return records


def stage_session(source_root: Path, target_root: Path, session: str) -> Path:
    """Create a session of a separate store whose pose is a link to a finished extraction.

    The frame maps are copied and the pose folder is linked, so a step that requires the pose
    runs in ``target_root`` and never writes to ``source_root``. An existing session is kept.

    Args:
        source_root: Video output root holding the finished pose.
        target_root: Video output root of the new step.
        session: Session id.

    Returns:
        The session folder in ``target_root``.

    Raises:
        FileNotFoundError: If the source session has no pose output.
    """
    source, target = (SessionStore(root, session).root for root in (source_root, target_root))
    if (target / "manifest.json").exists():
        return target
    pose = source / "raw" / "pose"
    if not pose.is_dir():
        raise FileNotFoundError(f"No pose output in {source}")
    manifest = Manifest.load(source / "manifest.json", session)
    shutil.copytree(source / "frames", target / "frames", dirs_exist_ok=True)
    link = target / "raw" / "pose"
    link.parent.mkdir(parents=True, exist_ok=True)
    link.unlink(missing_ok=True)
    link.symlink_to(pose.relative_to(link.parent, walk_up=True), target_is_directory=True)
    # Written last: its presence marks a completely staged session.
    Manifest(session, steps={"pose": manifest.steps["pose"]}).save(target / "manifest.json")
    return target


def gaze_table(store: SessionStore) -> pd.DataFrame:
    """Gaze points of a finished session, one row per clip, frame and role.

    A missing head has a row with NaN box and gaze. ``gaze_x`` / ``gaze_y`` are pixels.
    ``time_s`` is the time in the phase clip.

    Args:
        store: Session staged by :func:`stage_session` with the PaGE step done.

    Raises:
        ValueError: If a clip has frames with a pose but no PaGE record.
    """
    identity = Manifest.load(store.root / "manifest.json", store.root.name).steps["page"][
        "identity"
    ]
    parts = []
    for frames_path in sorted((store.root / "frames").glob("[!.]*.json")):
        key = frames_path.stem
        camera, phase = key.rsplit("_", 1)
        pose = store.read("pose", key)
        page = store.read("page", key)
        if not pose[FRAME_COLUMN].equals(page[FRAME_COLUMN]):
            raise ValueError(f"{key}: {len(page)} PaGE records for {len(pose)} frames")
        fps = load_frame_map(frames_path).processed_fps
        for role in ROLES:
            boxes = [
                pixel_box(_box(b), w, h) or (NAN,) * 4
                for b, w, h in zip(pose[f"{role}.head"], pose["width"], pose["height"], strict=True)
            ]
            box = np.asarray(boxes, np.float64).reshape(-1, 4)
            parts.append(
                pd.DataFrame(
                    {
                        "session": store.root.name,
                        "camera": camera,
                        "phase": phase,
                        "frame": pose[FRAME_COLUMN],
                        "time_s": pose[FRAME_COLUMN] / fps,
                        "person": "infant" if role == "baby" else role,
                        **{f"bbox_{c}": box[:, i] for i, c in enumerate(("x1", "y1", "x2", "y2"))},
                        "gaze_x": page[f"{role}.peak_x"] * pose["width"],
                        "gaze_y": page[f"{role}.peak_y"] * pose["height"],
                        "peak": [top[2] for top in page[f"{role}.top"]],
                        "inout": page[f"{role}.inout"],
                        "model": identity["model"],
                        "model_revision": identity["revision"],
                    }
                )
            )
    return pd.concat(parts, ignore_index=True)


def write_gaze_table(store: SessionStore, path: Path) -> Path:
    """Write :func:`gaze_table` of a session as Parquet (atomic)."""
    table = gaze_table(store)
    write_atomic(path, lambda tmp: table.to_parquet(tmp, index=False))
    return path
