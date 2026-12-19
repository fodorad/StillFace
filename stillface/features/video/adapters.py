"""Real model steps behind :class:`~stillface.features.video.models.FrameModel`.

They run inside the video model environment (``envs/video``); heavy libraries are imported
only when a model is loaded, so this module imports in CI. Records are flat
(``"<role>.<quantity>"``); a missing role or box gives NaN / None values, never a missing key,
so "absent" and "not computed" stay distinguishable.

Steps and what each reads:

=========== =========== ==========================================================
step         requires    output per frame
=========== =========== ==========================================================
anchors      (anchor)    Grounding DINO baby / person / hand boxes (0.5 Hz grid)
pose         anchors     YOLO11x persons, RTMW-x skeleton, head and hand boxes per role
stability    pose        background shift against the nearest anchor frame
faces        pose        YOLO11 face box and 5 keypoints matched to each head
headpose360 pose        6DRepNet360 rotation, yaw / pitch / roll, facing vector
facemesh     faces       FaceMesh pose (solvePnP) and eye landmarks (frontal faces only)
gazelle      pose        Gaze-LLE peak, in / out, masses in the partner's boxes,
                         top peaks, 32x32 uint8 heatmap
l2cs         faces       L2CS-Net gaze yaw / pitch
blink        faces       BlinkCNN eye-closure probability per eye
=========== =========== ==========================================================
"""

import logging
from dataclasses import dataclass, field
from importlib import metadata
from typing import Any

import cv2
import numpy as np

from stillface.features.video.geometry import (
    ROLES,
    Box,
    assign_roles,
    containment,
    hand_box,
    head_box,
    head_size,
    iou,
    mass_in_box,
    pool_heatmap,
    square_crop,
    top_peaks,
)
from stillface.features.video.models import ChunkContext, Record

logger = logging.getLogger(__name__)

NAN: float = float("nan")
"""Missing numeric value."""

GDINO_ID: str = "IDEA-Research/grounding-dino-base"
"""Grounding DINO checkpoint of the anchors."""

YOLO_PERSON: str = "yolo11x.pt"
"""Ultralytics YOLO11x (COCO) person detector of every processed frame (MPS, ~0.08 s/frame;
the rtmlib YOLOX of the probe takes 0.35 s on the CPU and fails on CoreML)."""

WEIGHTS_ENV: str = "STILLFACE_WEIGHTS_DIR"
"""Environment variable of the folder caching downloaded detector weights."""

RTMW_URL: str = (
    "https://download.openmmlab.com/mmpose/v1/projects/rtmw/onnx_sdk/"
    "rtmw-dw-x-l_simcc-cocktail14_270e-384x288_20231122.zip"
)
"""RTMW-x whole-body (133 keypoints) pose model of rtmlib."""

PROMPTS: dict[str, str] = {"mother": "", "baby": "a hand.", "side": "a baby. a person."}
"""Grounding DINO prompt per camera. The phones need no person prompt (the owner fills the view
and the person detector finds the partner); the baby phone looks for the mother's hands; the
side cameras need "a baby." (person detectors miss the reclined baby) and "a person."."""

_SHARED: dict[str, Any] = {}


def person_detector() -> Any:  # pragma: no cover - needs the video model environment
    """The shared YOLO11x person detector (loaded once per process)."""
    if "yolo" not in _SHARED:
        import os
        from pathlib import Path

        from ultralytics import YOLO

        folder = Path(os.environ.get(WEIGHTS_ENV, Path.home() / ".cache" / "stillface" / "weights"))
        folder.mkdir(parents=True, exist_ok=True)
        model = YOLO(str(folder / YOLO_PERSON))
        model.to(torch_device())
        _SHARED["yolo"] = model
    return _SHARED["yolo"]


def detect_persons(
    frame: np.ndarray, conf: float = 0.3
) -> list[list[float]]:  # pragma: no cover - needs the video model environment
    """Person boxes ``[x0, y0, x1, y1, score]`` of one RGB frame."""
    result = person_detector()(frame[..., ::-1], classes=[0], conf=conf, verbose=False)[0]
    boxes = result.boxes
    return [
        [*map(float, b), float(s)]
        for b, s in zip(boxes.xyxy.cpu().numpy(), boxes.conf.cpu().numpy(), strict=True)
    ]


def torch_device() -> str:
    """Best available torch device: ``mps`` (Apple GPU), then ``cuda`` (NVIDIA), else ``cpu``.

    The same order as exordium's device choice, so every model of a run sits on one device.
    """
    import torch

    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def _version(package: str) -> str:
    try:
        return metadata.version(package)
    except metadata.PackageNotFoundError:
        return "missing"


def _importable(*modules: str) -> bool:
    import importlib.util

    return all(importlib.util.find_spec(m) is not None for m in modules)


def _box(value: Any) -> Box | None:
    """A stored box back as a list, or None."""
    if value is None:
        return None
    array = np.asarray(value, dtype=np.float64)
    if array.shape != (4,) or not np.isfinite(array).all():
        return None
    return array.tolist()


def _flat(boxes: list[list[float]]) -> list[float]:
    return [float(v) for box in boxes for v in box]


def _unflat(values: Any, width: int) -> list[list[float]]:
    if values is None:
        return []
    array = np.asarray(values, dtype=np.float64)
    return array.reshape(-1, width).tolist() if array.size else []


def _nan_box() -> list[float]:
    return [NAN] * 4


@dataclass
class AnchorStep:
    """Grounding DINO boxes on the sparse anchor grid (camera-specific prompt, see :data:`PROMPTS`).

    Attributes:
        options: ``gdino_threshold``, ``gdino_size`` (shortest image side), ``gdino_fp16``,
            ``gdino_batch``.
    """

    options: dict[str, Any] = field(default_factory=dict)
    name: str = "anchors"
    requires: tuple[str, ...] = ()
    anchor: bool = True

    def __post_init__(self) -> None:
        """Set the step identity; the model itself loads on first use."""
        self.identity = {
            "model": GDINO_ID,
            "adapter": "2",
            "transformers": _version("transformers"),
        }
        self._gdino: Any = None

    def available(self) -> bool:
        """Whether the libraries of this model are installed."""
        return _importable("transformers", "torch")

    def _load(self) -> None:  # pragma: no cover - needs the video model environment
        if self._gdino is not None:
            return
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

        self._device = torch_device()
        self._fp16 = bool(self.options.get("gdino_fp16", True)) and self._device != "cpu"
        self._processor = AutoProcessor.from_pretrained(GDINO_ID)
        model = (
            AutoModelForZeroShotObjectDetection.from_pretrained(GDINO_ID).eval().to(self._device)
        )
        self._gdino = model.half() if self._fp16 else model

    def detect(
        self, frames: list[np.ndarray], prompt: str
    ) -> list[dict[str, list[list[float]]]]:  # pragma: no cover - needs the video model environment
        """Grounding DINO boxes ``[x0, y0, x1, y1, score]`` by phrase for each frame."""
        import torch
        from PIL import Image

        keys = ("baby", "person", "hand")
        if not prompt:
            return [{k: [] for k in keys} for _ in frames]
        self._load()
        threshold = float(self.options.get("gdino_threshold", 0.25))
        size = int(self.options.get("gdino_size", 600))
        batch = int(self.options.get("gdino_batch", 4))
        out = []
        for start in range(0, len(frames), batch):  # equal-size frames: batching adds no padding
            group = frames[start : start + batch]
            inputs = self._processor(
                images=[Image.fromarray(f) for f in group],
                text=[prompt] * len(group),
                return_tensors="pt",
                size={"shortest_edge": size, "longest_edge": 1333},
            ).to(self._device)
            if self._fp16:
                inputs["pixel_values"] = inputs["pixel_values"].half()
            with torch.no_grad():
                result = self._gdino(**inputs)
            posts = self._processor.post_process_grounded_object_detection(
                result,
                inputs["input_ids"],
                threshold=threshold,
                text_threshold=threshold,
                target_sizes=[f.shape[:2] for f in group],
            )
            for post in posts:
                labels = post.get("text_labels", post.get("labels"))
                found: dict[str, list[list[float]]] = {k: [] for k in keys}
                for box, score, label in zip(
                    post["boxes"].float().cpu().numpy(),
                    post["scores"].float().cpu().numpy(),
                    labels,
                    strict=True,
                ):
                    text = str(label)
                    key = "baby" if "baby" in text else "hand" if "hand" in text else "person"
                    found[key].append([*map(float, box), float(score)])
                out.append(found)
        return out

    def run(
        self, frames: list[np.ndarray], context: ChunkContext
    ) -> list[Record]:  # pragma: no cover - needs the video model environment
        """Process one chunk (see :meth:`~stillface.features.video.models.FrameModel.run`)."""
        prompt = PROMPTS.get(context.clip.camera, PROMPTS["side"])
        return [
            {
                "gdino.baby": _flat(f["baby"]),
                "gdino.person": _flat(f["person"]),
                "gdino.hand": _flat(f["hand"]),
            }
            for f in self.detect(frames, prompt)
        ]


@dataclass
class PoseStep:
    """YOLO11x persons and RTMW-x skeletons of one frame, then roles, head and hand boxes.

    The nearest anchor adds Grounding DINO person / baby boxes as candidates (the reclined baby)
    and drives the side-camera baby role.
    """

    options: dict[str, Any] = field(default_factory=dict)
    name: str = "pose"
    requires: tuple[str, ...] = ()
    anchor: bool = False

    def __post_init__(self) -> None:
        """Set the step identity; the model itself loads on first use."""
        self.identity = {
            "model": "rtmw-x 133 (rtmlib) + yolo11x persons",
            "adapter": "2",
            "rtmlib": _version("rtmlib"),
            "ultralytics": _version("ultralytics"),
        }
        self._pose: Any = None

    def available(self) -> bool:
        """Whether the libraries of this model are installed."""
        return _importable("rtmlib", "onnxruntime", "ultralytics")

    def run(
        self, frames: list[np.ndarray], context: ChunkContext
    ) -> list[Record]:  # pragma: no cover - needs the video model environment
        """Process one chunk (see :meth:`~stillface.features.video.models.FrameModel.run`)."""
        if self._pose is None:
            from rtmlib import RTMPose

            self._pose = RTMPose(
                RTMW_URL, model_input_size=(288, 384), backend="onnxruntime", device=torch_device()
            )
        records = []
        anchors = context.anchors or [None] * len(frames)
        for frame, anchor in zip(frames, anchors, strict=True):
            height, width = frame.shape[:2]
            persons = detect_persons(frame)
            candidates = [p[:4] for p in persons]
            baby_boxes: list[list[float]] = []
            if anchor is not None:
                baby_boxes = _unflat(anchor.get("anchors.gdino.baby"), 5)
                for box in [b[:4] for b in _unflat(anchor.get("anchors.gdino.person"), 5)] + [
                    b[:4] for b in baby_boxes
                ]:
                    if (
                        all(iou(box, c) < 0.7 for c in candidates)
                        and (box[2] - box[0]) * (box[3] - box[1]) < 0.9 * width * height
                    ):
                        candidates.append(box)
            record = self._frame_record(
                frame, candidates, baby_boxes, context.clip.camera, width, height
            )
            record["persons"] = _flat(persons)
            records.append(record)
        return records

    def _frame_record(
        self,
        frame: np.ndarray,
        candidates: list[list[float]],
        baby_boxes: list[list[float]],
        camera: str,
        width: int,
        height: int,
    ) -> Record:  # pragma: no cover - needs the video model environment
        record: Record = {"width": width, "height": height, "n_candidates": len(candidates)}
        kpts: list[np.ndarray] = []
        scores: list[np.ndarray] = []
        if candidates:
            k, s = self._pose(frame, bboxes=candidates)
            kpts, scores = list(np.asarray(k)), list(np.asarray(s))
        roles = (
            assign_roles(candidates, kpts, scores, camera, baby_boxes, width, height)
            if candidates
            else {}
        )
        for role in ROLES:
            index = roles.get(role)
            if index is None:
                record.update(
                    {
                        f"{role}.box": _nan_box(),
                        f"{role}.kpts": [NAN] * 266,
                        f"{role}.scores": [NAN] * 133,
                        f"{role}.head": _nan_box(),
                        f"{role}.hand_left": _nan_box(),
                        f"{role}.hand_right": _nan_box(),
                        f"{role}.head_size": NAN,
                        f"{role}.found": False,
                    }
                )
                continue
            k, s = kpts[index], scores[index]
            record.update(
                {
                    f"{role}.box": candidates[index],
                    f"{role}.kpts": k.reshape(-1).astype(np.float32).tolist(),
                    f"{role}.scores": s.astype(np.float32).tolist(),
                    f"{role}.head": head_box(k, s) or _nan_box(),
                    f"{role}.hand_left": hand_box(k, s, 0) or _nan_box(),
                    f"{role}.hand_right": hand_box(k, s, 1) or _nan_box(),
                    f"{role}.head_size": head_size(k, s),
                    f"{role}.found": True,
                }
            )
        return record


@dataclass
class StabilityStep:
    """Background shift of a frame against its nearest anchor frame (at most 2 s earlier).

    ORB features with the people masked (this frame's person boxes enlarged 20 %, on both
    images), matched with RANSAC to a similarity transform: centre shift, scale, largest corner
    displacement (zoom moves the corners), all in 1920-px units, and the inlier count. A steady
    camera gives about 0 even after an earlier zoom or move; an anchor frame itself gives 0.
    """

    options: dict[str, Any] = field(default_factory=dict)
    name: str = "stability"
    requires: tuple[str, ...] = ("pose",)
    anchor: bool = False
    cpu_bound: bool = True

    def __post_init__(self) -> None:
        """Set the step identity; the model itself loads on first use."""
        self.identity = {
            "model": "ORB 3000 + RANSAC similarity vs the nearest anchor frame, 960x540",
            "adapter": "2",
            "opencv": cv2.__version__,
        }

    def available(self) -> bool:
        """Whether the libraries of this model are installed."""
        return True

    @staticmethod
    def grey(frame: np.ndarray, people: list[list[float]]) -> tuple[np.ndarray, np.ndarray]:
        """Downscaled grey frame and its mask without the people."""
        width, height = 960, 540
        grey = cv2.resize(
            cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY), (width, height), interpolation=cv2.INTER_AREA
        )
        mask = np.full((height, width), 255, np.uint8)
        scale = width / frame.shape[1]
        for box in people:
            cx, cy = (box[0] + box[2]) / 2 * scale, (box[1] + box[3]) / 2 * scale
            w, h = (box[2] - box[0]) * 0.6 * scale, (box[3] - box[1]) * 0.6 * scale
            mask[max(int(cy - h), 0) : int(cy + h), max(int(cx - w), 0) : int(cx + w)] = 0
        return grey, mask

    def shift(
        self,
        reference: tuple[np.ndarray, np.ndarray],
        current: tuple[np.ndarray, np.ndarray],
        full_width: int,
    ) -> list[float]:
        """``[dx, dy, scale, corner, inliers]`` of ``current`` against ``reference``."""
        orb = cv2.ORB.create(3000)
        k0, d0 = orb.detectAndCompute(*reference)
        k1, d1 = orb.detectAndCompute(*current)
        min_inliers = int(self.options.get("min_inliers", 30))
        if d0 is None or d1 is None or len(k1) < min_inliers:
            return [NAN, NAN, NAN, NAN, 0.0]
        matches = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True).match(d0, d1)
        if len(matches) < min_inliers:
            return [NAN, NAN, NAN, NAN, 0.0]
        a = np.array([k0[m.queryIdx].pt for m in matches], np.float32)
        b = np.array([k1[m.trainIdx].pt for m in matches], np.float32)
        matrix, inliers = cv2.estimateAffinePartial2D(
            a, b, method=cv2.RANSAC, ransacReprojThreshold=3.0
        )
        count = float(0 if inliers is None else inliers.sum())
        if matrix is None or count < min_inliers:
            return [NAN, NAN, NAN, NAN, count]
        height, width = reference[0].shape
        unit = full_width / width
        centre = np.array([width / 2, height / 2, 1.0])
        dx, dy = (matrix @ centre - centre[:2]) * unit
        corners = np.array([[0, 0, 1.0], [width, 0, 1], [0, height, 1], [width, height, 1]])
        corner = float(np.abs(corners @ matrix.T - corners[:, :2]).max()) * unit
        scale = float(np.sqrt(abs(np.linalg.det(matrix[:, :2]))))
        return [float(dx), float(dy), scale, corner, count]

    def run(self, frames: list[np.ndarray], context: ChunkContext) -> list[Record]:
        """Process one chunk (see :meth:`~stillface.features.video.models.FrameModel.run`)."""
        anchors = context.anchors or [None] * len(frames)
        records = []
        for index, frame, pose, anchor in zip(
            context.frames, frames, context.inputs["pose"], anchors, strict=True
        ):
            people = [b[:4] for b in _unflat(pose.get("persons"), 5)] + [
                b for b in (_box(pose.get(f"{r}.box")) for r in ROLES) if b
            ]
            anchor_frame = None if anchor is None else int(anchor["anchor_frame"])
            if anchor_frame is None or anchor_frame == index or context.frame_at is None:
                records.append(
                    {
                        "dx": 0.0,
                        "dy": 0.0,
                        "scale": 1.0,
                        "corner": 0.0,
                        "inliers": NAN,
                        "anchor_frame": index,
                    }
                )
                continue
            reference = self.grey(context.frame_at(anchor_frame), people)
            dx, dy, scale, corner, inliers = self.shift(
                reference, self.grey(frame, people), frame.shape[1]
            )
            records.append(
                {
                    "dx": dx,
                    "dy": dy,
                    "scale": scale,
                    "corner": corner,
                    "inliers": inliers,
                    "anchor_frame": anchor_frame,
                }
            )
        return records


@dataclass
class FaceStep:
    """YOLO11s (WIDER FACE) faces on the frame, each matched to the role head it lies in."""

    options: dict[str, Any] = field(default_factory=dict)
    name: str = "faces"
    requires: tuple[str, ...] = ("pose",)
    anchor: bool = False

    def __post_init__(self) -> None:
        """Set the step identity; the model itself loads on first use."""
        self.identity = {
            "model": "yolo11s-pose_widerface (exordium)",
            "adapter": "1",
            "exordium": _version("exordium"),
        }
        self._detector: Any = None

    def available(self) -> bool:
        """Whether the libraries of this model are installed."""
        return _importable("exordium", "ultralytics")

    def run(
        self, frames: list[np.ndarray], context: ChunkContext
    ) -> list[Record]:  # pragma: no cover - needs the video model environment
        """Process one chunk (see :meth:`~stillface.features.video.models.FrameModel.run`)."""
        import torch

        if self._detector is None:
            from exordium.video.face.detector.yolo11 import YoloFace11Detector

            self._detector = YoloFace11Detector(
                "yolo11s-pose_widerface", device_id=0, conf=0.25, batch_size=1
            )
        records = []
        for frame, pose in zip(frames, context.inputs["pose"], strict=True):
            detections = self._detector.detect_image(
                torch.from_numpy(frame).permute(2, 0, 1).contiguous()
            )
            faces = [
                (
                    np.asarray(d.bb_xyxy, float).tolist(),
                    np.asarray(d.landmarks, float).reshape(-1).tolist(),
                    float(d.score),
                )
                for d in detections
            ]
            record: Record = {"n_faces": len(faces)}
            for role in ROLES:
                head = _box(pose.get(f"{role}.head"))
                best = None
                if head is not None:
                    scored = [(containment(f[0], head), f) for f in faces]
                    scored = [x for x in scored if x[0] >= 0.5]
                    best = max(scored, key=lambda x: (x[0], x[1][2]))[1] if scored else None
                record[f"{role}.face"] = best[0] if best else _nan_box()
                record[f"{role}.face_kpts"] = best[1] if best else [NAN] * 10
                record[f"{role}.face_score"] = best[2] if best else NAN
            records.append(record)
        return records


@dataclass
class HeadPose360Step:
    """6DRepNet360 (full range) on the skeleton-anchored head boxes."""

    options: dict[str, Any] = field(default_factory=dict)
    name: str = "headpose360"
    requires: tuple[str, ...] = ("pose",)
    anchor: bool = False

    def __post_init__(self) -> None:
        """Set the step identity; the model itself loads on first use."""
        self.identity = {
            "model": "6DRepNet360 full-range (exordium)",
            "adapter": "1",
            "exordium": _version("exordium"),
        }
        self._model: Any = None

    def available(self) -> bool:
        """Whether the libraries of this model are installed."""
        try:
            from exordium.video.face.headpose.sixdrepnet360 import SixDRepNet360Wrapper  # noqa: F401
        except ImportError:
            return False
        return True

    def run(
        self, frames: list[np.ndarray], context: ChunkContext
    ) -> list[Record]:  # pragma: no cover - needs the video model environment
        """Process one chunk (see :meth:`~stillface.features.video.models.FrameModel.run`)."""
        if self._model is None:
            from exordium.video.face.headpose.sixdrepnet360 import SixDRepNet360Wrapper

            self._model = SixDRepNet360Wrapper(device_id=0)
        crops, owners = [], []
        for k, (frame, pose) in enumerate(zip(frames, context.inputs["pose"], strict=True)):
            for role in ROLES:
                head = _box(pose.get(f"{role}.head"))
                if head is not None:
                    crops.append(square_crop(frame, head))
                    owners.append((k, role))
        records: list[Record] = [
            {
                f"{r}.{q}": v
                for r in ROLES
                for q, v in (
                    ("rotation", [NAN] * 9),
                    ("yaw", NAN),
                    ("pitch", NAN),
                    ("roll", NAN),
                    ("forward", [NAN] * 3),
                )
            }
            for _ in frames
        ]
        for start in range(0, len(crops), 64):
            batch = crops[start : start + 64]
            out = self._model(
                [cv2.resize(c, (256, 256), interpolation=cv2.INTER_AREA) for c in batch]
            )
            rotation = out.rotation.cpu().numpy()
            euler = out.euler.cpu().numpy()
            forward = out.forward.cpu().numpy()
            for j, (k, role) in enumerate(owners[start : start + 64]):
                records[k].update(
                    {
                        f"{role}.rotation": rotation[j].reshape(-1).tolist(),
                        f"{role}.yaw": float(euler[j, 0]),
                        f"{role}.pitch": float(euler[j, 1]),
                        f"{role}.roll": float(euler[j, 2]),
                        f"{role}.forward": forward[j].tolist(),
                    }
                )
        return records


EYE_LANDMARKS: dict[str, list[int]] = {
    "right": [33, 133, 159, 145, 468],
    "left": [362, 263, 386, 374, 473],
}
"""FaceMesh points per eye: outer corner, inner corner, upper lid, lower lid, iris centre."""

POSE_LANDMARKS: list[int] = [1, 152, 33, 263, 61, 291]
"""FaceMesh points of the solvePnP head pose: nose tip, chin, eye corners, mouth corners."""

POSE_MODEL: np.ndarray = np.array(
    [
        [0.0, 0.0, 0.0],
        [0.0, -63.6, -12.5],
        [-43.3, 32.7, -26.0],
        [43.3, 32.7, -26.0],
        [-28.9, -28.9, -24.1],
        [28.9, -28.9, -24.1],
    ]
)
"""Generic 3D face model (mm) of :data:`POSE_LANDMARKS` (the usual solvePnP face model)."""


@dataclass
class FaceMeshStep:
    """MediaPipe FaceMesh on the face crops: a solvePnP head pose and the eye landmarks."""

    options: dict[str, Any] = field(default_factory=dict)
    name: str = "facemesh"
    requires: tuple[str, ...] = ("faces",)
    anchor: bool = False

    def __post_init__(self) -> None:
        """Set the step identity; the model itself loads on first use."""
        self.identity = {
            "model": "mediapipe face landmarker 478 + solvePnP",
            "adapter": "1",
            "mediapipe": _version("mediapipe"),
        }
        self._mesh: Any = None

    def available(self) -> bool:
        """Whether the libraries of this model are installed."""
        return _importable("exordium", "mediapipe")

    def run(
        self, frames: list[np.ndarray], context: ChunkContext
    ) -> list[Record]:  # pragma: no cover - needs the video model environment
        """Process one chunk (see :meth:`~stillface.features.video.models.FrameModel.run`)."""
        if self._mesh is None:
            from exordium.video.face.landmark.facemesh import FaceMeshWrapper

            self._mesh = FaceMeshWrapper()
        records = []
        for frame, faces in zip(frames, context.inputs["faces"], strict=True):
            record: Record = {}
            for role in ROLES:
                record.update(self._role(frame, _box(faces.get(f"{role}.face")), role))
            records.append(record)
        return records

    def _role(
        self, frame: np.ndarray, face: Box | None, role: str
    ) -> Record:  # pragma: no cover - needs the video model environment
        empty = {
            f"{role}.mesh": False,
            f"{role}.yaw": NAN,
            f"{role}.pitch": NAN,
            f"{role}.roll": NAN,
            f"{role}.eyes": [NAN] * 20,
            f"{role}.eye_width": NAN,
        }
        if face is None:
            return empty
        scale = float(self.options.get("crop_scale", 2.2))
        crop = square_crop(frame, face, scale)
        if crop.shape[0] < 256:
            crop = cv2.resize(crop, (256, 256), interpolation=cv2.INTER_CUBIC)
        found = self._mesh([crop])
        if not found:
            return empty
        side = crop.shape[0]
        cx, cy = (face[0] + face[2]) / 2, (face[1] + face[3]) / 2
        half = max(face[2] - face[0], face[3] - face[1]) * scale / 2
        points = np.asarray(found[0], np.float64) / side * (2 * half) + np.array(
            [cx - half, cy - half]
        )
        eyes = np.vstack([points[EYE_LANDMARKS["right"]], points[EYE_LANDMARKS["left"]]])
        focal = float(frame.shape[1])
        camera = np.array(
            [[focal, 0, frame.shape[1] / 2], [0, focal, frame.shape[0] / 2], [0, 0, 1]]
        )
        ok, rvec, _ = cv2.solvePnP(
            POSE_MODEL, points[POSE_LANDMARKS], camera, None, flags=cv2.SOLVEPNP_ITERATIVE
        )
        yaw = pitch = roll = NAN
        if ok:
            rotation, _ = cv2.Rodrigues(rvec)
            pitch = float(np.degrees(np.arctan2(rotation[2, 1], rotation[2, 2])))
            yaw = float(np.degrees(np.arcsin(-np.clip(rotation[2, 0], -1, 1))))
            roll = float(np.degrees(np.arctan2(rotation[1, 0], rotation[0, 0])))
        return {
            f"{role}.mesh": True,
            f"{role}.yaw": yaw,
            f"{role}.pitch": pitch,
            f"{role}.roll": roll,
            f"{role}.eyes": eyes.reshape(-1).tolist(),
            f"{role}.eye_width": float(np.linalg.norm(points[33] - points[263])),
        }


@dataclass
class GazelleStep:
    """Gaze-LLE (ViT-L, ChildPlay, in/out) for both role heads in one forward pass."""

    options: dict[str, Any] = field(default_factory=dict)
    name: str = "gazelle"
    requires: tuple[str, ...] = ("pose",)
    anchor: bool = False

    def __post_init__(self) -> None:
        """Set the step identity; the model itself loads on first use."""
        self.variant = str(self.options.get("variant", "vitl14_inout_childplay"))
        self.identity = {
            "model": f"Gaze-LLE {self.variant} (exordium), bf16 autocast",
            "adapter": "1",
            "exordium": _version("exordium"),
        }
        self._model: Any = None

    def available(self) -> bool:
        """Whether the libraries of this model are installed."""
        return _importable("exordium", "torch")

    def run(
        self, frames: list[np.ndarray], context: ChunkContext
    ) -> list[Record]:  # pragma: no cover - needs the video model environment
        """Process one chunk (see :meth:`~stillface.features.video.models.FrameModel.run`)."""
        if self._model is None:
            from exordium.video.face.gaze.gazelle import GazelleWrapper

            self._model = GazelleWrapper(self.variant, device_id=0, autocast=True)
        height, width = frames[0].shape[:2]
        heads = [{r: _box(p.get(f"{r}.head")) for r in ROLES} for p in context.inputs["pose"]]
        records: list[Record] = [{} for _ in frames]
        for record in records:
            for role in ROLES:
                record.update(self._empty(role))
        with_heads = [
            k for k in range(len(frames)) if any(b is not None for b in heads[k].values())
        ]
        # Several frames per forward pass: the encoder sees each image alone and every head is
        # decoded on its own frame, so the outputs equal one-frame calls (checked: max |diff| 0).
        batch = int(self.options.get("batch", 8))
        for start in range(0, len(with_heads), batch):
            group = with_heads[start : start + batch]
            present = [{r: b for r, b in heads[k].items() if b is not None} for k in group]
            boxes = [
                [[b[0] / width, b[1] / height, b[2] / width, b[3] / height] for b in roles.values()]
                for roles in present
            ]
            out = self._model(np.stack([frames[k] for k in group]), boxes)
            maps = out.heatmap.float().cpu().numpy()
            inout = None if out.inout is None else out.inout.float().cpu().numpy()
            for g, k in enumerate(group):
                pose = context.inputs["pose"][k]
                for j, role in enumerate(present[g]):  # dict order = box order
                    partner = "baby" if role == "mother" else "mother"
                    score = None if inout is None else float(inout[g, j])
                    records[k].update(
                        self._role(role, partner, maps[g, j], score, pose, width, height)
                    )
        return records

    @staticmethod
    def _empty(role: str) -> Record:
        return {
            f"{role}.peak_x": NAN,
            f"{role}.peak_y": NAN,
            f"{role}.inout": NAN,
            f"{role}.mass_partner_head": NAN,
            f"{role}.mass_partner_hand": NAN,
            f"{role}.mass_partner_body": NAN,
            f"{role}.top": [NAN] * 9,
            f"{role}.heatmap": None,
        }

    @staticmethod
    def _role(
        role: str,
        partner: str,
        heatmap: np.ndarray,
        inout: float | None,
        pose: Record,
        width: int,
        height: int,
    ) -> Record:
        rows, cols = heatmap.shape
        r, c = np.unravel_index(int(np.argmax(heatmap)), heatmap.shape)
        hands = [_box(pose.get(f"{partner}.hand_left")), _box(pose.get(f"{partner}.hand_right"))]
        return {
            f"{role}.peak_x": (c + 0.5) / cols,
            f"{role}.peak_y": (r + 0.5) / rows,
            f"{role}.inout": NAN if inout is None else inout,
            f"{role}.mass_partner_head": mass_in_box(
                heatmap, _box(pose.get(f"{partner}.head")), width, height
            ),
            f"{role}.mass_partner_hand": sum(mass_in_box(heatmap, h, width, height) for h in hands),
            f"{role}.mass_partner_body": mass_in_box(
                heatmap, _box(pose.get(f"{partner}.box")), width, height
            ),
            f"{role}.top": top_peaks(heatmap),
            f"{role}.heatmap": pool_heatmap(heatmap).reshape(-1),
        }


@dataclass
class L2csStep:
    """L2CS-Net gaze angles on the face crops."""

    options: dict[str, Any] = field(default_factory=dict)
    name: str = "l2cs"
    requires: tuple[str, ...] = ("faces",)
    anchor: bool = False

    def __post_init__(self) -> None:
        """Set the step identity; the model itself loads on first use."""
        self.identity = {
            "model": "L2CS-Net ResNet50 Gaze360 (exordium)",
            "adapter": "1",
            "exordium": _version("exordium"),
        }
        self._model: Any = None

    def available(self) -> bool:
        """Whether the libraries of this model are installed."""
        return _importable("exordium", "torch")

    def run(
        self, frames: list[np.ndarray], context: ChunkContext
    ) -> list[Record]:  # pragma: no cover - needs the video model environment
        """Process one chunk (see :meth:`~stillface.features.video.models.FrameModel.run`)."""
        if self._model is None:
            from exordium.video.face.gaze.l2csnet import L2csNetWrapper

            self._model = L2csNetWrapper(device_id=0)
        records: list[Record] = [
            {f"{r}.{q}": NAN for r in ROLES for q in ("gaze_yaw", "gaze_pitch")} for _ in frames
        ]
        crops, owners = [], []
        for k, (frame, faces) in enumerate(zip(frames, context.inputs["faces"], strict=True)):
            for role in ROLES:
                face = _box(faces.get(f"{role}.face"))
                if face is not None:
                    crops.append(
                        cv2.resize(
                            square_crop(frame, face, 1.2), (448, 448), interpolation=cv2.INTER_AREA
                        )
                    )
                    owners.append((k, role))
        for start in range(0, len(crops), 32):
            yaw, pitch = self._model(crops[start : start + 32])
            for j, (k, role) in enumerate(owners[start : start + 32]):
                records[k][f"{role}.gaze_yaw"] = float(np.degrees(yaw[j].item()))
                records[k][f"{role}.gaze_pitch"] = float(np.degrees(pitch[j].item()))
        return records


EYE_SPAN_RATIO: float = 0.412
"""Eye corner-to-corner span as a share of the inter-eye distance (blinklinmult, measured)."""

EYE_CROP_SCALE: float = 2.0
"""Eye crop side as a multiple of the eye span (blinklinmult's training convention)."""


@dataclass
class BlinkStep:
    """BlinkLinMulT BlinkCNN eye-closure probability on eye crops around the YOLO11 eye keypoints.

    FaceMesh finds few landmarks in profile and downward views (0-55 % in the probe clips), so
    the crops come from the face detector's eye centres, sized as blinklinmult trains them:
    side = 2.0 x eye span, eye span = 0.412 x inter-eye distance.
    """

    options: dict[str, Any] = field(default_factory=dict)
    name: str = "blink"
    requires: tuple[str, ...] = ("faces",)
    anchor: bool = False

    def __post_init__(self) -> None:
        """Set the step identity; the model itself loads on first use."""
        self.identity = {
            "model": "blinklinmult blinkcnn on YOLO11 eye keypoints",
            "adapter": "2",
            "blinklinmult": _version("blinklinmult"),
        }
        self._model: Any = None

    def available(self) -> bool:
        """Whether the libraries of this model are installed."""
        return _importable("blinklinmult", "torch")

    def run(
        self, frames: list[np.ndarray], context: ChunkContext
    ) -> list[Record]:  # pragma: no cover - needs the video model environment
        """Process one chunk (see :meth:`~stillface.features.video.models.FrameModel.run`)."""
        if self._model is None:
            from blinklinmult import BlinkDetector

            self._model = BlinkDetector.from_pretrained("blinkcnn")
        size = int(self.options.get("eye_size", 64))
        records: list[Record] = []
        crops, owners = [], []
        for k, (frame, faces) in enumerate(zip(frames, context.inputs["faces"], strict=True)):
            record: Record = {}
            for role in ROLES:
                points = np.asarray(
                    faces.get(f"{role}.face_kpts")
                    if faces.get(f"{role}.face_kpts") is not None
                    else [NAN] * 10,
                    np.float64,
                ).reshape(5, 2)
                distance = (
                    float(np.linalg.norm(points[0] - points[1]))
                    if np.isfinite(points[:2]).all()
                    else NAN
                )
                span = EYE_SPAN_RATIO * distance
                record[f"{role}.eye_span"] = span
                record[f"{role}.closed_right"] = NAN
                record[f"{role}.closed_left"] = NAN
                if not np.isfinite(span) or span < 4.0:
                    continue
                half = EYE_CROP_SCALE * span / 2
                for side, centre in (("right", points[0]), ("left", points[1])):
                    box = [centre[0] - half, centre[1] - half, centre[0] + half, centre[1] + half]
                    crop = cv2.resize(
                        square_crop(frame, box), (size, size), interpolation=cv2.INTER_AREA
                    )
                    crops.append(np.transpose(crop.astype(np.float32) / 255.0, (2, 0, 1)))
                    owners.append((k, f"{role}.closed_{side}"))
            records.append(record)
        if crops:
            scores = np.asarray(self._model.score(np.stack(crops))).reshape(-1)
            for (k, key), score in zip(owners, scores, strict=True):
                records[k][key] = float(score)
        return records
