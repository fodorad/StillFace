"""Clips, native frames and the nested frame grids every step runs on.

The processed clips all run at one frame rate (60 fps, 50 fps in a few sessions), but the
camcorders recorded fewer real frames (window 50p, door 25i), so the processed clip repeats
some frames. A clip's :class:`FrameMap` finds the native rate from that repetition pattern
and maps every processed frame index to its *canonical* frame: the first frame of its run of
repeats. Every value is computed and stored once per canonical frame.

The levels form nested grids over the processed index: ``2hz`` = every 30th frame (60 fps)
⊂ ``10hz`` = every 6th ⊂ ``native`` = every canonical frame. Mapping a grid to canonical
frames keeps the nesting, so densifying only adds frames.
"""

import json
import logging
import subprocess
from collections.abc import Iterator, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Protocol

import numpy as np

from stillface.config import DatasetPaths
from stillface.constants import CLIP_CAMERAS, PHASES
from stillface.features.video.config import GridConfig

logger = logging.getLogger(__name__)

NATIVE: str = "native"
"""Name of the densest level: every canonical frame."""

CANDIDATE_RATES: tuple[float, ...] = (25.0, 30.0, 50.0)
"""Native frame rates tried below the processed rate (door camcorder 25i, window 50p)."""

NOMINAL_RATES: tuple[float, ...] = (50.0, 60.0)
"""Frame rates the processed clips were normalized to; a decoder's average rate (e.g. 59.965
for a variable-rate phone recording) is snapped to the nearest of them."""

MIN_CONTRAST: float = 1.6
"""Minimum ratio of the mean change of new frames to that of predicted repeats for a native
rate to be accepted; below it every processed frame counts as real."""


@dataclass(frozen=True)
class Clip:
    """One camera's clip of one phase.

    Attributes:
        session: Session id.
        camera: Camera name.
        phase: Phase name.
        path: Processed clip.
    """

    session: str
    camera: str
    phase: str
    path: Path

    @property
    def key(self) -> str:
        """``<camera>_<phase>``, the clip's name in every output folder."""
        return f"{self.camera}_{self.phase}"


def discover_clips(
    paths: DatasetPaths, session: str, skip_baseline_cameras: Sequence[str] = ()
) -> list[Clip]:
    """Existing processed clips of a session, in phase then camera order.

    Args:
        paths: Dataset locations.
        session: Session id.
        skip_baseline_cameras: Cameras left out of the baseline phase.

    Returns:
        The clips that exist on disk.
    """
    clips = []
    for phase in PHASES:
        for camera in CLIP_CAMERAS:
            if phase == "baseline" and camera in skip_baseline_cameras:
                continue
            path = paths.phase_clip(session, camera, phase)
            if path.exists():
                clips.append(Clip(session, camera, phase, path))
    return clips


@dataclass(frozen=True)
class FrameMap:
    """Native frames of one clip.

    Attributes:
        processed_fps: Frame rate of the processed clip.
        n_frames: Number of processed frames.
        native_fps: Detected real frame rate (equal to ``processed_fps`` if no repeats).
        offset: Phase of the repeat pattern, in processed frames.
        contrast: Mean change of new frames over mean change of predicted repeats (1.0 when
            no pattern was fitted).
    """

    processed_fps: float
    n_frames: int
    native_fps: float
    offset: float = 0.0
    contrast: float = 1.0

    def native_index(self) -> np.ndarray:
        """Native frame number of every processed frame, shape ``(n_frames,)``."""
        index = np.arange(self.n_frames, dtype=np.float64)
        if self.native_fps >= self.processed_fps:
            return index.astype(np.int64)
        return np.floor((index + self.offset) * self.native_fps / self.processed_fps).astype(
            np.int64
        )

    def canonical(self) -> np.ndarray:
        """Canonical (first repeated) processed index of every processed frame."""
        native = self.native_index()
        first = np.r_[True, np.diff(native) != 0]
        return np.maximum.accumulate(np.where(first, np.arange(self.n_frames), 0))

    def level_frames(self, level: str, grid: GridConfig) -> np.ndarray:
        """Sorted canonical frames of a level.

        Args:
            level: A name of ``grid.levels`` or :data:`NATIVE`.
            grid: Grid configuration.

        Returns:
            Unique canonical processed indices, ascending.

        Raises:
            ValueError: If the level is unknown or its rate does not divide the clip's rate.
        """
        canonical = self.canonical()
        if level == NATIVE:
            return np.unique(canonical)
        if level not in grid.levels:
            raise ValueError(f"Unknown level {level!r}, expected {sorted(grid.levels)} or native")
        step = self.processed_fps / grid.levels[level]
        if abs(step - round(step)) > 1e-6:
            raise ValueError(
                f"Level {level} ({grid.levels[level]} Hz) does not divide {self.processed_fps} fps"
            )
        return np.unique(canonical[:: int(round(step))])

    def to_dict(self) -> dict[str, float | int]:
        """JSON-ready form."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, float | int]) -> "FrameMap":
        """Inverse of :meth:`to_dict`."""
        return cls(
            processed_fps=float(data["processed_fps"]),
            n_frames=int(data["n_frames"]),
            native_fps=float(data["native_fps"]),
            offset=float(data["offset"]),
            contrast=float(data["contrast"]),
        )


def fit_native_rate(
    diffs: np.ndarray,
    processed_fps: float,
    candidates: Sequence[float] = CANDIDATE_RATES,
    min_contrast: float = MIN_CONTRAST,
    offset_step: float = 0.1,
) -> tuple[float, float, float]:
    """Find the native rate and phase whose repeat pattern best explains the frame changes.

    For a candidate rate ``r`` and offset ``o``, processed frame ``i`` shows native frame
    ``floor((i + o) * r / fps)``; frames whose native number equals their predecessor's are
    predicted repeats. The score is the mean change of predicted new frames divided by the
    mean change of predicted repeats; a wrong rate or phase mixes the two and lowers it.

    Args:
        diffs: Mean absolute grey change from each frame to the next, shape ``(n - 1,)``.
        processed_fps: Rate of the processed clip.
        candidates: Native rates to try (only those below ``processed_fps``).
        min_contrast: Minimum score to accept a rate.
        offset_step: Resolution of the phase search, in processed frames.

    Returns:
        ``(native_fps, offset, contrast)``; ``(processed_fps, 0.0, best score or 1.0)`` when
        no candidate reaches ``min_contrast``.
    """
    best = (processed_fps, 0.0, 1.0)
    index = np.arange(len(diffs) + 1, dtype=np.float64)
    for rate in candidates:
        if rate >= processed_fps:
            continue
        for offset in np.arange(0.0, processed_fps / rate, offset_step):
            native = np.floor((index + offset) * rate / processed_fps)
            repeat = np.diff(native) == 0
            if repeat.all() or not repeat.any():
                continue
            score = float(diffs[~repeat].mean() / max(diffs[repeat].mean(), 1e-6))
            if score > best[2]:
                best = (float(rate), round(float(offset), 6), score)
    if best[2] < min_contrast:
        return processed_fps, 0.0, best[2]
    return best


def grey_diffs(path: Path, size: tuple[int, int], max_frames: int) -> np.ndarray:
    """Mean absolute grey change between consecutive frames, on a downscaled decode.

    Only the start of the clip is read: a camcorder's repeat pattern is constant over a clip.

    Args:
        path: Video file.
        size: ``(width, height)`` of the downscaled grey frames.
        max_frames: Frames decoded at most.

    Returns:
        Float array of length ``min(n_frames, max_frames) - 1``.
    """
    width, height = size
    raw = subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-i",
            str(path),
            "-frames:v",
            str(max_frames),
            "-vf",
            f"scale={width}:{height},format=gray",
            "-f",
            "rawvideo",
            "-",
        ],
        capture_output=True,
        check=True,
    ).stdout
    frames = np.frombuffer(raw, np.uint8).reshape(-1, height, width).astype(np.float32)
    return np.abs(np.diff(frames, axis=0)).mean(axis=(1, 2))


def build_frame_map(path: Path, grid: GridConfig, source: "FrameSource") -> FrameMap:
    """Measure a clip and detect its native frames.

    Args:
        path: Processed clip.
        grid: Grid configuration (downscale size, frames read for the fit).
        source: Frame source whose decoded frame count is authoritative (container headers
            can disagree by a few frames).

    Returns:
        The clip's frame map.
    """
    measured, n_frames = source.count(path)
    fps = nominal_rate(measured)
    diffs = grey_diffs(path, grid.duplicate_size, grid.fit_frames)
    native, offset, contrast = fit_native_rate(diffs, fps)
    logger.info(
        "%s: %.4g fps processed, native %.4g fps (contrast %.2f)", path, fps, native, contrast
    )
    return FrameMap(fps, n_frames, native, offset, round(contrast, 4))


def nominal_rate(measured: float, tolerance: float = 0.01) -> float:
    """Snap a measured average frame rate to the processed clips' nominal rate.

    Raises:
        ValueError: If no nominal rate is within ``tolerance`` (relative).
    """
    for rate in NOMINAL_RATES:
        if abs(measured - rate) <= tolerance * rate:
            return rate
    raise ValueError(f"Frame rate {measured:.3f} is not one of the nominal rates {NOMINAL_RATES}")


def save_frame_map(frame_map: FrameMap, path: Path) -> None:
    """Write a frame map as JSON (atomic)."""
    from stillface.features.io import write_atomic

    write_atomic(path, lambda tmp: tmp.write_text(json.dumps(frame_map.to_dict(), indent=1)))


def load_frame_map(path: Path) -> FrameMap:
    """Read a frame map written by :func:`save_frame_map`."""
    return FrameMap.from_dict(json.loads(path.read_text()))


class FrameSource(Protocol):
    """Decodes chosen frames of a clip."""

    def count(self, path: Path) -> tuple[float, int]:
        """Frame rate and number of decodable frames of a clip."""
        ...

    def read(self, path: Path, indices: Sequence[int]) -> Iterator[tuple[int, np.ndarray]]:
        """Yield ``(index, RGB uint8 frame of shape (H, W, 3))`` for ascending ``indices``."""
        ...


class TorchcodecSource:
    """Frame source on torchcodec (exact frame indices, batched seeks).

    One decoder is kept per clip (exact seek mode scans the whole file when it opens, which is
    slow on the USB disk), and FFmpeg picks its own thread count; both leave the decoded pixels
    unchanged (checked bit for bit).

    Attributes:
        batch: Frames decoded per torchcodec call.
        keep: Decoders kept open (most recently used clips).
    """

    def __init__(self, batch: int = 32, keep: int = 2) -> None:
        self.batch = batch
        self.keep = keep
        self._decoders: dict[str, object] = {}

    def _decoder(self, path: Path):  # noqa: ANN202 - torchcodec type, imported lazily
        from torchcodec.decoders import VideoDecoder

        key = str(path)
        if key in self._decoders:
            self._decoders[key] = self._decoders.pop(key)  # most recently used last
        else:
            if len(self._decoders) >= self.keep:
                self._decoders.pop(next(iter(self._decoders)))
            self._decoders[key] = VideoDecoder(key, seek_mode="exact", num_ffmpeg_threads=0)
        return self._decoders[key]

    def count(self, path: Path) -> tuple[float, int]:
        """Average frame rate and exact frame count (exact seek mode scans the file)."""
        meta = self._decoder(path).metadata
        return float(meta.average_fps or 0.0), int(meta.num_frames or 0)

    def read(self, path: Path, indices: Sequence[int]) -> Iterator[tuple[int, np.ndarray]]:
        """Yield the requested frames as RGB uint8 ``(H, W, 3)`` arrays."""
        decoder = self._decoder(path)
        wanted = sorted(int(i) for i in indices)
        for start in range(0, len(wanted), self.batch):
            batch = wanted[start : start + self.batch]
            frames = decoder.get_frames_at(indices=batch).data
            for index, frame in zip(batch, frames, strict=True):
                yield index, frame.permute(1, 2, 0).numpy()


def warm_file_cache(path: Path, block: int = 16 << 20) -> None:
    """Read a file once so the operating system caches it (the next clip, while this one runs).

    Args:
        path: File to read.
        block: Read size in bytes.
    """
    with open(path, "rb") as handle:
        while handle.read(block):
            pass
