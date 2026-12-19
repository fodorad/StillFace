"""Hand-written fakes for the video tests: a synthetic frame source and deterministic models."""

from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

import numpy as np


def frame_pixels(index: int, size: tuple[int, int] = (8, 6)) -> np.ndarray:
    """Synthetic RGB frame whose pixels encode its index."""
    width, height = size
    frame = np.zeros((height, width, 3), np.uint8)
    frame[..., 0] = index % 256
    frame[..., 1] = (index // 256) % 256
    return frame


def pixel_index(frame: np.ndarray) -> int:
    """Inverse of :func:`frame_pixels`."""
    return int(frame[0, 0, 0]) + 256 * int(frame[0, 0, 1])


class FakeSource:
    """Frame source over synthetic clips: ``counts`` maps a clip path to ``(fps, n_frames)``."""

    def __init__(self, counts: dict[Path, tuple[float, int]]) -> None:
        self.counts = counts
        self.reads: list[tuple[Path, tuple[int, ...]]] = []

    def count(self, path: Path) -> tuple[float, int]:
        return self.counts[path]

    def read(self, path: Path, indices: Sequence[int]) -> Iterator[tuple[int, np.ndarray]]:
        wanted = tuple(sorted(int(i) for i in indices))
        self.reads.append((path, wanted))
        for index in wanted:
            yield index, frame_pixels(index)


class FakeModel:
    """Deterministic per-frame model: each record depends only on the frame (and its inputs).

    Attributes:
        name: Step name.
        identity: Identity hashed into the manifest.
        requires: Steps whose records are passed in.
        anchor: Whether this is the anchor step.
        fail_after: Raise on the call after this many successful calls (None = never).
        is_available: Value of :meth:`available`.
        calls: Frame indices seen, per call.
    """

    def __init__(
        self,
        name: str,
        requires: tuple[str, ...] = (),
        anchor: bool = False,
        fail_after: int | None = None,
        available: bool = True,
        version: str = "1",
    ) -> None:
        self.name = name
        self.identity: dict[str, Any] = {"model": f"fake-{name}", "version": version}
        self.requires = requires
        self.anchor = anchor
        self.fail_after = fail_after
        self.is_available = available
        self.calls: list[list[int]] = []

    def available(self) -> bool:
        return self.is_available

    def run(self, frames: list[np.ndarray], context: Any) -> list[dict[str, Any]]:
        if self.fail_after is not None and len(self.calls) >= self.fail_after:
            raise RuntimeError(f"{self.name}: simulated crash")
        indices = [pixel_index(f) for f in frames]
        assert indices == list(context.frames), "frames and context are misaligned"
        self.calls.append(indices)
        records = []
        for k, index in enumerate(indices):
            value = float(index) * 0.5
            for step in self.requires:
                value += float(context.inputs[step][k]["value"])
            if context.anchors is not None:
                value += 1000.0 * float(context.anchors[k]["anchor_frame"])
            records.append({"value": value, "label": f"{self.name}-{index % 3}"})
        return records
