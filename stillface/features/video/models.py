"""What the extraction needs from a model step.

Every model runs behind :class:`FrameModel`: it receives the decoded frames of one chunk and
the stored records of the steps it depends on, and returns one flat record per frame. A
record may depend only on its own frame, its inputs, the nearest anchor record and the
clip's anchor frames, never on other frames of the chunk or on earlier calls: that is
what makes a sparse run plus a densifying run equal to a dense run.
"""

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np

from stillface.features.video.frames import Clip

Record = dict[str, Any]
"""One frame's output of one step: flat keys (``"<role>.<quantity>"``) to scalars, strings,
None or 1-D arrays."""


@dataclass(frozen=True)
class ChunkContext:
    """Everything a step may use besides the frames.

    Attributes:
        clip: The clip being processed.
        frames: Canonical frame index of each frame of the chunk.
        inputs: Records of the required steps, aligned with ``frames``.
        anchors: Nearest anchor record of each frame (None for anchor steps or without
            anchors).
        frame_at: Reads a frame of the clip by its index (an anchor frame, for instance); frames
            of the current chunk come from memory.
    """

    clip: Clip
    frames: list[int]
    inputs: dict[str, list[Record]] = field(default_factory=dict)
    anchors: list[Record | None] | None = None
    frame_at: Callable[[int], np.ndarray] | None = None


class FrameModel(Protocol):
    """A model step.

    Attributes:
        name: Step name, used for the output folder and in the manifest.
        identity: Model id, weights revision and adapter version; a change recomputes the
            step (with the config section hash added by the extractor).
        requires: Steps whose records the step reads.
        anchor: True for the anchor step, which runs on the whole anchor grid of a clip
            before any other step.
    """

    name: str
    identity: dict[str, Any]
    requires: tuple[str, ...]
    anchor: bool

    def available(self) -> bool:
        """Whether the model can run here (installed, weights present)."""
        ...

    def run(self, frames: list[np.ndarray], context: ChunkContext) -> list[Record]:
        """Process one chunk.

        Args:
            frames: RGB uint8 frames ``(H, W, 3)``, aligned with ``context.frames``.
            context: Inputs and clip information.

        Returns:
            One record per frame.
        """
        ...


def dependency_order(models: list[FrameModel]) -> list[FrameModel]:
    """Anchor steps first, then every step after the steps it requires.

    Raises:
        ValueError: On an unknown requirement or a cycle.
    """
    by_name = {m.name: m for m in models}
    ordered: list[FrameModel] = []
    state: dict[str, str] = {}

    def visit(model: FrameModel) -> None:
        if state.get(model.name) == "done":
            return
        if state.get(model.name) == "visiting":
            raise ValueError(f"Dependency cycle at step {model.name}")
        state[model.name] = "visiting"
        for need in model.requires:
            if need not in by_name:
                raise ValueError(f"Step {model.name} requires unknown step {need}")
            visit(by_name[need])
        state[model.name] = "done"
        ordered.append(model)

    for model in sorted(models, key=lambda m: not m.anchor):
        visit(model)
    return ordered
