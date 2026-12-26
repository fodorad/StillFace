"""The model steps of a real run, built from the config."""

from collections.abc import Sequence

from stillface.features.video.adapters import (
    AnchorStep,
    BlinkStep,
    FaceMeshStep,
    FaceStep,
    GazelleStep,
    HeadPose360Step,
    L2csStep,
    PoseStep,
    StabilityStep,
)
from stillface.features.video.config import VideoConfig
from stillface.features.video.models import FrameModel
from stillface.features.video.page import PageStep

STEPS: dict[str, type] = {
    "anchors": AnchorStep,
    "pose": PoseStep,
    "stability": StabilityStep,
    "faces": FaceStep,
    "headpose360": HeadPose360Step,
    "facemesh": FaceMeshStep,
    "gazelle": GazelleStep,
    "page": PageStep,
    "l2cs": L2csStep,
    "blink": BlinkStep,
}
"""Every model step by name (its ``[models.<name>]`` config table), in dependency order."""


def build_models(config: VideoConfig) -> Sequence[FrameModel]:
    """Instantiate every step with its ``[models.<step>]`` options (models load lazily).

    Args:
        config: Video configuration.

    Returns:
        The enabled steps (``run.disabled_steps`` are left out); unavailable ones report it
        through ``available()``.
    """
    disabled = set(config.run.disabled_steps)
    return [
        cls(options=config.model_options(name))
        for name, cls in STEPS.items()
        if name not in disabled
    ]
