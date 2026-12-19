"""Configuration of the video extraction.

Every grid, threshold and budget lives here, never in the code. Each model step hashes its
own section into the session manifest, so changing a value recomputes only the steps that
read it.
"""

import hashlib
import json
import tomllib
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any

from stillface.features.config import ConfigError, config_from_dict

CONFIG_VERSION: int = 1
"""Supported version of the video config file format."""

DEFAULT_CONFIG_PATH: Path = Path(__file__).with_name("default_config.toml")
"""Config file shipped with the package."""


@dataclass(frozen=True)
class GridConfig:
    """Frame grids.

    Attributes:
        levels: Sparse level name mapped to its rate in Hz. Every rate must divide the
            processed frame rate of every clip, and each level must be a subset of the next
            denser one (2 Hz ⊂ 10 Hz). ``native`` is implicit: every real frame.
        anchor_level: Level whose frames always run the anchor step completely first.
        duplicate_size: Width and height of the downscaled grey frame of the duplicate test.
        fit_frames: Frames read from the clip start to fit the repeat pattern.
    """

    levels: dict[str, float] = field(
        default_factory=lambda: {"0.5hz": 0.5, "2hz": 2.0, "10hz": 10.0}
    )
    anchor_level: str = "0.5hz"
    duplicate_size: tuple[int, int] = (64, 36)
    fit_frames: int = 3600


@dataclass(frozen=True)
class RunConfig:
    """Scheduling and safety limits of a run.

    Attributes:
        chunk_frames: Requested frames decoded and processed together; a crash loses at most
            one chunk.
        disk_reserve_gb: The run stops before a session if the output volume has less free
            space than this.
        claim_stale_s: A claim whose heartbeat is older than this is taken over.
        first_sessions: Sessions processed first (the report's showcase sessions).
        order_seed: Seed of the stratified session order after ``first_sessions``.
        analysis_column: Metadata column flagging analysed sessions.
        disabled_steps: Model steps left out of the run (and out of the rules), e.g. to save time;
            enabling one later fills it in for every session without touching the others.
        skip_baseline_cameras: Cameras not processed in the baseline (the mother phone is
            empty there: the mother sits next to the baby).
    """

    chunk_frames: int = 300
    disk_reserve_gb: float = 20.0
    claim_stale_s: float = 1800.0
    first_sessions: tuple[str, ...] = ("585803", "646410")
    order_seed: int = 11
    analysis_column: str = "Analysis"
    skip_baseline_cameras: tuple[str, ...] = ("mother",)
    disabled_steps: tuple[str, ...] = ()


@dataclass(frozen=True)
class VideoConfig:
    """Whole video extraction configuration.

    Attributes:
        version: Config file format version.
        grid: Frame grids.
        run: Scheduling limits.
        models: Per-step model settings (free-form tables), hashed into each step's identity.
    """

    version: int = CONFIG_VERSION
    grid: GridConfig = field(default_factory=GridConfig)
    run: RunConfig = field(default_factory=RunConfig)
    models: dict[str, dict[str, Any]] = field(default_factory=dict)

    def model_options(self, step: str) -> dict[str, Any]:
        """Settings of one model step (empty if the config has none)."""
        return dict(self.models.get(step, {}))

    def section_hash(self, step: str) -> str:
        """Short hash of the settings a step's records depend on.

        Covers the step's model table and the grid settings that shape a record: the anchor
        level and its rate (the nearest anchor feeds every record), the duplicate test and the
        repeat-pattern fit. The other sparse levels only choose which frames run, never what a
        frame yields, so adding a denser level keeps every stored output current.
        """
        grid = asdict(self.grid)
        grid["levels"] = {self.grid.anchor_level: self.grid.levels[self.grid.anchor_level]}
        payload = {"model": self.model_options(step), "grid": grid}
        text = json.dumps(payload, sort_keys=True, default=str)
        return hashlib.sha256(text.encode()).hexdigest()[:16]


def load_video_config(path: Path = DEFAULT_CONFIG_PATH) -> VideoConfig:
    """Load and validate the video configuration.

    The ``models`` table is free-form (each adapter reads its own options); the other
    sections are strictly typed.

    Args:
        path: TOML file.

    Returns:
        The configuration.

    Raises:
        stillface.features.config.ConfigError: If the file is invalid.
    """
    data = tomllib.loads(path.read_text())
    models = data.pop("models", {})
    if not isinstance(models, dict) or not all(isinstance(v, dict) for v in models.values()):
        raise ConfigError(f"{path}: [models] must hold one table per step")
    config = config_from_dict(data, VideoConfig, CONFIG_VERSION, str(path))
    return replace(config, models=models)
