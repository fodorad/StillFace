"""Crash-safe, append-only storage of per-frame model outputs, with the session bookkeeping.

Layout below the video output root::

    sessions/<sid>/manifest.json                      step identities, levels, errors
    sessions/<sid>/claim.json                         who is processing the session now
    sessions/<sid>/frames/<cam>_<phase>.json          frame map of each clip
    sessions/<sid>/raw/<step>/<cam>_<phase>/part-<first>-<last>.parquet
    sessions/<sid>/stale/<step>-<time>/               outputs of an outdated step identity
    PAUSE                                             ask running extractions to stop

A part file holds one chunk of one step, one row per canonical frame (``frame_idx``). It is
written under a hidden temporary name and renamed, so a killed run leaves at most a hidden
temporary file, which readers ignore (as they ignore exFAT ``._*`` files). What is done is
the union of the ``frame_idx`` of a step's parts; a restart computes only the rest.
"""

import hashlib
import json
import logging
import os
import shutil
import socket
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from stillface.features.io import write_atomic

logger = logging.getLogger(__name__)

FRAME_COLUMN: str = "frame_idx"
"""Column holding the canonical processed frame index of a row."""

PAUSE_FILE: str = "PAUSE"
"""File in the video output root that makes running extractions stop after their chunk."""


def identity_hash(identity: dict[str, Any]) -> str:
    """Short, order-independent hash of a step identity."""
    text = json.dumps(identity, sort_keys=True, default=str)
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def _visible(path: Path) -> bool:
    return not path.name.startswith(".")


class SessionStore:
    """Raw outputs of one session.

    Attributes:
        root: The session folder ``sessions/<sid>``.
    """

    def __init__(self, video_root: Path, session: str) -> None:
        self.root = video_root / "sessions" / session

    def clip_dir(self, step: str, clip_key: str) -> Path:
        """Folder of a step's part files for one clip."""
        return self.root / "raw" / step / clip_key

    def frames_path(self, clip_key: str) -> Path:
        """Frame map file of a clip."""
        return self.root / "frames" / f"{clip_key}.json"

    def parts(self, step: str, clip_key: str) -> list[Path]:
        """Complete part files of a step and clip, in name order."""
        folder = self.clip_dir(step, clip_key)
        if not folder.is_dir():
            return []
        return sorted(p for p in folder.glob("part-*.parquet") if _visible(p))

    def write_part(
        self, step: str, clip_key: str, frames: list[int], records: list[dict[str, Any]]
    ) -> Path:
        """Store one chunk of a step's records atomically.

        Args:
            step: Step name.
            clip_key: ``<camera>_<phase>``.
            frames: Canonical frame index of each record, ascending.
            records: One flat record per frame (scalars, strings, None or 1-D arrays).

        Returns:
            The written part file.

        Raises:
            ValueError: If the lengths differ or no frame is given.
        """
        if len(frames) != len(records) or not frames:
            raise ValueError(f"{step}/{clip_key}: {len(frames)} frames for {len(records)} records")
        table = pd.DataFrame.from_records([_cells(r) for r in records])
        table.insert(0, FRAME_COLUMN, np.asarray(frames, np.int64))
        path = self.clip_dir(step, clip_key) / f"part-{frames[0]:08d}-{frames[-1]:08d}.parquet"
        write_atomic(path, lambda tmp: table.to_parquet(tmp, index=False))
        return path

    def done(self, step: str, clip_key: str) -> set[int]:
        """Canonical frames a step has stored for a clip."""
        done: set[int] = set()
        for part in self.parts(step, clip_key):
            done.update(pd.read_parquet(part, columns=[FRAME_COLUMN])[FRAME_COLUMN].tolist())
        return done

    def read(self, step: str, clip_key: str) -> pd.DataFrame:
        """Every stored row of a step and clip, sorted by frame, one row per frame."""
        parts = [pd.read_parquet(p) for p in self.parts(step, clip_key)]
        if not parts:
            return pd.DataFrame({FRAME_COLUMN: pd.Series([], dtype=np.int64)})
        table = pd.concat(parts, ignore_index=True)
        table = table.drop_duplicates(FRAME_COLUMN, keep="last")
        return table.sort_values(FRAME_COLUMN, ignore_index=True)

    def records(self, step: str, clip_key: str, frames: list[int]) -> list[dict[str, Any]]:
        """Stored records of chosen frames, in the given order.

        Raises:
            KeyError: If a frame has no record.
        """
        table = self.read(step, clip_key).set_index(FRAME_COLUMN)
        missing = [f for f in frames if f not in table.index]
        if missing:
            raise KeyError(f"{step}/{clip_key}: no record for frames {missing[:5]}")
        rows = table.loc[frames]
        return [{k: _python(v) for k, v in row.items()} for _, row in rows.iterrows()]

    def retire(self, step: str) -> Path | None:
        """Move every output of a step to ``stale/`` (never deletes).

        Returns:
            The stale folder, or None if the step had no output.
        """
        source = self.root / "raw" / step
        if not source.exists():
            return None
        target = self.root / "stale" / f"{step}-{time.strftime('%Y%m%d-%H%M%S')}"
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(source), str(target))
        logger.info("Retired outdated %s outputs to %s", step, target)
        return target


def _cells(record: dict[str, Any]) -> dict[str, Any]:
    return {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in record.items()}


def _python(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value
    if isinstance(value, np.generic):
        return value.item()
    return value


@dataclass
class Manifest:
    """Bookkeeping of one session.

    Records which step identity produced the outputs, which levels are finished, which steps
    were unavailable and what failed.

    Attributes:
        session: Session id.
        steps: Step name mapped to ``{"identity": ..., "hash": ...}``.
        levels: Level name mapped to ``{"status": "done" | "failed", "time": ..., ...}``.
        unavailable: Level name mapped to the steps that could not run.
        errors: Failures, newest last.
    """

    session: str
    steps: dict[str, dict[str, Any]] = field(default_factory=dict)
    levels: dict[str, dict[str, Any]] = field(default_factory=dict)
    unavailable: dict[str, list[str]] = field(default_factory=dict)
    errors: list[dict[str, Any]] = field(default_factory=list)

    @classmethod
    def load(cls, path: Path, session: str) -> "Manifest":
        """Read a manifest, or start an empty one."""
        if not path.exists():
            return cls(session)
        data = json.loads(path.read_text())
        return cls(
            session=data["session"],
            steps=data.get("steps", {}),
            levels=data.get("levels", {}),
            unavailable=data.get("unavailable", {}),
            errors=data.get("errors", []),
        )

    def save(self, path: Path) -> None:
        """Write the manifest atomically."""
        data = {
            "session": self.session,
            "steps": self.steps,
            "levels": self.levels,
            "unavailable": self.unavailable,
            "errors": self.errors,
        }
        write_atomic(path, lambda tmp: tmp.write_text(json.dumps(data, indent=1, default=str)))

    def is_current(self, step: str, identity: dict[str, Any]) -> bool:
        """Whether the stored outputs of a step were made by this identity (or none exist)."""
        known = self.steps.get(step)
        return known is None or known["hash"] == identity_hash(identity)

    def record_identity(self, step: str, identity: dict[str, Any]) -> None:
        """Remember the identity now producing a step's outputs."""
        self.steps[step] = {"identity": identity, "hash": identity_hash(identity)}

    def add_error(self, where: str, error: BaseException) -> None:
        """Log a failure."""
        self.errors.append(
            {"where": where, "error": f"{type(error).__name__}: {error}", "time": time.time()}
        )


@dataclass(frozen=True)
class Claim:
    """Exclusive right of one process to work on a session.

    Attributes:
        path: Claim file.
        host: Host name of the owner.
        pid: Process id of the owner.
    """

    path: Path
    host: str
    pid: int

    @classmethod
    def acquire(cls, path: Path, stale_s: float) -> "Claim | None":
        """Claim a session, taking over a dead or silent owner's claim.

        Args:
            path: Claim file.
            stale_s: Heartbeat age after which a claim is considered abandoned.

        Returns:
            The claim, or None if a live process holds it.
        """
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists() and _is_stale(path, stale_s):
            logger.warning("Taking over the abandoned claim %s: %s", path, path.read_text())
            path.unlink(missing_ok=True)
        claim = cls(path, socket.gethostname(), os.getpid())
        data = {
            "host": claim.host,
            "pid": claim.pid,
            "started": time.time(),
            "heartbeat": time.time(),
        }
        try:
            fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            return None
        with os.fdopen(fd, "w") as handle:
            json.dump(data, handle)
        return claim

    def heartbeat(self) -> None:
        """Refresh the claim's heartbeat."""
        data = json.loads(self.path.read_text())
        data["heartbeat"] = time.time()
        write_atomic(self.path, lambda tmp: tmp.write_text(json.dumps(data)))

    def release(self) -> None:
        """Give the session back."""
        self.path.unlink(missing_ok=True)


def _is_stale(path: Path, stale_s: float) -> bool:
    try:
        data = json.loads(path.read_text())
    except (OSError, ValueError):
        return True
    if time.time() - float(data.get("heartbeat", 0.0)) > stale_s:
        return True
    if data.get("host") == socket.gethostname():
        try:
            os.kill(int(data["pid"]), 0)
        except ProcessLookupError:
            return True
        except PermissionError:
            return False
    return False


def pause_requested(video_root: Path) -> bool:
    """Whether the operator asked running extractions to stop."""
    return (video_root / PAUSE_FILE).exists()


def free_gb(path: Path) -> float:
    """Free space of the volume holding ``path``, in GB."""
    probe = path
    while not probe.exists():
        probe = probe.parent
    return shutil.disk_usage(probe).free / 1e9
