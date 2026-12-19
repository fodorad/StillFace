"""Per-session signal tables of the derived layer, and their legend.

One row per time point of the requested level (2 Hz, 10 Hz or native) and phase; columns
are named ``<source>.<quantity>.<role>.<camera>`` (``scene`` and ``dyad`` stand in for the
role where a value belongs to the camera or to the pair). The same names are used in the
xlsx, the report and the QC video timeline. Values of a grid frame come from its canonical
(first repeated) frame.
"""

import logging
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from stillface.constants import PHASES
from stillface.features.io import write_atomic
from stillface.features.video.config import VideoConfig
from stillface.features.video.frames import load_frame_map
from stillface.features.video.store import FRAME_COLUMN, SessionStore
from stillface.features.video.vfoa import (
    CLOSE_CAMERA,
    ROLES,
    VfoaConfig,
    _vectors,
    camera_labels,
    drop_small_partner,
    fuse,
    geodesic_speed,
    moving_mask,
    smooth_labels,
)

logger = logging.getLogger(__name__)

STEPS: tuple[str, ...] = (
    "pose",
    "stability",
    "faces",
    "headpose360",
    "facemesh",
    "gazelle",
    "l2cs",
    "blink",
)
"""Raw steps merged into a clip table (the anchors only feed the pose step)."""

CONTINUOUS: tuple[tuple[str, str], ...] = (
    ("gazelle", "inout"),
    ("gazelle", "peak_x"),
    ("gazelle", "peak_y"),
    ("gazelle", "mass_partner_head"),
    ("gazelle", "mass_partner_hand"),
    ("gazelle", "mass_partner_body"),
    ("headpose360", "yaw"),
    ("headpose360", "pitch"),
    ("headpose360", "roll"),
    ("facemesh", "yaw"),
    ("facemesh", "pitch"),
    ("facemesh", "roll"),
    ("l2cs", "gaze_yaw"),
    ("l2cs", "gaze_pitch"),
    ("blink", "closed_right"),
    ("blink", "closed_left"),
    ("pose", "head_size"),
    ("faces", "face_score"),
)
"""Raw per-role quantities copied into the signal table (``<source>.<quantity>``)."""


def clip_table(
    store: SessionStore, clip_key: str, level: str, config: VideoConfig
) -> pd.DataFrame | None:
    """Merged raw records of one clip on the level's grid.

    Returns:
        One row per grid frame (``frame_idx`` = the grid frame, ``time_s``), columns
        ``<step>.<key>``; None if the clip has no frame map or no pose records.
    """
    frames_path = store.frames_path(clip_key)
    if not frames_path.exists():
        return None
    frame_map = load_frame_map(frames_path)
    canonical = frame_map.canonical()
    step = (
        frame_map.processed_fps / config.grid.levels[level] if level in config.grid.levels else 1.0
    )
    grid = np.arange(0, frame_map.n_frames, int(round(step)))
    table = pd.DataFrame(
        {FRAME_COLUMN: grid, "canonical": canonical[grid], "time_s": grid / frame_map.processed_fps}
    )
    merged = None
    for name in STEPS:
        if name in config.run.disabled_steps:
            continue  # outputs from before the step was disabled are kept on disk but not used
        raw = store.read(name, clip_key)
        if len(raw) == 0:
            continue
        raw = raw.rename(
            columns={c: f"{name}.{c}" for c in raw.columns if c != FRAME_COLUMN}
        ).rename(columns={FRAME_COLUMN: "canonical"})
        merged = raw if merged is None else merged.merge(raw, on="canonical", how="outer")
    if merged is None or "pose.width" not in merged:
        return None
    table = table.merge(merged, on="canonical", how="left")
    return table[table["pose.width"].notna()].reset_index(drop=True)


def phase_signals(
    store: SessionStore,
    phase: str,
    cameras: Sequence[str],
    level: str,
    config: VideoConfig,
    vfoa: VfoaConfig,
) -> pd.DataFrame | None:
    """Signal table of one phase (all cameras of the phase, fused columns added)."""
    per_camera: dict[str, pd.DataFrame] = {}
    for camera in cameras:
        table = clip_table(store, f"{camera}_{phase}", level, config)
        if table is not None and len(table):
            per_camera[camera] = table
    if not per_camera:
        return None
    lookers = ("baby",) if phase == "baseline" else ROLES
    columns: dict[str, pd.Series] = {}
    labels: dict[str, dict[str, pd.Series]] = {r: {} for r in lookers}
    weights: dict[str, dict[str, pd.Series]] = {r: {} for r in lookers}
    speeds: dict[str, dict[str, pd.Series]] = {r: {} for r in ROLES}
    times = sorted(set().union(*(set(np.round(t["time_s"], 3)) for t in per_camera.values())))
    index = pd.Index(times, name="time_s")
    for camera, table in per_camera.items():
        table = table.copy()
        table.index = pd.Index(np.round(table["time_s"], 3), name="time_s")
        table = drop_small_partner(table, camera, vfoa.min_partner_head)
        threshold = vfoa.move_px_close if camera in CLOSE_CAMERA.values() else vfoa.move_px
        corner = table.get("stability.corner", pd.Series(np.nan, index=table.index)).to_numpy(float)
        table["moving"] = moving_mask(
            corner, table.index.to_numpy(float), threshold, vfoa.move_window_s
        )
        columns[f"stability.corner.scene.{camera}"] = pd.Series(corner, index=table.index)
        columns[f"stability.moving.scene.{camera}"] = table["moving"]
        for role in ROLES:
            for source, quantity in CONTINUOUS:
                key = f"{source}.{role}.{quantity}"
                if key in table:
                    columns[f"{source}.{quantity}.{role}.{camera}"] = pd.to_numeric(
                        table[key], errors="coerce"
                    )
            rotation = _vectors(
                table.get(
                    f"headpose360.{role}.rotation",
                    pd.Series([None] * len(table), index=table.index),
                ),
                9,
            )
            speed = pd.Series(
                geodesic_speed(rotation, table.index.to_numpy(float)), index=table.index
            )
            columns[f"headpose360.speed.{role}.{camera}"] = speed
            speeds[role][camera] = speed
        for looker in lookers:
            result = camera_labels(table, camera, looker, vfoa)
            result["label"] = smooth_labels(
                result["label"].to_numpy(), table.index.to_numpy(float), vfoa.smooth_s
            )
            result.loc[result["label"] == "not_codable", "reliability"] = 0.0
            for name in ("label", "reason", "reliability", "angle"):
                quantity = "angle_to_camera" if name == "angle" else name
                columns[f"vfoa.{quantity}.{looker}.{camera}"] = result[name]
            labels[looker][camera] = result["label"]
            weights[looker][camera] = result["reliability"]
    out = pd.DataFrame({k: v.reindex(index) for k, v in columns.items()}, index=index)
    for looker in lookers:
        aligned = {c: s.reindex(index).fillna("not_codable") for c, s in labels[looker].items()}
        aligned_w = {c: s.reindex(index).fillna(0.0) for c, s in weights[looker].items()}
        fused = fuse(aligned, aligned_w, looker)
        out[f"vfoa.label.{looker}.fused"] = fused["label"]
        out[f"vfoa.agreement.{looker}.fused"] = fused["agreement"]
        out[f"vfoa.n_cameras.{looker}.fused"] = fused["n_cameras"]
        best = pd.DataFrame({c: s.reindex(index) for c, s in aligned_w.items()}).idxmax(axis=1)
        speed = pd.DataFrame({c: s.reindex(index) for c, s in speeds[looker].items()})
        out[f"headpose360.speed.{looker}.fused"] = [
            speed.at[t, c] if isinstance(c, str) and c in speed else np.nan for t, c in best.items()
        ]
    if "mother" in lookers:
        out["vfoa.mutual.dyad.fused"] = (out["vfoa.label.baby.fused"] == "mother_face") & (
            out["vfoa.label.mother.fused"] == "baby"
        )
    out.insert(0, "phase", phase)
    return out.reset_index()


def session_signals(
    video_root: Path,
    session: str,
    cameras_by_phase: dict[str, list[str]],
    level: str,
    config: VideoConfig,
    vfoa: VfoaConfig | None = None,
) -> pd.DataFrame:
    """Signal table of a whole session (phases in protocol order) at a level."""
    store = SessionStore(video_root, session)
    vfoa = vfoa or VfoaConfig()
    parts = []
    for phase in PHASES:
        cameras = cameras_by_phase.get(phase, [])
        table = phase_signals(store, phase, cameras, level, config, vfoa)
        if table is not None:
            parts.append(table)
    if not parts:
        return pd.DataFrame()
    table = pd.concat(parts, ignore_index=True)
    table.insert(0, "session", session)
    return table


def write_session_signals(video_root: Path, session: str, table: pd.DataFrame, level: str) -> Path:
    """Store a session's signal table as ``derived/signals_<level>.parquet`` (atomic)."""
    path = SessionStore(video_root, session).root / "derived" / f"signals_{level}.parquet"
    write_atomic(path, lambda tmp: table.to_parquet(tmp, index=False))
    return path


SOURCES: dict[str, str] = {
    "gazelle": (
        "Gaze-LLE ViT-L/14 ChildPlay with in/out head (exordium), bf16 on MPS, one frame per call"
    ),
    "headpose360": (
        "6DRepNet360 full-range head pose (exordium) on the RTMW skeleton-anchored head box"
    ),
    "facemesh": (
        "MediaPipe FaceMesh 478 landmarks on the YOLO11 face crop, head pose by solvePnP on a "
        "generic face model"
    ),
    "l2cs": "L2CS-Net ResNet-50 (Gaze360) on the YOLO11 face crop",
    "blink": "BlinkLinMulT BlinkCNN on 64x64 eye crops around the YOLO11 eye keypoints",
    "pose": "RTMW-x whole-body pose (rtmlib) on YOLO11x / Grounding DINO person boxes",
    "faces": "YOLO11s-pose WIDER FACE detector (exordium), face matched to the role's head box",
    "stability": (
        "ORB + RANSAC similarity of the frame's background against its nearest anchor frame"
    ),
    "vfoa": (
        "rule-based visual focus of attention from the signals above "
        "(stillface.features.video.vfoa)"
    ),
}
"""Where each source of the signal table comes from."""

QUANTITIES: dict[str, tuple[str, str]] = {
    "inout": ("continuous", "probability that the gaze target is inside the image"),
    "peak_x": ("continuous", "x of the gaze heatmap maximum, 0-1 of the image width"),
    "peak_y": ("continuous", "y of the gaze heatmap maximum, 0-1 of the image height"),
    "mass_partner_head": ("continuous", "share of the gaze heatmap inside the partner's head box"),
    "mass_partner_hand": (
        "continuous",
        "share of the gaze heatmap inside the partner's hand boxes",
    ),
    "mass_partner_body": ("continuous", "share of the gaze heatmap inside the partner's body box"),
    "yaw": ("continuous", "head yaw in degrees (camera coordinates)"),
    "pitch": ("continuous", "head pitch in degrees (camera coordinates)"),
    "roll": ("continuous", "head roll in degrees (camera coordinates)"),
    "speed": (
        "continuous",
        (
            "head angular speed in deg/s (geodesic angle between consecutive rotations; "
            "camera-independent)"
        ),
    ),
    "gaze_yaw": ("continuous", "gaze yaw in degrees (0 = towards the camera)"),
    "gaze_pitch": ("continuous", "gaze pitch in degrees (0 = towards the camera)"),
    "closed_right": ("continuous", "probability that the right eye is closed"),
    "closed_left": ("continuous", "probability that the left eye is closed"),
    "head_size": (
        "continuous",
        "face extent in pixels (largest distance of visible face keypoints)",
    ),
    "face_score": ("continuous", "face detector confidence"),
    "corner": (
        "continuous",
        (
            "largest image-corner displacement against the nearest anchor frame (<= 2 s "
            "earlier), 1920-px units"
        ),
    ),
    "moving": (
        "thresholded",
        "camera moved or zoomed (corner shift change > 12 px camcorders / 30 px phones within 1 s)",
    ),
    "angle_to_camera": (
        "continuous",
        (
            "angle between the gaze (L2CS; else the head, 6DRepNet360) and the line to this "
            "camera, degrees"
        ),
    ),
    "reliability": (
        "continuous",
        (
            "vote weight of this camera: head and face found, head size, Gaze-LLE in/out, "
            "close-camera prior; 0 if not codable"
        ),
    ),
    "label": (
        "thresholded",
        (
            "VFOA class: baby mother_face / mother_hand / environment / not_codable; mother "
            "baby / environment / not_codable; per camera after a 1.5 s majority filter"
        ),
    ),
    "reason": ("thresholded", "why a frame is not codable: no_head / eyes_closed / camera_moving"),
    "agreement": ("continuous", "weight share of the winning class among the voting cameras"),
    "n_cameras": ("continuous", "number of cameras that voted (codable)"),
    "mutual": (
        "thresholded",
        "mutual gaze: baby on the mother's face and mother on the baby (fused labels)",
    ),
}
"""Meaning of each quantity and whether it is continuous or thresholded."""


def legend(columns: Sequence[str], level: str) -> pd.DataFrame:
    """Two-column legend (signal name, description) of a signal table.

    Args:
        columns: Column names of the table.
        level: Level of the table (its resolution).

    Returns:
        One row per column.
    """
    rows = []
    for name in columns:
        parts = name.split(".")
        if len(parts) != 4:
            rows.append(
                (
                    name,
                    {
                        "session": "session id",
                        "phase": "protocol phase",
                        "time_s": "seconds from the phase start",
                    }.get(name, ""),
                )
            )
            continue
        source, quantity, role, camera = parts
        kind, meaning = QUANTITIES.get(quantity, ("continuous", quantity))
        where = "fused over cameras" if camera == "fused" else f"{camera} camera"
        who = {"scene": "the camera", "dyad": "the mother-baby pair"}.get(role, f"the {role}")
        origin = SOURCES.get(source, source)
        text = f"{kind}; {meaning}; of {who}; {where}; source: {origin}; resolution: {level} grid"
        rows.append((name, text))
    return pd.DataFrame(rows, columns=["signal", "description"])
