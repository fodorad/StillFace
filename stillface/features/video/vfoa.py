"""Derived layer: per-camera visual focus of attention, reliability, fusion and head speed.

Everything here is recomputed from the raw per-frame records, so it can change (thresholds,
rules) without touching the model outputs, and a densified run simply yields more rows.

Classes (the agreed scheme, 2026-12-01):

* baby: ``mother_face`` / ``mother_hand`` / ``environment`` / ``not_codable``;
* mother: ``baby`` / ``environment`` / ``not_codable``;
* ``mother_hand`` only from the baby camera (the side cameras rarely see the hands).

Per-camera rules (θ = ``angle_deg``):

* **The looker's close camera** (baby camera for the baby, mother camera for the mother; it
  sits next to the partner's head): partner face if the eyes (L2CS) or, without a face, the
  head (6DRepNet360) point within θ of the camera, or the Gaze-LLE peak is on the partner's
  head; the mother's hand if the peak is in one of her hand boxes; else environment.
* **Other cameras**: partner face if the Gaze-LLE peak (argmax, not the heatmap mass, which
  saturates when the partner fills the view) lies in the partner's head box (+ margin) with
  in/out above its threshold; else environment.
* **Not codable**: no head of the looker, both eyes closed (BlinkCNN), or the camera moving.

Fusion: each camera's label votes with its reliability (head found, face found, head size,
Gaze-LLE in/out, camera steady) times a prior for the looker's close camera; the label with
the largest weight wins, with its weight share (``agreement``) and the number of voting
cameras.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

ROLES: tuple[str, str] = ("mother", "baby")
"""Roles."""

PARTNER: dict[str, str] = {"mother": "baby", "baby": "mother"}
"""Partner of each role."""

CLOSE_CAMERA: dict[str, str] = {"baby": "baby", "mother": "mother"}
"""The close camera of each looker: the phone filming them, placed beside the partner's head."""

FACE_CLASS: dict[str, str] = {"baby": "mother_face", "mother": "baby"}
"""Label of looking at the partner's face, by looker."""

HAND: str = "mother_hand"
"""Label of the baby looking at the mother's hand."""

ENVIRONMENT: str = "environment"
"""Label of looking anywhere else."""

NOT_CODABLE: str = "not_codable"
"""Label when the gaze cannot be judged."""

LABELS: dict[str, tuple[str, ...]] = {
    "baby": ("mother_face", HAND, ENVIRONMENT, NOT_CODABLE),
    "mother": ("baby", ENVIRONMENT, NOT_CODABLE),
}
"""Labels per looker."""


@dataclass(frozen=True)
class VfoaConfig:
    """Thresholds of the rules.

    Attributes:
        angle_deg: Gaze (or head) direction within this angle of the camera counts as looking
            into the close camera.
        inout: Minimum Gaze-LLE in-frame probability for a peak to count.
        head_margin: Partner head box enlargement for the peak test (share of its size).
        hand_margin: Hand box enlargement for the peak test.
        closed: BlinkCNN closure probability of a closed eye (its fitted threshold).
        min_eye_span: Smallest eye span (corner to corner, pixels) whose closure is trusted;
            tiny eyes in the side views give unreliable crops.
        close_prior: Vote weight factor of the looker's close camera.
        move_px: Background shift against the nearest anchor frame (1920-px units) that marks a
            camera as moving: camcorders.
        move_px_close: The same for the phones (the person fills the view).
        move_window_s: Moving samples are widened by this much on both sides.
        min_head_px: Head width giving full reliability; smaller heads weigh less.
        min_partner_head: On a close phone the partner counts only if its head is at least this
            share of the owner's (frame value, else the clip median): a doll or a person in the
            background is smaller (the probe rule).
        down_extra_deg: On the mother phone the baby sits below the lens: the mother's gaze may
            point this much further down than ``angle_deg`` and still be on the baby.
        side_head_gate_deg: On other cameras a Gaze-LLE peak on the partner counts only if the
            looker's head (6DRepNet360, image-plane facing direction) is within this angle of
            the direction to the partner; skipped when the head faces the camera.
        smooth_s: Width of the centred majority filter over codable labels (seconds); single
            samples that flip around a threshold (the 20 deg angle, the head-box edge) are
            replaced by the surrounding majority. 0 switches it off.
    """

    angle_deg: float = 20.0
    inout: float = 0.5
    head_margin: float = 0.25
    hand_margin: float = 0.25
    closed: float = 0.53
    min_eye_span: float = 10.0
    close_prior: float = 2.0
    move_px: float = 12.0
    move_px_close: float = 30.0
    move_window_s: float = 1.0
    min_head_px: float = 80.0
    smooth_s: float = 1.5
    min_partner_head: float = 0.7
    down_extra_deg: float = 30.0
    side_head_gate_deg: float = 75.0


def _grow(box: np.ndarray, margin: float) -> np.ndarray:
    """Enlarge ``(n, 4)`` boxes about their centres."""
    w = (box[:, 2] - box[:, 0]) * margin / 2
    h = (box[:, 3] - box[:, 1]) * margin / 2
    return np.c_[box[:, 0] - w, box[:, 1] - h, box[:, 2] + w, box[:, 3] + h]


def _inside(x: np.ndarray, y: np.ndarray, box: np.ndarray) -> np.ndarray:
    """Whether points lie in ``(n, 4)`` boxes (False for NaN)."""
    with np.errstate(invalid="ignore"):
        return (x >= box[:, 0]) & (x <= box[:, 2]) & (y >= box[:, 1]) & (y <= box[:, 3])


def _boxes(values: pd.Series) -> np.ndarray:
    """Stacked ``(n, 4)`` boxes from a column of 4-lists (NaN rows for missing)."""
    out = np.full((len(values), 4), np.nan)
    for i, value in enumerate(values):
        if value is not None and len(value) == 4:
            out[i] = np.asarray(value, dtype=np.float64)
    return out


def _vectors(values: pd.Series, width: int) -> np.ndarray:
    out = np.full((len(values), width), np.nan)
    for i, value in enumerate(values):
        if value is not None and len(value) == width:
            out[i] = np.asarray(value, dtype=np.float64)
    return out


def gaze_vector(yaw_deg: np.ndarray, pitch_deg: np.ndarray) -> np.ndarray:
    """L2CS gaze angles as unit vectors in camera coordinates.

    z points forward from the camera; yaw = pitch = 0 looks straight back into the camera.
    """
    yaw, pitch = np.radians(yaw_deg), np.radians(pitch_deg)
    return np.c_[-np.cos(pitch) * np.sin(yaw), -np.sin(pitch), -np.cos(pitch) * np.cos(yaw)]


def angle_to_camera(
    direction: np.ndarray, centre_x: np.ndarray, centre_y: np.ndarray, width: float, height: float
) -> np.ndarray:
    """Angle (degrees) between a direction leaving the face and the line to the camera.

    The camera is a pinhole with focal length = image width (the phones' approximate field of
    view).

    Args:
        direction: ``(n, 3)`` unit vectors in camera coordinates.
        centre_x: Face centre x in pixels.
        centre_y: Face centre y in pixels.
        width: Image width.
        height: Image height.

    Returns:
        ``(n,)`` angles; NaN where inputs are missing.
    """
    ray = np.c_[
        (centre_x - width / 2) / width, (centre_y - height / 2) / width, np.ones_like(centre_x)
    ]
    to_camera = -ray / np.linalg.norm(ray, axis=1, keepdims=True)
    cosine = np.clip(np.einsum("ij,ij->i", direction, to_camera), -1.0, 1.0)
    return np.degrees(np.arccos(cosine))


def cone_angles(
    direction: np.ndarray, centre_x: np.ndarray, centre_y: np.ndarray, width: float, height: float
) -> tuple[np.ndarray, np.ndarray]:
    """Horizontal and vertical angle (degrees) of a direction relative to the line to the camera.

    Horizontal: signed angle in the x-z plane; vertical: elevation of the direction minus the
    elevation of the camera line (negative = below the camera). Camera coordinates: x right,
    y down, z forward from the camera; the pinhole has focal length = image width.
    """
    ray = np.c_[
        (centre_x - width / 2) / width, (centre_y - height / 2) / width, np.ones_like(centre_x)
    ]
    to_camera = -ray / np.linalg.norm(ray, axis=1, keepdims=True)

    def heading(v: np.ndarray) -> np.ndarray:
        return np.degrees(np.arctan2(v[:, 0], -v[:, 2]))

    def elevation(v: np.ndarray) -> np.ndarray:
        return np.degrees(np.arctan2(-v[:, 1], np.hypot(v[:, 0], v[:, 2])))

    horizontal = (heading(direction) - heading(to_camera) + 180.0) % 360.0 - 180.0
    return horizontal, elevation(direction) - elevation(to_camera)


def head_faces_partner(
    facing: np.ndarray, looker: np.ndarray, partner: np.ndarray, max_deg: float
) -> np.ndarray:
    """Whether the head's image-plane facing direction points towards the partner.

    Args:
        facing: ``(n, 3)`` facing directions in camera coordinates (NaN rows: no head pose).
        looker: ``(n, 2)`` looker head centres in pixels.
        partner: ``(n, 2)`` partner head centres in pixels.
        max_deg: Largest accepted angle between the two image-plane directions.

    Returns:
        True where the head faces the partner, or where it cannot be judged (no head pose, or
        the head faces the camera so its image-plane direction is too short to trust).
    """
    planar = facing[:, :2]
    length = np.linalg.norm(planar, axis=1)
    towards = partner - looker
    distance = np.linalg.norm(towards, axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        cosine = np.einsum("ij,ij->i", planar, towards) / (length * distance)
        judged = np.isfinite(cosine) & (length >= 0.5)
        return ~judged | (cosine >= np.cos(np.radians(max_deg)))


def moving_mask(
    corner: np.ndarray, times: np.ndarray, threshold: float, window_s: float
) -> np.ndarray:
    """Samples where the camera was moved or zoomed.

    ``corner`` is the largest image-corner displacement of the background against the nearest
    anchor frame (at most 2 s earlier). A sample above ``threshold`` is moving, and so is every
    sample within ``window_s`` of it (the anchor frames themselves always give 0).
    """
    with np.errstate(invalid="ignore"):
        base = np.nan_to_num(corner, nan=0.0) > threshold
    moving = base.copy()
    for t in times[base]:
        moving |= np.abs(times - t) <= window_s + 1e-9
    return moving


def camera_labels(
    table: pd.DataFrame, camera: str, looker: str, config: VfoaConfig
) -> pd.DataFrame:
    """Per-frame label, reason, reliability and angle of one looker on one camera.

    Args:
        table: Merged raw records of one clip (columns ``<step>.<key>``), one row per frame,
            with ``width``, ``height`` and ``moving`` columns.
        camera: Camera name.
        looker: ``mother`` or ``baby``.
        config: Thresholds.

    Returns:
        Columns ``label``, ``reason``, ``reliability``, ``angle``.
    """
    n = len(table)
    width = float(table["pose.width"].iloc[0]) if n else 1920.0
    height = float(table["pose.height"].iloc[0]) if n else 1080.0
    partner = PARTNER[looker]
    head = _boxes(table.get(f"pose.{looker}.head", pd.Series([None] * n)))
    face = _boxes(table.get(f"faces.{looker}.face", pd.Series([None] * n)))
    partner_head = _grow(
        _boxes(table.get(f"pose.{partner}.head", pd.Series([None] * n))), config.head_margin
    )
    hands = [
        _grow(
            _boxes(table.get(f"pose.{partner}.hand_{s}", pd.Series([None] * n))), config.hand_margin
        )
        for s in ("left", "right")
    ]
    peak_x = (
        table.get(f"gazelle.{looker}.peak_x", pd.Series(np.nan, index=table.index)).to_numpy(float)
        * width
    )
    peak_y = (
        table.get(f"gazelle.{looker}.peak_y", pd.Series(np.nan, index=table.index)).to_numpy(float)
        * height
    )
    inout = table.get(f"gazelle.{looker}.inout", pd.Series(np.nan, index=table.index)).to_numpy(
        float
    )
    in_frame = np.nan_to_num(inout, nan=0.0) >= config.inout
    on_partner = _inside(peak_x, peak_y, partner_head) & in_frame
    on_hand = (_inside(peak_x, peak_y, hands[0]) | _inside(peak_x, peak_y, hands[1])) & in_frame

    head_ok = np.isfinite(head).all(axis=1)
    face_ok = np.isfinite(face).all(axis=1)
    centre = np.where(face_ok[:, None], face, head)
    cx, cy = (centre[:, 0] + centre[:, 2]) / 2, (centre[:, 1] + centre[:, 3]) / 2
    eyes = gaze_vector(
        table.get(f"l2cs.{looker}.gaze_yaw", pd.Series(np.nan, index=table.index)).to_numpy(float),
        table.get(f"l2cs.{looker}.gaze_pitch", pd.Series(np.nan, index=table.index)).to_numpy(
            float
        ),
    )
    forward = _vectors(table.get(f"headpose360.{looker}.forward", pd.Series([None] * n)), 3)
    angle = angle_to_camera(eyes, cx, cy, width, height)
    head_angle = angle_to_camera(-forward, cx, cy, width, height)
    angle = np.where(np.isfinite(angle), angle, head_angle)
    direction = np.where(np.isfinite(eyes).all(axis=1)[:, None], eyes, -forward)
    horizontal, vertical = cone_angles(direction, cx, cy, width, height)

    closed = np.c_[
        table.get(f"blink.{looker}.closed_right", pd.Series(np.nan, index=table.index)).to_numpy(
            float
        ),
        table.get(f"blink.{looker}.closed_left", pd.Series(np.nan, index=table.index)).to_numpy(
            float
        ),
    ]
    span = table.get(f"blink.{looker}.eye_span", pd.Series(np.nan, index=table.index)).to_numpy(
        float
    )
    with np.errstate(invalid="ignore"):
        eyes_closed = np.all(closed > config.closed, axis=1) & (span >= config.min_eye_span)
    if looker == "mother":
        eyes_closed[:] = (
            False  # looking down at the baby lowers the lids: BlinkCNN reads it as closed
        )
    moving = table["moving"].to_numpy(bool)

    label = np.full(n, ENVIRONMENT, dtype=object)
    if camera == CLOSE_CAMERA[looker]:
        with np.errstate(invalid="ignore"):
            if looker == "mother":
                into_camera = (
                    (np.abs(horizontal) <= config.angle_deg)
                    & (vertical <= config.angle_deg)
                    & (vertical >= -(config.angle_deg + config.down_extra_deg))
                )
            else:
                into_camera = angle <= config.angle_deg
        label[into_camera | on_partner] = FACE_CLASS[looker]
        if looker == "baby":
            label[on_hand & ~into_camera] = HAND
    else:
        partner_centre = np.c_[
            (partner_head[:, 0] + partner_head[:, 2]) / 2,
            (partner_head[:, 1] + partner_head[:, 3]) / 2,
        ]
        gate = head_faces_partner(
            -forward, np.c_[cx, cy], partner_centre, config.side_head_gate_deg
        )
        label[on_partner & gate] = FACE_CLASS[looker]
    reason = np.full(n, "", dtype=object)
    for mask, why in (
        (moving, "camera_moving"),
        (eyes_closed, "eyes_closed"),
        (~head_ok, "no_head"),
    ):
        label[mask] = NOT_CODABLE
        reason[mask] = why

    size = np.where(head_ok, head[:, 2] - head[:, 0], 0.0)
    reliability = (
        head_ok.astype(float)
        * np.where(face_ok, 1.0, 0.5)
        * np.clip(size / config.min_head_px, 0.0, 1.0)
        * np.where(np.isfinite(inout), 0.5 + 0.5 * np.nan_to_num(inout), 0.5)
        * (config.close_prior if camera == CLOSE_CAMERA[looker] else 1.0)
    )
    reliability[label == NOT_CODABLE] = 0.0
    return pd.DataFrame(
        {"label": label, "reason": reason, "reliability": reliability, "angle": angle},
        index=table.index,
    )


def fuse(labels: dict[str, pd.Series], weights: dict[str, pd.Series], looker: str) -> pd.DataFrame:
    """Reliability-weighted vote over cameras, row by row (rows aligned on a common time grid).

    Args:
        labels: Camera mapped to its label series.
        weights: Camera mapped to its reliability series.
        looker: Looker role (the mother's hand is only accepted from the baby camera).

    Returns:
        Columns ``label``, ``agreement`` (winning weight share) and ``n_cameras`` (voters).
    """
    index = next(iter(labels.values())).index if labels else pd.RangeIndex(0)
    classes = [c for c in LABELS[looker] if c != NOT_CODABLE]
    score = pd.DataFrame(0.0, index=index, columns=classes)
    voters = pd.Series(0, index=index)
    for camera, label in labels.items():
        weight = weights[camera].fillna(0.0)
        valid = (label != NOT_CODABLE) & (weight > 0)
        if looker == "baby" and camera != CLOSE_CAMERA["baby"]:
            valid &= label != HAND
        voters += valid.astype(int)
        for name in classes:
            score[name] += np.where(valid & (label == name), weight, 0.0)
    total = score.sum(axis=1)
    winner = score.idxmax(axis=1).where(total > 0, NOT_CODABLE)
    agreement = (score.max(axis=1) / total).where(total > 0)
    return pd.DataFrame({"label": winner, "agreement": agreement, "n_cameras": voters})


def geodesic_speed(rotations: np.ndarray, times: np.ndarray) -> np.ndarray:
    """Head angular speed (deg/s) between consecutive samples, from rotation matrices.

    The geodesic angle between rotations does not depend on the camera's own orientation, so
    speeds from different cameras are comparable without calibration, and it has no Euler
    wrap-around.

    Args:
        rotations: ``(n, 9)`` row-major rotation matrices (NaN rows for missing).
        times: ``(n,)`` sample times in seconds.

    Returns:
        ``(n,)`` speeds; the first sample and samples after a gap are NaN.
    """
    speed = np.full(len(times), np.nan)
    r = rotations.reshape(-1, 3, 3)
    for i in range(1, len(times)):
        if not (np.isfinite(r[i]).all() and np.isfinite(r[i - 1]).all()):
            continue
        relative = r[i - 1].T @ r[i]
        cosine = np.clip((np.trace(relative) - 1) / 2, -1.0, 1.0)
        speed[i] = np.degrees(np.arccos(cosine)) / max(times[i] - times[i - 1], 1e-6)
    return speed


def smooth_labels(labels: np.ndarray, times: np.ndarray, window_s: float) -> np.ndarray:
    """Centred majority filter over the codable labels.

    Each codable sample takes the most frequent codable label within ``window_s`` around it
    (ties keep the sample's own label); not-codable samples stay not codable and do not vote.

    Args:
        labels: Labels, one per sample.
        times: Sample times in seconds, ascending.
        window_s: Filter width; 0 returns the labels unchanged.

    Returns:
        The smoothed labels.
    """
    out = np.asarray(labels, dtype=object).copy()
    if window_s <= 0:
        return out
    half = window_s / 2 + 1e-9
    codable = out != NOT_CODABLE
    for i in np.flatnonzero(codable):
        near = codable & (np.abs(times - times[i]) <= half)
        values, counts = np.unique(np.asarray(labels)[near].astype(str), return_counts=True)
        best = counts.max()
        winners = set(values[counts == best])
        if labels[i] not in winners:
            out[i] = sorted(winners)[0]
    return out


def drop_small_partner(table: pd.DataFrame, camera: str, ratio: float) -> pd.DataFrame:
    """Blank the partner on a close phone where its head is too small to be the real partner.

    The partner of the baby phone is the mother and vice versa. Where the partner's head size
    is below ``ratio`` x the owner's (the frame's, else the clip median), every partner column
    (``<step>.<partner>.*``) is set to missing, so the partner neither looks (not codable) nor
    is looked at.

    Args:
        table: Merged raw records of one clip.
        camera: Camera name; other cameras are returned unchanged.
        ratio: Minimum partner / owner head-size ratio.

    Returns:
        The table (a copy if anything changed).
    """
    if camera not in CLOSE_CAMERA.values() or f"pose.{camera}.head_size" not in table:
        return table
    partner = PARTNER[camera]
    owner_size = pd.to_numeric(table[f"pose.{camera}.head_size"], errors="coerce")
    owner_size = owner_size.where(owner_size > 0)
    owner_size = owner_size.fillna(owner_size.median())
    partner_size = pd.to_numeric(table.get(f"pose.{partner}.head_size", np.nan), errors="coerce")
    small = ~(partner_size >= ratio * owner_size)
    if not small.any():
        return table
    table = table.copy()
    for column in [c for c in table.columns if c.split(".")[1:2] == [partner]]:
        sample = table[column].dropna()
        is_list = len(sample) and isinstance(sample.iloc[0], (list, np.ndarray))
        if is_list:
            width = len(sample.iloc[0])
            table[column] = [
                [np.nan] * width if flag else value
                for flag, value in zip(small, table[column], strict=True)
            ]
        elif table[column].dtype == bool:
            table.loc[small, column] = False
        elif pd.api.types.is_numeric_dtype(table[column]):
            table.loc[small, column] = np.nan
        else:
            table[column] = table[column].astype(object)
            table.loc[small, column] = None
    return table
