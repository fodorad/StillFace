"""Model-free geometry on 2D pose: roles, head, hand and face boxes, heatmap masses.

Ported from the probe (Oct-Nov 2026), which found that heads are found reliably only through
whole-body pose: face detectors miss the reclined baby and profile or back-of-head views.
Every function works on one frame, so the extraction stays frame-invariant.

Keypoints follow COCO-WholeBody (RTMW, 133 points): 0 nose, 1-2 eyes, 3-4 ears, 5-6 shoulders,
7-8 elbows, 9-10 wrists, 91-111 left hand, 112-132 right hand. RTMW SimCC scores are not
probabilities: visible keypoints score about 3-8, and 3.0 rejects most off-image points.
"""

from collections.abc import Sequence

import numpy as np

Box = list[float]
"""``[x0, y0, x1, y1]`` in pixels."""

FACE: list[int] = [0, 1, 2, 3, 4]
"""Nose, eyes and ears."""

BODY: list[int] = list(range(13))
"""Head, arms and hips: the keypoints of the body score."""

VISIBLE: float = 3.0
"""RTMW score of a visible keypoint."""

HANDS: tuple[tuple[int, int, list[int]], ...] = (
    (9, 7, list(range(91, 112))),
    (10, 8, list(range(112, 133))),
)
"""(wrist, elbow, hand keypoints) of the left and right side."""

ROLES: tuple[str, str] = ("mother", "baby")
"""Roles in a frame."""

CLOSE_CAMERAS: tuple[str, str] = ("mother", "baby")
"""Phones filming one participant from close: the camera named after its owner."""


def iou(a: Sequence[float], b: Sequence[float]) -> float:
    """Intersection over union of two boxes."""
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    inter = w * h
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


def containment(inner: Sequence[float], outer: Sequence[float]) -> float:
    """Share of ``inner``'s area inside ``outer``."""
    w = min(inner[2], outer[2]) - max(inner[0], outer[0])
    h = min(inner[3], outer[3]) - max(inner[1], outer[1])
    area = (inner[2] - inner[0]) * (inner[3] - inner[1])
    return 0.0 if w <= 0 or h <= 0 or area <= 0 else w * h / area


def head_size(kpts: np.ndarray, scores: np.ndarray, thr: float = VISIBLE) -> float:
    """Largest distance between two visible face keypoints, in pixels (0 if fewer than two)."""
    pts = kpts[FACE][scores[FACE] > thr]
    if len(pts) < 2:
        return 0.0
    return float(np.max(np.linalg.norm(pts[:, None] - pts[None], axis=-1)))


def body_score(scores: np.ndarray) -> float:
    """Mean RTMW score of the body keypoints."""
    return float(np.mean(scores[BODY]))


def head_box(
    kpts: np.ndarray,
    scores: np.ndarray,
    thr: float = VISIBLE,
    scale: float = 1.6,
    min_px: float = 30.0,
) -> Box | None:
    """Square head box centred on the visible face keypoints, sized by the face extent.

    Falls back to the shoulders for the back of the head (a box above the shoulder midpoint).

    Returns:
        The box, or None if neither the face nor both shoulders are visible.
    """
    pts = kpts[FACE][scores[FACE] > thr]
    if len(pts) >= 2:
        size = max(head_size(kpts, scores, thr), min_px) * scale
        cx, cy = pts.mean(0)
    elif scores[5] > thr and scores[6] > thr:
        width = float(np.linalg.norm(kpts[5] - kpts[6]))
        cx, cy = (kpts[5] + kpts[6]) / 2 - np.array([0.0, 0.6 * width])
        size = 0.8 * width
    else:
        return None
    return [float(cx - size / 2), float(cy - size / 2), float(cx + size / 2), float(cy + size / 2)]


def hand_box(kpts: np.ndarray, scores: np.ndarray, side: int, thr: float = VISIBLE) -> Box | None:
    """Square box of one hand from its RTMW hand keypoints, or the forearm direction.

    Args:
        kpts: ``(133, 2)`` keypoints.
        scores: ``(133,)`` scores.
        side: 0 left, 1 right.
        thr: Visibility threshold.

    Returns:
        The box, or None if the wrist is not visible.
    """
    wrist, elbow, hand = HANDS[side]
    if scores[wrist] < thr:
        return None
    forearm = float(np.linalg.norm(kpts[wrist] - kpts[elbow])) if scores[elbow] >= 2.5 else None
    visible = scores[hand] >= thr
    if visible.sum() >= 3:
        pts = np.vstack([kpts[hand][visible], kpts[wrist][None]])
        centre = pts.mean(0)
        extent = float((pts.max(0) - pts.min(0)).max())
    else:
        centre = kpts[wrist] + (0.4 * (kpts[wrist] - kpts[elbow]) if forearm else 0.0)
        extent = 0.0
    size = max(1.3 * extent, 0.9 * forearm if forearm else 0.0, 48.0)
    size = min(size, 1.6 * forearm if forearm else 400.0)
    return [
        float(centre[0] - size / 2),
        float(centre[1] - size / 2),
        float(centre[0] + size / 2),
        float(centre[1] + size / 2),
    ]


def same_person(k1: np.ndarray, s1: np.ndarray, k2: np.ndarray, s2: np.ndarray) -> bool:
    """Two skeletons on one body: >= 4 shared visible body joints closer than half a face span."""
    ok = (s1[:13] >= VISIBLE) & (s2[:13] >= VISIBLE)
    if ok.sum() < 4:
        return False
    face = np.vstack([k1[:5][s1[:5] >= VISIBLE], k2[:5][s2[:5] >= VISIBLE]])
    span = max(float(np.ptp(face, 0).max()) if len(face) >= 2 else 0.0, 40.0)
    return float(np.median(np.linalg.norm(k1[:13][ok] - k2[:13][ok], axis=1))) < 0.5 * span


def assign_roles(
    boxes: Sequence[Box],
    kpts: Sequence[np.ndarray],
    scores: Sequence[np.ndarray],
    camera: str,
    baby_boxes: Sequence[Sequence[float]],
    width: float,
    height: float,
    min_body: float = 0.35,
) -> dict[str, int]:
    """Pick one skeleton per role in one frame.

    Close cameras: the owner is the skeleton with the most visible, most central and largest
    face; the partner is the strongest other skeleton (by body score x box area) that is not
    the same body. Side cameras: the baby is the skeleton best matching a Grounding DINO
    "a baby." box (boxes over 20 % of the image are the mother or the whole scene and are
    ignored); the mother is the strongest other adult-size skeleton (dropped if her head is
    smaller than 0.6x the baby's: a background person).

    Args:
        boxes: Candidate person boxes.
        kpts: ``(133, 2)`` keypoints of each candidate.
        scores: ``(133,)`` scores of each candidate.
        camera: Camera name (``window_1`` / ``window_2`` count as side cameras).
        baby_boxes: ``[x0, y0, x1, y1, score]`` "a baby." detections.
        width: Image width.
        height: Image height.
        min_body: Minimum body score (mean RTMW score of the body keypoints) of a candidate.

    Returns:
        Role mapped to the candidate index.
    """
    good = [i for i in range(len(boxes)) if body_score(scores[i]) > min_body]
    if not good:
        return {}
    if camera in CLOSE_CAMERAS:

        def ownership(i: int) -> float:
            face = scores[i][FACE]
            pts = kpts[i][FACE][face > 0.5]
            if len(pts) < 2:
                return -1.0
            cx, cy = pts.mean(0)
            centrality = max(0.0, 1 - 2 * float(np.hypot(cx / width - 0.5, cy / height - 0.5)))
            return float(face.mean()) * centrality * (head_size(kpts[i], scores[i], 0.3) + 1)

        owner = max(good, key=ownership)
        if ownership(owner) <= 0:
            return {}
        out = {camera: owner}
        partner = "mother" if camera == "baby" else "baby"
        others = [
            i
            for i in good
            if i != owner
            and iou(boxes[i], boxes[owner]) < 0.5
            and not same_person(kpts[i], scores[i], kpts[owner], scores[owner])
        ]
        if others:
            out[partner] = max(others, key=lambda i: body_score(scores[i]) * _area(boxes[i]))
        return out
    small = [b for b in baby_boxes if _area(b) <= 0.2 * width * height]

    def babyness(i: int) -> float:
        return max((iou(boxes[i], b[:4]) * b[4] for b in small), default=0.0)

    out: dict[str, int] = {}
    baby = max(good, key=babyness)
    if babyness(baby) > 0.15:
        out["baby"] = baby
    rest = [
        i
        for i in good
        if i != out.get("baby") and ("baby" not in out or iou(boxes[i], boxes[out["baby"]]) < 0.5)
    ]
    if rest:
        mother = max(rest, key=lambda i: head_size(kpts[i], scores[i], 0.3) * body_score(scores[i]))
        if "baby" in out:
            baby_head = head_size(kpts[out["baby"]], scores[out["baby"]], 0.3)
            if head_size(kpts[mother], scores[mother], 0.3) < 0.6 * baby_head:
                return out
            if same_person(kpts[mother], scores[mother], kpts[out["baby"]], scores[out["baby"]]):
                return {"mother": mother}
        out["mother"] = mother
    return out


def _area(box: Sequence[float]) -> float:
    return max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])


def match_box(
    target: Sequence[float], candidates: Sequence[Sequence[float]], min_iou: float = 0.3
) -> int | None:
    """Index of the candidate overlapping ``target`` most (at least ``min_iou``), else None."""
    best, best_iou = None, min_iou
    for i, box in enumerate(candidates):
        value = iou(target, box)
        if value >= best_iou:
            best, best_iou = i, value
    return best


def expand(box: Sequence[float], factor: float, width: float, height: float) -> Box:
    """Scale a box about its centre and clip it to the image."""
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    w, h = (box[2] - box[0]) * factor / 2, (box[3] - box[1]) * factor / 2
    return [max(cx - w, 0.0), max(cy - h, 0.0), min(cx + w, width), min(cy + h, height)]


def square_crop(image: np.ndarray, box: Sequence[float], scale: float = 1.0) -> np.ndarray:
    """Square crop around a box (zero-padded where it leaves the image)."""
    height, width = image.shape[:2]
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    half = max(box[2] - box[0], box[3] - box[1]) * scale / 2
    side = max(int(round(2 * half)), 1)
    x0, y0 = int(round(cx - half)), int(round(cy - half))
    x1, y1 = x0 + side, y0 + side
    out = np.zeros((side, side, 3), image.dtype)
    sx0, sy0, sx1, sy1 = max(x0, 0), max(y0, 0), min(x1, width), min(y1, height)
    if sx1 > sx0 and sy1 > sy0:
        out[sy0 - y0 : sy0 - y0 + (sy1 - sy0), sx0 - x0 : sx0 - x0 + (sx1 - sx0)] = image[
            sy0:sy1, sx0:sx1
        ]
    return out


def mass_in_box(
    heatmap: np.ndarray, box: Sequence[float] | None, width: float, height: float
) -> float:
    """Share of a gaze heatmap's mass inside a pixel box (0 for no box or an empty map)."""
    if box is None:
        return 0.0
    rows, cols = heatmap.shape
    x0, x1 = (np.clip([box[0] / width * cols, box[2] / width * cols], 0, cols)).astype(float)
    y0, y1 = (np.clip([box[1] / height * rows, box[3] / height * rows], 0, rows)).astype(float)
    total = float(heatmap.sum())
    if total <= 0 or x1 <= x0 or y1 <= y0:
        return 0.0
    cover_x = np.clip(np.minimum(np.arange(cols) + 1, x1) - np.maximum(np.arange(cols), x0), 0, 1)
    cover_y = np.clip(np.minimum(np.arange(rows) + 1, y1) - np.maximum(np.arange(rows), y0), 0, 1)
    return float((heatmap * cover_y[:, None] * cover_x[None, :]).sum() / total)


def top_peaks(heatmap: np.ndarray, k: int = 3, suppress: int = 4) -> list[float]:
    """The ``k`` highest local peaks of a heatmap.

    Each peak suppresses a ``suppress``-cell neighbourhood. Returns ``[x, y, value] * k`` with
    normalized x and y, padded with NaN.
    """
    work = heatmap.astype(np.float64).copy()
    rows, cols = work.shape
    out: list[float] = []
    for _ in range(k):
        if not np.isfinite(work).any() or np.nanmax(work) <= 0:
            out += [float("nan")] * 3
            continue
        r, c = np.unravel_index(int(np.nanargmax(work)), work.shape)
        out += [(c + 0.5) / cols, (r + 0.5) / rows, float(heatmap[r, c])]
        work[
            max(r - suppress, 0) : r + suppress + 1, max(c - suppress, 0) : c + suppress + 1
        ] = -np.inf
    return out


def pool_heatmap(heatmap: np.ndarray, factor: int = 2) -> np.ndarray:
    """Average-pool a heatmap and quantize it to uint8 (0-255 = 0-max of the map)."""
    rows, cols = heatmap.shape
    pooled = (
        heatmap[: rows - rows % factor, : cols - cols % factor]
        .reshape(rows // factor, factor, cols // factor, factor)
        .mean((1, 3))
    )
    top = float(pooled.max())
    if top <= 0:
        return np.zeros(pooled.shape, np.uint8)
    return np.round(pooled / top * 255).astype(np.uint8)
