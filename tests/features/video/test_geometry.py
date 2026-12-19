"""Tests of the per-frame pose geometry: roles, head / hand boxes, heatmap helpers."""

import unittest

import numpy as np

from stillface.features.video.geometry import (
    assign_roles,
    containment,
    expand,
    hand_box,
    head_box,
    head_size,
    iou,
    mass_in_box,
    match_box,
    pool_heatmap,
    same_person,
    square_crop,
    top_peaks,
)


def skeleton(
    cx: float, cy: float, face: float, score: float = 6.0, visible_face: bool = True
) -> tuple[np.ndarray, np.ndarray]:
    """133-point skeleton with a face of width ``face`` centred on (cx, cy) and shoulders below."""
    k = np.zeros((133, 2))
    s = np.full(133, 1.0)
    k[0] = [cx, cy]
    k[1], k[2] = [cx - face / 4, cy - face / 6], [cx + face / 4, cy - face / 6]
    k[3], k[4] = [cx - face / 2, cy], [cx + face / 2, cy]
    k[5], k[6] = [cx - face, cy + face * 1.5], [cx + face, cy + face * 1.5]
    k[7], k[8] = [cx - face * 1.2, cy + face * 3], [cx + face * 1.2, cy + face * 3]
    k[9], k[10] = [cx - face * 1.2, cy + face * 4.5], [cx + face * 1.2, cy + face * 4.5]
    k[11], k[12] = [cx - face * 0.8, cy + face * 5], [cx + face * 0.8, cy + face * 5]
    s[:13] = score
    if not visible_face:
        s[:5] = 0.5
    return k, s


def box_of(k: np.ndarray) -> list[float]:
    pts = k[:13]
    return [*pts.min(0).tolist(), *pts.max(0).tolist()]


class TestBoxes(unittest.TestCase):
    def test_iou_and_containment(self) -> None:
        self.assertAlmostEqual(iou([0, 0, 2, 2], [1, 1, 3, 3]), 1 / 7)
        self.assertEqual(iou([0, 0, 1, 1], [2, 2, 3, 3]), 0.0)
        self.assertEqual(containment([0, 0, 1, 1], [0, 0, 2, 2]), 1.0)
        self.assertEqual(containment([0, 0, 0, 0], [0, 0, 2, 2]), 0.0)

    def test_head_box_from_face_and_shoulder_fallback(self) -> None:
        k, s = skeleton(500, 300, 100)
        box = head_box(k, s)
        self.assertAlmostEqual((box[0] + box[2]) / 2, k[:5, 0].mean(), places=3)
        self.assertAlmostEqual(box[2] - box[0], head_size(k, s) * 1.6, places=3)
        k, s = skeleton(500, 300, 100, visible_face=False)
        back = head_box(k, s)
        self.assertLess((back[1] + back[3]) / 2, k[5, 1])
        s[5] = 0.0
        self.assertIsNone(head_box(k, s))

    def test_hand_box_needs_a_visible_wrist(self) -> None:
        k, s = skeleton(500, 300, 100)
        box = hand_box(k, s, 0)
        self.assertTrue(box[0] < k[9, 0] + 50 < box[2] + 100)
        s[9] = 0.0
        self.assertIsNone(hand_box(k, s, 0))

    def test_match_expand_and_crop(self) -> None:
        self.assertEqual(match_box([0, 0, 10, 10], [[50, 50, 60, 60], [1, 1, 10, 10]]), 1)
        self.assertIsNone(match_box([0, 0, 10, 10], [[50, 50, 60, 60]]))
        self.assertEqual(expand([10, 10, 20, 20], 2.0, 25, 25), [5.0, 5.0, 25, 25])
        image = np.arange(10 * 10 * 3, dtype=np.uint8).reshape(10, 10, 3)
        for box in ([2, 2, 5.5, 5.5], [-3, -3, 4, 4], [8.4, 8.4, 13, 13]):
            crop = square_crop(image, box, 1.3)
            self.assertEqual(crop.shape[0], crop.shape[1])


class TestRoles(unittest.TestCase):
    def test_close_camera_owner_and_partner(self) -> None:
        owner = skeleton(960, 500, 300)
        partner = skeleton(150, 600, 120)
        boxes = [box_of(partner[0]), box_of(owner[0])]
        roles = assign_roles(
            boxes, [partner[0], owner[0]], [partner[1], owner[1]], "baby", [], 1920, 1080
        )
        self.assertEqual(roles, {"baby": 1, "mother": 0})

    def test_side_camera_baby_from_the_baby_box_and_mother_largest(self) -> None:
        baby = skeleton(600, 600, 60)
        mother = skeleton(1300, 400, 120)
        boxes = [box_of(mother[0]), box_of(baby[0])]
        baby_boxes = [[*box_of(baby[0]), 0.8]]
        roles = assign_roles(
            boxes, [mother[0], baby[0]], [mother[1], baby[1]], "window", baby_boxes, 1920, 1080
        )
        self.assertEqual(roles, {"baby": 1, "mother": 0})

    def test_side_camera_ignores_whole_scene_baby_boxes_and_tiny_background_people(self) -> None:
        baby = skeleton(600, 600, 60)
        far = skeleton(1700, 200, 20)
        boxes = [box_of(far[0]), box_of(baby[0])]
        roles = assign_roles(
            boxes,
            [far[0], baby[0]],
            [far[1], baby[1]],
            "door",
            [[*box_of(baby[0]), 0.9]],
            1920,
            1080,
        )
        self.assertEqual(roles, {"baby": 1})
        roles = assign_roles(
            boxes,
            [far[0], baby[0]],
            [far[1], baby[1]],
            "door",
            [[0, 0, 1900, 1000, 0.9]],
            1920,
            1080,
        )
        self.assertNotIn("baby", roles)

    def test_no_candidate_or_weak_skeletons(self) -> None:
        weak = skeleton(600, 600, 60, score=0.1)
        self.assertEqual(
            assign_roles([box_of(weak[0])], [weak[0]], [weak[1]], "window", [], 1920, 1080), {}
        )

    def test_same_person(self) -> None:
        k, s = skeleton(500, 300, 100)
        self.assertTrue(same_person(k, s, k + 2, s))
        other = skeleton(1200, 300, 100)
        self.assertFalse(same_person(k, s, *other))


class TestHeatmaps(unittest.TestCase):
    def test_mass_in_box(self) -> None:
        heat = np.zeros((64, 64))
        heat[10, 20] = 1.0
        self.assertAlmostEqual(mass_in_box(heat, [600, 160, 640, 190], 1920, 1080), 1.0)
        self.assertEqual(mass_in_box(heat, [0, 0, 100, 100], 1920, 1080), 0.0)
        self.assertEqual(mass_in_box(heat, None, 1920, 1080), 0.0)
        self.assertEqual(mass_in_box(np.zeros((64, 64)), [0, 0, 1920, 1080], 1920, 1080), 0.0)

    def test_top_peaks_suppress_neighbours(self) -> None:
        heat = np.zeros((64, 64))
        heat[10, 10], heat[11, 11], heat[40, 50] = 1.0, 0.9, 0.5
        peaks = top_peaks(heat, k=3)
        self.assertAlmostEqual(peaks[2], 1.0)
        self.assertAlmostEqual(peaks[5], 0.5)
        self.assertTrue(np.isnan(peaks[8]))

    def test_pool_heatmap_shape_and_scale(self) -> None:
        heat = np.random.default_rng(0).random((64, 64))
        pooled = pool_heatmap(heat)
        self.assertEqual((pooled.shape, pooled.dtype, int(pooled.max())), ((32, 32), np.uint8, 255))
        self.assertEqual(int(pool_heatmap(np.zeros((64, 64))).max()), 0)


if __name__ == "__main__":
    unittest.main()
