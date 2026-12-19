"""Tests of the per-camera VFOA rules, fusion, camera-move mask and head speed."""

import unittest

import numpy as np
import pandas as pd

from stillface.features.video.vfoa import (
    VfoaConfig,
    angle_to_camera,
    camera_labels,
    cone_angles,
    drop_small_partner,
    fuse,
    gaze_vector,
    geodesic_speed,
    head_faces_partner,
    moving_mask,
    smooth_labels,
)

NAN = float("nan")
W, H = 1920, 1080


def frame(**overrides: object) -> dict[str, object]:
    """One merged raw row: baby looking somewhere on a 1920x1080 frame, mother visible."""
    row: dict[str, object] = {
        "pose.width": W,
        "pose.height": H,
        "pose.baby.head": [900, 500, 1000, 600],
        "pose.mother.head": [300, 200, 420, 320],
        "pose.mother.hand_left": [600, 700, 680, 780],
        "pose.mother.hand_right": [NAN] * 4,
        "pose.baby.hand_left": [NAN] * 4,
        "pose.baby.hand_right": [NAN] * 4,
        "faces.baby.face": [910, 510, 990, 590],
        "faces.mother.face": [NAN] * 4,
        "gazelle.baby.peak_x": 0.95,
        "gazelle.baby.peak_y": 0.05,
        "gazelle.baby.inout": 0.9,
        "l2cs.baby.gaze_yaw": 60.0,
        "l2cs.baby.gaze_pitch": 0.0,
        "headpose360.baby.forward": [NAN] * 3,
        "blink.baby.closed_right": 0.1,
        "blink.baby.closed_left": 0.1,
        "blink.baby.eye_span": 20.0,
        "moving": False,
    }
    row.update(overrides)
    return row


def labels(
    rows: list[dict[str, object]], camera: str = "baby", looker: str = "baby"
) -> pd.DataFrame:
    return camera_labels(pd.DataFrame(rows), camera, looker, VfoaConfig())


class TestRules(unittest.TestCase):
    def test_close_camera_partner_face_from_the_eyes_into_the_camera(self) -> None:
        out = labels([frame(**{"l2cs.baby.gaze_yaw": 0.0, "l2cs.baby.gaze_pitch": 0.0})])
        self.assertEqual(out["label"].iloc[0], "mother_face")
        self.assertLess(out["angle"].iloc[0], 20)

    def test_close_camera_hand_and_environment(self) -> None:
        hand = frame(**{"gazelle.baby.peak_x": 640 / W, "gazelle.baby.peak_y": 740 / H})
        out = labels([hand, frame()])
        self.assertEqual(list(out["label"]), ["mother_hand", "environment"])

    def test_side_camera_uses_the_peak_on_the_partner_head_only(self) -> None:
        on_head = frame(
            **{
                "gazelle.baby.peak_x": 360 / W,
                "gazelle.baby.peak_y": 260 / H,
                "l2cs.baby.gaze_yaw": 0.0,
            }
        )
        out_of_frame = frame(
            **{
                "gazelle.baby.peak_x": 360 / W,
                "gazelle.baby.peak_y": 260 / H,
                "gazelle.baby.inout": 0.1,
            }
        )
        hand = frame(**{"gazelle.baby.peak_x": 640 / W, "gazelle.baby.peak_y": 740 / H})
        into_camera = frame(**{"l2cs.baby.gaze_yaw": 0.0})
        out = labels([on_head, out_of_frame, hand, into_camera], camera="window")
        self.assertEqual(
            list(out["label"]), ["mother_face", "environment", "environment", "environment"]
        )

    def test_not_codable_reasons(self) -> None:
        rows = [
            frame(moving=True),
            frame(**{"blink.baby.closed_right": 0.9, "blink.baby.closed_left": 0.8}),
            frame(
                **{
                    "blink.baby.closed_right": 0.9,
                    "blink.baby.closed_left": 0.8,
                    "blink.baby.eye_span": 4.0,
                }
            ),
            frame(**{"pose.baby.head": [NAN] * 4}),
        ]
        out = labels(rows)
        self.assertEqual(list(out["reason"]), ["camera_moving", "eyes_closed", "", "no_head"])
        self.assertEqual(list(out["reliability"] == 0), [True, True, False, True])

    def test_close_camera_prior_and_missing_face_lower_reliability(self) -> None:
        close = labels([frame()])["reliability"].iloc[0]
        side = labels([frame()], camera="window")["reliability"].iloc[0]
        no_face = labels([frame(**{"faces.baby.face": [NAN] * 4})], camera="window")[
            "reliability"
        ].iloc[0]
        self.assertAlmostEqual(close, 2 * side)
        self.assertAlmostEqual(no_face, side / 2)

    def test_head_direction_is_the_fallback_without_eyes(self) -> None:
        towards = frame(
            **{
                "l2cs.baby.gaze_yaw": NAN,
                "l2cs.baby.gaze_pitch": NAN,
                "headpose360.baby.forward": [0.0, 0.0, 1.0],
            }
        )
        self.assertEqual(labels([towards])["label"].iloc[0], "mother_face")


class TestNewRules(unittest.TestCase):
    def mother_row(self, pitch: float, **extra: object) -> dict[str, object]:
        row = {
            "pose.width": W,
            "pose.height": H,
            "pose.mother.head": [910, 490, 1010, 590],
            "pose.baby.head": [NAN] * 4,
            "faces.mother.face": [920, 500, 1000, 580],
            "l2cs.mother.gaze_yaw": 0.0,
            "l2cs.mother.gaze_pitch": pitch,
            "blink.mother.closed_right": 0.95,
            "blink.mother.closed_left": 0.95,
            "blink.mother.eye_span": 30.0,
            "moving": False,
        }
        row.update(extra)
        return row

    def test_mother_phone_accepts_gaze_below_the_lens_and_ignores_lowered_lids(self) -> None:
        rows = [self.mother_row(-40.0), self.mother_row(-60.0), self.mother_row(30.0)]
        out = camera_labels(pd.DataFrame(rows), "mother", "mother", VfoaConfig())
        self.assertEqual(list(out["label"]), ["baby", "environment", "environment"])
        self.assertEqual(set(out["reason"]), {""})

    def test_side_camera_peak_needs_the_head_to_face_the_partner(self) -> None:
        on_head = {"gazelle.baby.peak_x": 360 / W, "gazelle.baby.peak_y": 260 / H}
        # forward points out of the back of the head: facing = -forward; the mother is to the left
        away = frame(**on_head, **{"headpose360.baby.forward": [-1.0, 0.0, 0.0]})
        towards = frame(**on_head, **{"headpose360.baby.forward": [1.0, 0.3, 0.0]})
        out = labels([away, towards], camera="window")
        self.assertEqual(list(out["label"]), ["environment", "mother_face"])

    def test_cone_angles_and_head_gate_helpers(self) -> None:
        down = gaze_vector(np.array([0.0]), np.array([-30.0]))
        horizontal, vertical = cone_angles(down, np.array([W / 2]), np.array([H / 2]), W, H)
        self.assertAlmostEqual(horizontal[0], 0.0, places=6)
        self.assertAlmostEqual(vertical[0], -30.0, places=6)
        facing = np.array([[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [NAN, NAN, NAN]])
        looker = np.zeros((4, 2))
        partner = np.tile([100.0, 0.0], (4, 1))
        self.assertEqual(
            head_faces_partner(facing, looker, partner, 75.0).tolist(), [True, False, True, True]
        )


class TestGeometry(unittest.TestCase):
    def test_gaze_vector_and_angle(self) -> None:
        ahead = gaze_vector(np.array([0.0]), np.array([0.0]))
        np.testing.assert_allclose(ahead, [[0, 0, -1]], atol=1e-12)
        self.assertAlmostEqual(
            angle_to_camera(ahead, np.array([W / 2]), np.array([H / 2]), W, H)[0], 0.0
        )
        side = gaze_vector(np.array([30.0]), np.array([0.0]))
        self.assertAlmostEqual(
            angle_to_camera(side, np.array([W / 2]), np.array([H / 2]), W, H)[0], 30.0, places=5
        )

    def test_moving_mask_marks_a_jump_and_ignores_a_steady_offset(self) -> None:
        times = np.arange(10) * 0.5
        corner = np.array([1, 1, 1, 40, 0, 2, 1, 1, 0, 1], float)
        moving = moving_mask(corner, times, 12.0, 1.0)
        self.assertEqual(
            moving.tolist(), [False, True, True, True, True, True, False, False, False, False]
        )
        self.assertFalse(moving_mask(np.full(5, np.nan), times[:5], 12.0, 1.0).any())

    def test_geodesic_speed(self) -> None:
        def rot_z(deg: float) -> np.ndarray:
            a = np.radians(deg)
            return np.array(
                [[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]]
            ).reshape(-1)

        rotations = np.stack([rot_z(0), rot_z(10), np.full(9, np.nan), rot_z(30)])
        speed = geodesic_speed(rotations, np.array([0.0, 0.5, 1.0, 1.5]))
        self.assertTrue(np.isnan(speed[0]) and np.isnan(speed[2]) and np.isnan(speed[3]))
        self.assertAlmostEqual(speed[1], 20.0)


class TestPartnerSize(unittest.TestCase):
    def test_small_partner_on_a_close_phone_is_blanked(self) -> None:
        table = pd.DataFrame(
            {
                "pose.baby.head_size": [100.0, 100.0, np.nan],
                "pose.mother.head_size": [40.0, 90.0, 40.0],
                "pose.mother.head": [[1, 2, 3, 4]] * 3,
                "gazelle.mother.inout": [0.9, 0.9, 0.9],
                "pose.mother.found": [True, True, True],
                "pose.mother.note": ["a", "b", "c"],
            }
        )
        out = drop_small_partner(table, "baby", 0.7)
        self.assertTrue(np.isnan(out["pose.mother.head"].iloc[0]).all())
        self.assertEqual(out["pose.mother.head"].iloc[1], [1, 2, 3, 4])
        self.assertTrue(np.isnan(out["gazelle.mother.inout"].iloc[2]))
        self.assertEqual(list(out["pose.mother.found"]), [False, True, False])
        self.assertIsNone(out["pose.mother.note"].iloc[0])
        self.assertIs(drop_small_partner(table, "window", 0.7), table)
        big = table.assign(**{"pose.mother.head_size": [90.0, 90.0, 90.0]})
        self.assertIs(drop_small_partner(big, "baby", 0.7), big)


class TestSmoothing(unittest.TestCase):
    def test_majority_filter_removes_single_flips_and_keeps_not_codable(self) -> None:
        labels = np.array(["e", "e", "f", "e", "e", "not_codable", "f", "f", "f"], dtype=object)
        times = np.arange(9) * 0.5
        out = smooth_labels(labels, times, 1.5)
        self.assertEqual(list(out), ["e", "e", "e", "e", "e", "not_codable", "f", "f", "f"])
        self.assertEqual(list(smooth_labels(labels, times, 0.0)), list(labels))


class TestFusion(unittest.TestCase):
    def test_weighted_vote_agreement_and_hand_only_from_the_baby_camera(self) -> None:
        index = pd.RangeIndex(3)
        labels = {
            "baby": pd.Series(["mother_face", "mother_hand", "not_codable"], index=index),
            "window": pd.Series(["environment", "environment", "mother_hand"], index=index),
            "door": pd.Series(["environment", "environment", "not_codable"], index=index),
        }
        weights = {
            "baby": pd.Series([2.0, 2.0, 0.0], index=index),
            "window": pd.Series([0.5, 1.0, 1.0], index=index),
            "door": pd.Series([0.5, 0.5, 0.0], index=index),
        }
        out = fuse(labels, weights, "baby")
        self.assertEqual(list(out["label"]), ["mother_face", "mother_hand", "not_codable"])
        self.assertAlmostEqual(out["agreement"].iloc[0], 2 / 3)
        self.assertEqual(list(out["n_cameras"]), [3, 3, 0])


if __name__ == "__main__":
    unittest.main()
