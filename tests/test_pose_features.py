"""Unit tests for pose feature extraction, standing filter, yaw, and custom config matching."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from typing import List, Tuple

from app.core.config_manager import load_profile, recompute_category_centroid, save_profile
from app.core.models import (
    ArmPoseType,
    Keypoint,
    PoseCategoryConfig,
    PoseConfigProfile,
    PoseDetection,
    SampleEntry,
)
from app.core.pose_classifier import classify_by_config, classify_yaw_orientation
from app.core.pose_features import detect_arm_pose, evaluate_standing, extract_pose_metrics


def _make_pose(
    pts: dict[int, Tuple[float, float, float]],
    w: int = 1000,
    h: int = 1400,
    bbox: Tuple[float, float, float, float] = (300, 120, 700, 1320),
) -> PoseDetection:
    kps: List[Keypoint] = [Keypoint(0.0, 0.0, 0.0) for _ in range(17)]
    for idx, (x, y, c) in pts.items():
        kps[idx] = Keypoint(x=x, y=y, confidence=c)
    return PoseDetection(
        keypoints=kps,
        bbox=bbox,
        confidence=0.95,
        image_width=w,
        image_height=h,
        backend_name="unit_test",
    )


def _standing_front_pose(nose_shift_x: float = 0.0, shoulder_scale: float = 1.0) -> PoseDetection:
    cx = 500.0
    sh_half = 85.0 * shoulder_scale
    pts = {
        0: (cx + nose_shift_x, 220.0, 0.98),       # nose
        1: (cx + nose_shift_x + 18, 200.0, 0.95),  # left_eye
        2: (cx + nose_shift_x - 18, 200.0, 0.95),  # right_eye
        3: (cx + 42 * shoulder_scale, 210.0, 0.90),# left_ear
        4: (cx - 42 * shoulder_scale, 210.0, 0.90),# right_ear
        5: (cx + sh_half, 340.0, 0.98),            # left_shoulder
        6: (cx - sh_half, 340.0, 0.98),            # right_shoulder
        7: (cx + sh_half + 25, 510.0, 0.92),       # left_elbow
        8: (cx - sh_half - 25, 510.0, 0.92),       # right_elbow
        9: (cx + sh_half + 30, 670.0, 0.90),       # left_wrist
        10: (cx - sh_half - 30, 670.0, 0.90),      # right_wrist
        11: (cx + 55, 680.0, 0.98),                # left_hip
        12: (cx - 55, 680.0, 0.98),                # right_hip
        13: (cx + 55, 980.0, 0.97),                # left_knee
        14: (cx - 55, 980.0, 0.97),                # right_knee
        15: (cx + 55, 1280.0, 0.96),               # left_ankle
        16: (cx - 55, 1280.0, 0.96),               # right_ankle
    }
    return _make_pose(pts)


class TestPoseFeaturesAndClassifier(unittest.TestCase):
    def test_standing_front_pose_accepted(self) -> None:
        det = _standing_front_pose()
        res = evaluate_standing(det)
        self.assertTrue(res.is_standing, msg=res.reason)
        self.assertIsNotNone(res.left_knee_angle_deg)
        self.assertGreater(res.left_knee_angle_deg or 0.0, 170.0)

        metrics = extract_pose_metrics(det)
        cls = classify_yaw_orientation(metrics.yaw_score, yaw_threshold=0.18)
        self.assertEqual(cls.category, "center")

    def test_yaw_left_and_right_classification(self) -> None:
        # Turning toward left side of image
        left_det = _standing_front_pose(nose_shift_x=-48.0, shoulder_scale=0.6)
        # Simulate right ear occluded when turning left (only image-right ear visible behind nose)
        left_det.keypoints[4] = Keypoint(0.0, 0.0, 0.0)
        left_det.keypoints[3] = Keypoint(520.0, 210.0, 0.9)
        left_metrics = extract_pose_metrics(left_det)
        self.assertLess(left_metrics.yaw_score, -0.18)
        self.assertEqual(classify_yaw_orientation(left_metrics.yaw_score, 0.18).category, "pose_trai")

        # Turning toward right side of image
        right_det = _standing_front_pose(nose_shift_x=48.0, shoulder_scale=0.6)
        right_det.keypoints[3] = Keypoint(0.0, 0.0, 0.0)
        right_det.keypoints[4] = Keypoint(480.0, 210.0, 0.9)
        right_metrics = extract_pose_metrics(right_det)
        self.assertGreater(right_metrics.yaw_score, 0.18)
        self.assertEqual(classify_yaw_orientation(right_metrics.yaw_score, 0.18).category, "pose_phai")

        # Inverted convention check
        self.assertEqual(
            classify_yaw_orientation(left_metrics.yaw_score, 0.18, invert_left_right=True).category,
            "pose_phai",
        )

    def test_sitting_pose_rejected(self) -> None:
        # Thighs horizontal (hip y=680, knee y=700, ankle y=1020 -> knee ~90 deg)
        pts = {
            0: (500, 220, 0.98),
            5: (580, 340, 0.98),
            6: (420, 340, 0.98),
            11: (550, 680, 0.98),
            12: (450, 680, 0.98),
            13: (760, 710, 0.96),
            14: (660, 710, 0.96),
            15: (760, 1050, 0.95),
            16: (660, 1050, 0.95),
        }
        res = evaluate_standing(_make_pose(pts))
        self.assertFalse(res.is_standing)

    def test_lying_pose_rejected(self) -> None:
        # Horizontal body across X axis
        pts = {
            0: (150, 700, 0.95),
            5: (280, 660, 0.95),
            6: (280, 740, 0.95),
            11: (600, 670, 0.95),
            12: (600, 730, 0.95),
            13: (880, 675, 0.95),
            14: (880, 725, 0.95),
            15: (1120, 680, 0.95),
            16: (1120, 720, 0.95),
        }
        res = evaluate_standing(_make_pose(pts, w=1400, h=1000))
        self.assertFalse(res.is_standing)

    def test_closeup_face_rejected(self) -> None:
        # Only face & shoulders visible
        pts = {
            0: (500, 350, 0.99),
            1: (540, 300, 0.99),
            2: (460, 300, 0.99),
            5: (720, 780, 0.95),
            6: (280, 780, 0.95),
        }
        res = evaluate_standing(_make_pose(pts, w=1000, h=1000))
        self.assertFalse(res.is_standing)

    def test_custom_config_save_load_and_match(self) -> None:
        front_m = extract_pose_metrics(_standing_front_pose(0.0))
        left_det = _standing_front_pose(nose_shift_x=-45.0, shoulder_scale=0.65)
        left_det.keypoints[4] = Keypoint(0.0, 0.0, 0.0)
        left_m = extract_pose_metrics(left_det)

        cat_center = PoseCategoryConfig(
            name="dung_chinh_dien",
            samples=[
                SampleEntry(
                    image_path="sample_center.jpg",
                    feature_vector=front_m.feature_vector,
                    yaw_score=front_m.yaw_score,
                    keypoints_normalized=front_m.keypoints_normalized,
                )
            ],
        )
        cat_left = PoseCategoryConfig(
            name="dung_quay_trai",
            samples=[
                SampleEntry(
                    image_path="sample_left.jpg",
                    feature_vector=left_m.feature_vector,
                    yaw_score=left_m.yaw_score,
                    keypoints_normalized=left_m.keypoints_normalized,
                )
            ],
        )
        recompute_category_centroid(cat_center)
        recompute_category_centroid(cat_left)

        profile = PoseConfigProfile(
            profile_name="TestProfile",
            match_threshold=0.70,
            categories=[cat_center, cat_left],
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            cfg_path = Path(tmpdir) / "test_pose.json"
            save_profile(profile, cfg_path)
            loaded = load_profile(cfg_path)

        self.assertEqual(len(loaded.categories), 2)
        # Query with slightly shifted front pose -> should match 'dung_chinh_dien'
        query_front = extract_pose_metrics(_standing_front_pose(nose_shift_x=4.0))
        res_front = classify_by_config(query_front, loaded)
        self.assertEqual(res_front.category, "dung_chinh_dien")

        # Query with left pose -> should match 'dung_quay_trai'
        query_left_det = _standing_front_pose(nose_shift_x=-42.0, shoulder_scale=0.68)
        query_left_det.keypoints[4] = Keypoint(0.0, 0.0, 0.0)
        query_left = extract_pose_metrics(query_left_det)
        res_left = classify_by_config(query_left, loaded)
        self.assertEqual(res_left.category, "dung_quay_trai")

    def test_angled_body_with_front_head_not_center(self) -> None:
        # Torso turned sideways (narrow shoulders + 3D z tilt) while head looks straight at camera
        det = _standing_front_pose(nose_shift_x=0.0, shoulder_scale=0.52)
        det.keypoints[5] = Keypoint(det.keypoints[5].x, det.keypoints[5].y, 0.98, z=-0.18)
        det.keypoints[6] = Keypoint(det.keypoints[6].x, det.keypoints[6].y, 0.98, z=0.18)
        metrics = extract_pose_metrics(det)
        cls = classify_yaw_orientation(
            metrics.yaw_score,
            yaw_threshold=0.18,
            body_yaw_score=metrics.body_yaw_score,
            shoulder_width_ratio=metrics.shoulder_width_ratio,
            min_center_shoulder_ratio=0.54,
        )
        self.assertNotEqual(cls.category, "center")
        self.assertEqual(cls.category, "pose_trai")

    def test_arm_pose_crossed_arms_and_half_body_standing(self) -> None:
        # Half-body portrait with crossed arms (matching HAN.DVAN.png proportions)
        pts = {
            0: (500.0, 260.0, 0.99),   # nose
            1: (525.0, 240.0, 0.99),   # left_eye
            2: (475.0, 240.0, 0.99),   # right_eye
            5: (615.0, 410.0, 0.99),   # left_shoulder
            6: (385.0, 410.0, 0.99),   # right_shoulder
            7: (625.0, 620.0, 0.98),   # left_elbow
            8: (375.0, 610.0, 0.98),   # right_elbow
            9: (440.0, 600.0, 0.97),   # left_wrist (crossed toward right elbow)
            10: (510.0, 595.0, 0.95),  # right_wrist (crossed toward left elbow)
            11: (565.0, 750.0, 0.93),  # left_hip
            12: (435.0, 750.0, 0.93),  # right_hip
        }
        det = _make_pose(pts, w=1000, h=760, bbox=(320, 120, 680, 760))
        arm = detect_arm_pose(det)
        self.assertEqual(arm.arm_pose, ArmPoseType.CROSSED_ARMS.value)
        self.assertTrue(arm.wrists_crossed)

        # Rejected in strict full-body mode, accepted in half-body mode
        self.assertFalse(evaluate_standing(det, allow_half_body=False).is_standing)
        self.assertTrue(evaluate_standing(det, allow_half_body=True).is_standing)


if __name__ == "__main__":
    unittest.main()
