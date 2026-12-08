"""Pose orientation & custom config template classification."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np

from app.core.models import (
    ArmPoseType,
    PoseCategoryConfig,
    PoseConfigProfile,
    PoseMetrics,
)


@dataclass
class ClassificationResult:
    """Output label, match confidence, and matched category config."""
    category: Optional[str]
    confidence: float
    reason: str = ""
    matched_category_config: Optional[PoseCategoryConfig] = None


def classify_yaw_orientation(
    yaw_score: float,
    yaw_threshold: float = 0.18,
    invert_left_right: bool = False,
    body_yaw_score: Optional[float] = None,
    shoulder_width_ratio: Optional[float] = None,
    min_center_shoulder_ratio: float = 0.54,
) -> ClassificationResult:
    """Classify pose into 'pose_trai', 'center', or 'pose_phai' checking head + body turn."""
    thr = max(0.02, float(yaw_threshold))
    eff_yaw = float(yaw_score)
    if body_yaw_score is not None and abs(body_yaw_score) > abs(eff_yaw):
        eff_yaw = 0.35 * eff_yaw + 0.65 * float(body_yaw_score)

    body_angled = (
        shoulder_width_ratio is not None
        and shoulder_width_ratio < float(min_center_shoulder_ratio)
    )

    if eff_yaw < -thr:
        label = "pose_phai" if invert_left_right else "pose_trai"
        conf = min(1.0, abs(eff_yaw) / max(0.25, thr))
        return ClassificationResult(label, conf, f"yaw={eff_yaw:+.2f} < -{thr:.2f}")
    if eff_yaw > thr:
        label = "pose_trai" if invert_left_right else "pose_phai"
        conf = min(1.0, abs(eff_yaw) / max(0.25, thr))
        return ClassificationResult(label, conf, f"yaw={eff_yaw:+.2f} > +{thr:.2f}")

    # Body shoulders clearly angled even when head looks toward camera -> do not put in center
    if body_angled:
        dir_val = float(body_yaw_score) if (body_yaw_score is not None and abs(body_yaw_score) > 1e-4) else eff_yaw
        if dir_val <= 0:
            label = "pose_phai" if invert_left_right else "pose_trai"
        else:
            label = "pose_trai" if invert_left_right else "pose_phai"
        return ClassificationResult(
            label,
            0.70,
            f"vai nghiêng (sh_ratio={shoulder_width_ratio:.2f} < {min_center_shoulder_ratio:.2f}, dir={dir_val:+.2f})",
        )

    conf = max(0.0, 1.0 - abs(eff_yaw) / thr)
    return ClassificationResult("center", conf, f"|yaw|={abs(eff_yaw):.2f} <= {thr:.2f}")


def _cosine_sim(v1: List[float], v2: List[float]) -> float:
    if not v1 or not v2:
        return 0.0
    n = min(len(v1), len(v2))
    if n == 0:
        return 0.0
    a = np.asarray(v1[:n], dtype=np.float32)
    b = np.asarray(v2[:n], dtype=np.float32)
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom < 1e-8:
        return 0.0
    sim = float(np.dot(a, b) / denom)
    return max(0.0, min(1.0, (sim + 1.0) * 0.5))


def _keypoint_similarity(
    kps_a: List[Tuple[float, float, float]],
    kps_b: List[Tuple[float, float, float]],
    min_conf: float = 0.25,
) -> Optional[float]:
    if not kps_a or not kps_b or len(kps_a) != len(kps_b):
        return None
    total_w = 0.0
    weighted_dist = 0.0
    for idx, ((ax, ay, ac), (bx, by, bc)) in enumerate(zip(kps_a, kps_b)):
        if ac >= min_conf and bc >= min_conf:
            # Emphasize elbows/wrists (indices 7..10) slightly more to separate arm gestures
            joint_boost = 1.6 if 7 <= idx <= 10 else 1.0
            w = min(ac, bc) * joint_boost
            d = math.hypot(ax - bx, ay - by)
            weighted_dist += w * d
            total_w += w
    if total_w < 1e-5:
        return None
    mean_d = weighted_dist / total_w
    return float(math.exp(-mean_d * 0.85))


def score_category_match(
    metrics: PoseMetrics,
    category: PoseCategoryConfig,
) -> float:
    """Compute similarity score [0, 1] between a detected pose and a configured category."""
    if not category.samples and not category.centroid_vector:
        return 0.0

    sample_scores: List[float] = []
    for sample in category.samples:
        cos_s = _cosine_sim(metrics.feature_vector, sample.feature_vector)
        yaw_s = max(0.0, 1.0 - abs(metrics.yaw_score - sample.yaw_score) * 0.85)
        body_yaw_s = max(0.0, 1.0 - abs(metrics.body_yaw_score - sample.body_yaw_score) * 0.90)
        sh_diff = abs(metrics.shoulder_width_ratio - sample.shoulder_width_ratio)
        sh_s = max(0.0, 1.0 - sh_diff * 2.2)
        kp_s = _keypoint_similarity(metrics.keypoints_normalized, sample.keypoints_normalized)

        # Arm gesture agreement signal (e.g. khoanh_tay vs tha_tay)
        arm_s = 0.75
        if (
            sample.arm_pose != ArmPoseType.UNKNOWN.value
            and metrics.arm_pose.arm_pose != ArmPoseType.UNKNOWN.value
        ):
            arm_s = 1.0 if sample.arm_pose == metrics.arm_pose.arm_pose else 0.35

        front_s = 0.55 * yaw_s + 0.25 * body_yaw_s + 0.20 * sh_s
        if kp_s is not None:
            combined = 0.38 * cos_s + 0.24 * kp_s + 0.23 * front_s + 0.15 * arm_s
        else:
            combined = 0.52 * cos_s + 0.28 * front_s + 0.20 * arm_s
        sample_scores.append(combined)

    if sample_scores:
        sample_scores.sort(reverse=True)
        top_k = sample_scores[: min(3, len(sample_scores))]
        nn_score = 0.65 * sample_scores[0] + 0.35 * (sum(top_k) / len(top_k))
    else:
        nn_score = 0.0

    if category.centroid_vector:
        cent_cos = _cosine_sim(metrics.feature_vector, category.centroid_vector)
        if sample_scores:
            return float(0.75 * nn_score + 0.25 * cent_cos)
        return float(cent_cos)

    return float(nn_score)


def classify_by_config(
    metrics: PoseMetrics,
    profile: PoseConfigProfile,
    match_threshold: Optional[float] = None,
) -> ClassificationResult:
    """Match pose against custom sample-based PoseConfigProfile."""
    threshold = float(
        profile.match_threshold if match_threshold is None else match_threshold
    )
    enabled_cats = [
        c for c in profile.categories
        if c.enabled and (c.samples or c.centroid_vector)
    ]
    if not enabled_cats:
        return ClassificationResult(
            None,
            0.0,
            "Config chưa có mục nào được kích hoạt hoặc chưa import ảnh mẫu",
        )

    best_cat: Optional[PoseCategoryConfig] = None
    best_score = -1.0
    for cat in enabled_cats:
        if cat.require_standing and not metrics.standing.is_standing:
            continue
        score = score_category_match(metrics, cat)
        if score > best_score:
            best_score = score
            best_cat = cat

    if best_cat is None:
        return ClassificationResult(None, 0.0, "Không đạt điều kiện dáng đứng của config")

    if best_score >= threshold:
        return ClassificationResult(
            best_cat.name,
            best_score,
            f"Khớp '{best_cat.name}' ({best_score:.2f} >= {threshold:.2f}, {metrics.arm_pose.label})",
            matched_category_config=best_cat,
        )

    return ClassificationResult(
        None,
        best_score,
        f"Độ khớp thấp nhất '{best_cat.name}'={best_score:.2f} < {threshold:.2f}",
    )
