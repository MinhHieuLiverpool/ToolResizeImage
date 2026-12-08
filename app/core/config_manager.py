"""Manage custom Pose Config JSON profiles and sample image feature extraction."""

from __future__ import annotations

import json
import os
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from app.core.image_processor import load_image_exif_rgb
from app.core.models import (
    ArmPoseType,
    FramingMode,
    PoseCategoryConfig,
    PoseConfigProfile,
    PoseDetection,
    PoseMetrics,
    SUPPORTED_IMAGE_EXTENSIONS,
    SampleEntry,
)
from app.core.pose_detector import BasePoseDetector
from app.core.pose_features import extract_pose_metrics

CONFIGS_DIR = Path("configs")


def _now_iso() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def create_default_profile(name: str = "Mặc định 3 hướng") -> PoseConfigProfile:
    """Create a starter profile with pose_trai, center, pose_phai categories."""
    now = _now_iso()
    return PoseConfigProfile(
        profile_name=name,
        version=1,
        description="Bộ cấu hình 3 hướng đứng cơ bản (trái / chính diện / phải)",
        created_at=now,
        updated_at=now,
        match_threshold=0.72,
        yaw_threshold=0.18,
        categories=[
            PoseCategoryConfig(
                name="pose_trai",
                enabled=True,
                description="Dáng đứng quay sang trái",
                require_standing=True,
            ),
            PoseCategoryConfig(
                name="center",
                enabled=True,
                description="Dáng đứng chính diện",
                require_standing=True,
            ),
            PoseCategoryConfig(
                name="pose_phai",
                enabled=True,
                description="Dáng đứng quay sang phải",
                require_standing=True,
            ),
        ],
    )


def recompute_category_centroid(category: PoseCategoryConfig) -> None:
    """Compute L2-normalized centroid vector and learned framing depth across samples."""
    vectors = [s.feature_vector for s in category.samples if s.feature_vector]
    if not vectors:
        category.centroid_vector = []
        category.target_bottom_torso = None
        return

    # Align vector dimensions in case profile mixes 42D & 48D samples
    min_len = min(len(v) for v in vectors)
    mat = np.asarray([v[:min_len] for v in vectors], dtype=np.float32)
    mean_vec = mat.mean(axis=0)
    norm = float(np.linalg.norm(mean_vec))
    if norm > 1e-6:
        mean_vec = mean_vec / norm
    category.centroid_vector = [float(x) for x in mean_vec.tolist()]

    bottoms = [
        float(s.framing_bottom_torso)
        for s in category.samples
        if s.framing_bottom_torso is not None
    ]
    category.target_bottom_torso = (
        float(np.median(np.asarray(bottoms, dtype=np.float32))) if bottoms else None
    )

    tops = [
        float(s.framing_top_torso)
        for s in category.samples
        if s.framing_top_torso is not None
    ]
    category.target_top_torso = (
        float(np.median(np.asarray(tops, dtype=np.float32))) if tops else None
    )


def extract_sample_entry(
    image_path: str | Path,
    detector: BasePoseDetector,
) -> Tuple[Optional[SampleEntry], Optional[PoseDetection], Optional[PoseMetrics], str]:
    """Run pose detection and feature extraction on a single sample image."""
    path_str = str(Path(image_path).resolve())
    try:
        _, rgb_arr = load_image_exif_rgb(path_str)
    except Exception as exc:
        return None, None, None, f"Lỗi đọc ảnh '{Path(path_str).name}': {exc}"

    det = detector.detect(rgb_arr)
    if det is None:
        return None, None, None, f"Không nhận diện được người trong '{Path(path_str).name}'"

    metrics = extract_pose_metrics(det, allow_half_body=True)
    knees = [
        a
        for a in (metrics.standing.left_knee_angle_deg, metrics.standing.right_knee_angle_deg)
        if a is not None
    ]
    avg_knee = (sum(knees) / len(knees)) if knees else None

    entry = SampleEntry(
        image_path=path_str,
        feature_vector=metrics.feature_vector,
        yaw_score=metrics.yaw_score,
        body_yaw_score=metrics.body_yaw_score,
        shoulder_width_ratio=metrics.shoulder_width_ratio,
        torso_tilt_deg=metrics.standing.torso_tilt_deg,
        knee_angle_deg=avg_knee,
        extracted_by=det.backend_name,
        keypoints_normalized=metrics.keypoints_normalized,
        arm_pose=metrics.arm_pose.arm_pose,
        arm_pose_label=metrics.arm_pose.label,
        framing_top_torso=metrics.framing_top_torso,
        framing_bottom_torso=metrics.framing_bottom_torso,
        framing_style=metrics.framing_style,
    )
    frame_vi = {
        FramingMode.FULL_BODY.value: "Toàn thân",
        FramingMode.THREE_QUARTER.value: "3/4 thân",
        FramingMode.HALF_BODY.value: "Nửa thân",
    }.get(metrics.framing_style, metrics.framing_style)
    status_msg = (
        f"OK ({det.backend_name}): {frame_vi} | {metrics.arm_pose.label} | "
        f"yaw={metrics.yaw_score:+.2f} | {metrics.standing.reason}"
    )
    return entry, det, metrics, status_msg


def import_sample_folder_tree(
    root_folder: str | Path,
    detector: BasePoseDetector,
    profile: Optional[PoseConfigProfile] = None,
) -> Tuple[PoseConfigProfile, List[str]]:
    """Import a root directory where each subfolder is a pose category name."""
    root = Path(root_folder)
    if profile is None:
        profile = PoseConfigProfile(
            profile_name=root.name or "Custom Pose Profile",
            created_at=_now_iso(),
            updated_at=_now_iso(),
            source_backend=detector.backend_name,
        )

    logs: List[str] = []
    if not root.is_dir():
        return profile, [f"Thư mục không tồn tại: {root}"]

    existing_map: Dict[str, PoseCategoryConfig] = {c.name: c for c in profile.categories}

    for entry in sorted(root.iterdir(), key=lambda p: p.name.lower()):
        if not entry.is_dir():
            continue
        cat_name = entry.name.strip()
        if not cat_name:
            continue
        cat = existing_map.get(cat_name)
        if cat is None:
            cat = PoseCategoryConfig(name=cat_name, enabled=True, require_standing=True)
            profile.categories.append(cat)
            existing_map[cat_name] = cat

        existing_paths = {s.image_path for s in cat.samples}
        for dirpath, _, filenames in os.walk(entry):
            for fname in sorted(filenames):
                if os.path.splitext(fname)[1].lower() not in SUPPORTED_IMAGE_EXTENSIONS:
                    continue
                img_path = str((Path(dirpath) / fname).resolve())
                if img_path in existing_paths:
                    continue
                sample, _, _, msg = extract_sample_entry(img_path, detector)
                if sample is not None:
                    cat.samples.append(sample)
                    existing_paths.add(img_path)
                    logs.append(f"[{cat_name}] {fname}: {msg}")
                else:
                    logs.append(f"[{cat_name}] BỎ QUA {fname}: {msg}")

        recompute_category_centroid(cat)

    profile.source_backend = detector.backend_name
    profile.updated_at = _now_iso()
    return profile, logs


def reextract_profile_with_detector(
    profile: PoseConfigProfile,
    detector: BasePoseDetector,
) -> List[str]:
    """Re-extract sample feature vectors for all existing sample paths using another model."""
    logs: List[str] = []
    for cat in profile.categories:
        updated_samples: List[SampleEntry] = []
        for s in cat.samples:
            if not Path(s.image_path).is_file():
                logs.append(f"[{cat.name}] Không thấy file: {s.image_path} (giữ vector cũ)")
                updated_samples.append(s)
                continue
            new_entry, _, _, msg = extract_sample_entry(s.image_path, detector)
            if new_entry is not None:
                updated_samples.append(new_entry)
                logs.append(f"[{cat.name}] {Path(s.image_path).name}: {msg}")
            else:
                updated_samples.append(s)
                logs.append(f"[{cat.name}] Giữ vector cũ cho {Path(s.image_path).name}: {msg}")
        cat.samples = updated_samples
        recompute_category_centroid(cat)

    profile.source_backend = detector.backend_name
    profile.updated_at = _now_iso()
    return logs


def profile_to_dict(profile: PoseConfigProfile) -> dict:
    return {
        "profile_name": profile.profile_name,
        "version": profile.version,
        "description": profile.description,
        "created_at": profile.created_at,
        "updated_at": profile.updated_at,
        "source_backend": profile.source_backend,
        "match_threshold": profile.match_threshold,
        "yaw_threshold": profile.yaw_threshold,
        "categories": [
            {
                "name": cat.name,
                "enabled": cat.enabled,
                "description": cat.description,
                "require_standing": cat.require_standing,
                "framing_mode": cat.framing_mode,
                "target_top_torso": cat.target_top_torso,
                "target_bottom_torso": cat.target_bottom_torso,
                "centroid_vector": cat.centroid_vector,
                "samples": [
                    {
                        "image_path": s.image_path,
                        "feature_vector": s.feature_vector,
                        "yaw_score": s.yaw_score,
                        "body_yaw_score": s.body_yaw_score,
                        "shoulder_width_ratio": s.shoulder_width_ratio,
                        "torso_tilt_deg": s.torso_tilt_deg,
                        "knee_angle_deg": s.knee_angle_deg,
                        "extracted_by": s.extracted_by,
                        "keypoints_normalized": [list(kp) for kp in s.keypoints_normalized],
                        "arm_pose": s.arm_pose,
                        "arm_pose_label": s.arm_pose_label,
                        "framing_top_torso": s.framing_top_torso,
                        "framing_bottom_torso": s.framing_bottom_torso,
                        "framing_style": s.framing_style,
                    }
                    for s in cat.samples
                ],
            }
            for cat in profile.categories
        ],
    }


def dict_to_profile(data: dict) -> PoseConfigProfile:
    categories: List[PoseCategoryConfig] = []
    for c in data.get("categories", []):
        samples: List[SampleEntry] = []
        for s in c.get("samples", []):
            kps_norm = [tuple(kp) for kp in s.get("keypoints_normalized", [])]
            framing_top = s.get("framing_top_torso")
            framing_bottom = s.get("framing_bottom_torso")
            framing_style = s.get("framing_style", "")
            # Infer half-body framing for legacy configs lacking explicit framing fields
            if framing_bottom is None and len(kps_norm) == 17:
                has_knees = kps_norm[13][2] >= 0.25 or kps_norm[14][2] >= 0.25
                has_ankles = kps_norm[15][2] >= 0.25 or kps_norm[16][2] >= 0.25
                if not has_knees and not has_ankles:
                    framing_top = 0.85
                    framing_bottom = 1.08
                    framing_style = FramingMode.HALF_BODY.value
                elif has_knees and not has_ankles:
                    framing_top = 0.85
                    framing_bottom = 2.05
                    framing_style = FramingMode.THREE_QUARTER.value
                else:
                    framing_top = 0.85
                    framing_bottom = 3.0
                    framing_style = FramingMode.FULL_BODY.value

            samples.append(
                SampleEntry(
                    image_path=s.get("image_path", ""),
                    feature_vector=[float(v) for v in s.get("feature_vector", [])],
                    yaw_score=float(s.get("yaw_score", 0.0)),
                    body_yaw_score=float(s.get("body_yaw_score", s.get("yaw_score", 0.0))),
                    shoulder_width_ratio=float(s.get("shoulder_width_ratio", 0.60)),
                    torso_tilt_deg=float(s.get("torso_tilt_deg", 0.0)),
                    knee_angle_deg=s.get("knee_angle_deg"),
                    extracted_by=s.get("extracted_by", ""),
                    keypoints_normalized=kps_norm,
                    arm_pose=s.get("arm_pose", ArmPoseType.UNKNOWN.value),
                    arm_pose_label=s.get("arm_pose_label", "Không rõ tay"),
                    framing_top_torso=framing_top,
                    framing_bottom_torso=framing_bottom,
                    framing_style=framing_style or FramingMode.FULL_BODY.value,
                )
            )
        cat = PoseCategoryConfig(
            name=c.get("name", "unnamed"),
            enabled=bool(c.get("enabled", True)),
            description=c.get("description", ""),
            require_standing=bool(c.get("require_standing", True)),
            framing_mode=c.get("framing_mode", FramingMode.AUTO.value),
            target_top_torso=c.get("target_top_torso"),
            target_bottom_torso=c.get("target_bottom_torso"),
            samples=samples,
            centroid_vector=[float(v) for v in c.get("centroid_vector", [])],
        )
        if cat.samples and (not cat.centroid_vector or cat.target_bottom_torso is None):
            recompute_category_centroid(cat)
        categories.append(cat)

    return PoseConfigProfile(
        profile_name=data.get("profile_name", "Loaded Profile"),
        version=int(data.get("version", 1)),
        description=data.get("description", ""),
        created_at=data.get("created_at", ""),
        updated_at=data.get("updated_at", ""),
        source_backend=data.get("source_backend", ""),
        match_threshold=float(data.get("match_threshold", 0.72)),
        yaw_threshold=float(data.get("yaw_threshold", 0.18)),
        categories=categories,
    )


def save_profile(profile: PoseConfigProfile, file_path: str | Path) -> Path:
    """Serialize PoseConfigProfile to a UTF-8 JSON file."""
    target = Path(file_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    profile.updated_at = _now_iso()
    for cat in profile.categories:
        recompute_category_centroid(cat)
    with open(target, "w", encoding="utf-8") as f:
        json.dump(profile_to_dict(profile), f, ensure_ascii=False, indent=2)
    return target


def load_profile(file_path: str | Path) -> PoseConfigProfile:
    """Load PoseConfigProfile from JSON file."""
    with open(file_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return dict_to_profile(data)


def list_saved_configs(configs_dir: str | Path = CONFIGS_DIR) -> List[Path]:
    """Return sorted list of .json files in configs directory."""
    root = Path(configs_dir)
    if not root.is_dir():
        return []
    return sorted(root.glob("*.json"), key=lambda p: p.name.lower())
