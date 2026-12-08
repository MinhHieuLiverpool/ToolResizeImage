"""Core dataclasses and constants for AI Pose Filtering & Smart Crop."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Tuple


# Canonical COCO-17 keypoint names and index order shared across all AI backends
COCO_KEYPOINT_NAMES: Tuple[str, ...] = (
    "nose",            # 0
    "left_eye",        # 1
    "right_eye",       # 2
    "left_ear",        # 3
    "right_ear",       # 4
    "left_shoulder",   # 5
    "right_shoulder",  # 6
    "left_elbow",      # 7
    "right_elbow",     # 8
    "left_wrist",      # 9
    "right_wrist",     # 10
    "left_hip",        # 11
    "right_hip",       # 12
    "left_knee",       # 13
    "right_knee",      # 14
    "left_ankle",      # 15
    "right_ankle",     # 16
)

# Skeleton edges (pairs of COCO-17 indices) for visualization overlay
COCO_SKELETON_EDGES: Tuple[Tuple[int, int], ...] = (
    (0, 1), (0, 2), (1, 3), (2, 4),
    (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),
    (5, 11), (6, 12), (11, 12),
    (11, 13), (13, 15), (12, 14), (14, 16),
)

SUPPORTED_IMAGE_EXTENSIONS: Tuple[str, ...] = (".jpg", ".jpeg", ".png", ".webp")


class ProcessMode(str, Enum):
    SMART_CROP_RESIZE = "smart_crop_resize"
    FILTER_COPY_ORIGINAL = "filter_copy_original"


class ClassifierMode(str, Enum):
    YAW_HEURISTIC = "yaw_heuristic"
    CUSTOM_CONFIG = "custom_config"


class PoseBackendType(str, Enum):
    MEDIAPIPE = "mediapipe"
    YOLOV8 = "yolov8"
    YOLOV8_ONNX = "yolov8_onnx"
    TORCHVISION = "torchvision"


class FramingMode(str, Enum):
    AUTO = "auto"
    FULL_BODY = "full_body"
    THREE_QUARTER = "three_quarter"
    HALF_BODY = "half_body"


class ArmPoseType(str, Enum):
    ANY = "any"
    CROSSED_ARMS = "khoanh_tay"
    HANDS_ON_HIPS = "chong_hong"
    RAISED_ARMS = "gio_tay"
    BENT_IN_FRONT = "gap_tay_truoc_nguc"
    ARMS_DOWN = "tha_tay"
    UNKNOWN = "khong_ro"


ARM_POSE_LABELS: Dict[str, str] = {
    ArmPoseType.ANY.value: "Tất cả dáng tay",
    ArmPoseType.CROSSED_ARMS.value: "Khoanh tay",
    ArmPoseType.HANDS_ON_HIPS.value: "Chống hông",
    ArmPoseType.RAISED_ARMS.value: "Giơ tay",
    ArmPoseType.BENT_IN_FRONT.value: "Gập tay trước ngực",
    ArmPoseType.ARMS_DOWN.value: "Thả tay tự nhiên",
    ArmPoseType.UNKNOWN.value: "Không rõ tay",
}


@dataclass
class Keypoint:
    """Single 2D/3D keypoint in image pixel coordinates (+ optional MediaPipe z depth)."""
    x: float
    y: float
    confidence: float = 0.0
    z: float = 0.0

    def is_valid(self, min_conf: float = 0.25) -> bool:
        return self.confidence >= min_conf


@dataclass
class PoseDetection:
    """Model-agnostic person + canonical COCO-17 pose detection result."""
    keypoints: List[Keypoint]  # Always length 17 (COCO order)
    bbox: Tuple[float, float, float, float]  # (x1, y1, x2, y2) in image pixels
    confidence: float
    image_width: int
    image_height: int
    backend_name: str = ""

    def kp(self, index: int) -> Keypoint:
        return self.keypoints[index]


@dataclass
class StandingEvaluation:
    """Result of standing posture validation."""
    is_standing: bool
    reason: str
    torso_tilt_deg: float = 0.0
    body_axis_tilt_deg: float = 0.0
    left_knee_angle_deg: Optional[float] = None
    right_knee_angle_deg: Optional[float] = None
    hip_angle_deg: Optional[float] = None
    body_height_ratio: float = 0.0
    thigh_vertical_ratio: float = 0.0
    is_half_body_frame: bool = False


@dataclass
class ArmPoseAnalysis:
    """Detected arm/hand posture (crossed arms, hands on hips, relaxed, raised, etc.)."""
    arm_pose: str  # ArmPoseType value
    label: str     # Human-readable Vietnamese label
    confidence: float = 0.0
    left_elbow_angle_deg: Optional[float] = None
    right_elbow_angle_deg: Optional[float] = None
    wrists_crossed: bool = False


@dataclass
class PoseMetrics:
    """Extracted model-invariant pose metrics and feature vector."""
    yaw_score: float  # [-1.0 (image left) .. 0.0 (center) .. +1.0 (image right)]
    standing: StandingEvaluation
    arm_pose: ArmPoseAnalysis
    feature_vector: List[float]  # Fixed-length normalized vector for cross-model matching
    keypoints_normalized: List[Tuple[float, float, float]]  # 17 normalized (x, y, conf)
    body_yaw_score: float = 0.0
    shoulder_width_ratio: float = 0.60
    framing_top_torso: Optional[float] = None
    framing_bottom_torso: Optional[float] = None  # Bottom edge below shoulders in torso_h units
    framing_style: str = FramingMode.FULL_BODY.value


@dataclass
class SampleEntry:
    """Single imported sample image inside a custom pose category."""
    image_path: str
    feature_vector: List[float]
    yaw_score: float = 0.0
    body_yaw_score: float = 0.0
    shoulder_width_ratio: float = 0.60
    torso_tilt_deg: float = 0.0
    knee_angle_deg: Optional[float] = None
    extracted_by: str = ""
    keypoints_normalized: List[Tuple[float, float, float]] = field(default_factory=list)
    arm_pose: str = ArmPoseType.UNKNOWN.value
    arm_pose_label: str = "Không rõ tay"
    framing_top_torso: Optional[float] = None
    framing_bottom_torso: Optional[float] = None
    framing_style: str = FramingMode.FULL_BODY.value


@dataclass
class PoseCategoryConfig:
    """User-defined standing pose category / output subfolder."""
    name: str
    enabled: bool = True
    description: str = ""
    require_standing: bool = True
    framing_mode: str = FramingMode.AUTO.value
    target_top_torso: Optional[float] = None
    target_bottom_torso: Optional[float] = None
    samples: List[SampleEntry] = field(default_factory=list)
    centroid_vector: List[float] = field(default_factory=list)


@dataclass
class PoseConfigProfile:
    """Saved JSON configuration for tracking and recognizing poses across models."""
    profile_name: str = "Default Pose Profile"
    version: int = 1
    description: str = ""
    created_at: str = ""
    updated_at: str = ""
    source_backend: str = ""
    match_threshold: float = 0.72
    yaw_threshold: float = 0.18
    categories: List[PoseCategoryConfig] = field(default_factory=list)


@dataclass
class ProcessSettings:
    """Configuration for a batch processing run."""
    input_dir: str
    output_dir: str
    target_width: int = 1200
    target_height: int = 1600
    process_mode: ProcessMode = ProcessMode.SMART_CROP_RESIZE
    classifier_mode: ClassifierMode = ClassifierMode.YAW_HEURISTIC
    backend_type: PoseBackendType = PoseBackendType.MEDIAPIPE
    yolo_model_path: str = "yolov8n-pose.pt"
    yolo_onnx_path: str = "models/yolov8n-pose.onnx"
    mediapipe_model_complexity: int = 1
    mediapipe_task_path: str = ""
    filter_standing: bool = True
    allow_half_body: bool = False
    allow_occluded_ankles: bool = False
    min_knee_angle: float = 142.0
    max_torso_tilt: float = 28.0
    min_body_height_ratio: float = 0.22
    yaw_threshold: float = 0.18
    min_center_shoulder_ratio: float = 0.54
    invert_left_right: bool = False
    arm_pose_filter: str = ArmPoseType.ANY.value
    allowed_arm_poses: Optional[List[str]] = None  # If set, only keep these ArmPoseType values
    group_by_arm_pose: bool = False  # Subdivide output into <category>/<arm_pose>/
    framing_mode: str = FramingMode.AUTO.value
    config_profile_path: str = ""
    config_match_threshold: float = 0.72
    save_unmatched: bool = False
    headroom_ratio: float = 0.10
    max_workers: int = 4
    jpeg_quality: int = 95
    min_detection_conf: float = 0.35


@dataclass
class ExportedItemRecord:
    """Metadata for an exported image to support instant post-export arm-pose filtering."""
    dest_path: str
    source_path: str
    category: str
    arm_pose: str
    arm_pose_label: str
    yaw_score: float = 0.0
    body_yaw_score: float = 0.0
    shoulder_width_ratio: float = 0.60


@dataclass
class BatchStats:
    """Live counters during batch processing."""
    total_files: int = 0
    processed_files: int = 0
    matched_files: int = 0
    rejected_non_standing: int = 0
    rejected_no_pose: int = 0
    rejected_unmatched: int = 0
    error_files: int = 0
    category_counts: Dict[str, int] = field(default_factory=dict)
    arm_pose_counts: Dict[str, int] = field(default_factory=dict)
