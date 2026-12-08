"""AI Pose detection backends (MediaPipe Pose & YOLOv8-Pose) unified to COCO-17."""

from __future__ import annotations

import importlib.util
import os
import urllib.request
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from app.core.models import Keypoint, PoseBackendType, PoseDetection

# Mapping from canonical COCO-17 index -> MediaPipe 33-landmark index
MEDIAPIPE_TO_COCO17: Tuple[int, ...] = (
    0,   # 0: nose
    2,   # 1: left_eye
    5,   # 2: right_eye
    7,   # 3: left_ear
    8,   # 4: right_ear
    11,  # 5: left_shoulder
    12,  # 6: right_shoulder
    13,  # 7: left_elbow
    14,  # 8: right_elbow
    15,  # 9: left_wrist
    16,  # 10: right_wrist
    23,  # 11: left_hip
    24,  # 12: right_hip
    25,  # 13: left_knee
    26,  # 14: right_knee
    27,  # 15: left_ankle
    28,  # 16: right_ankle
)

DEFAULT_MEDIAPIPE_TASK_URL = (
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
    "pose_landmarker_full/float16/latest/pose_landmarker_full.task"
)


def check_backend_availability() -> Dict[str, Tuple[bool, str]]:
    """Return installation status and short description for supported AI backends."""
    status: Dict[str, Tuple[bool, str]] = {}

    mp_spec = importlib.util.find_spec("mediapipe")
    if mp_spec is not None:
        status[PoseBackendType.MEDIAPIPE.value] = (True, "MediaPipe Pose sẵn sàng")
    else:
        status[PoseBackendType.MEDIAPIPE.value] = (
            False,
            "Chưa cài 'mediapipe' (pip install mediapipe)",
        )

    yolo_spec = importlib.util.find_spec("ultralytics")
    if yolo_spec is not None:
        status[PoseBackendType.YOLOV8.value] = (True, "YOLOv8-Pose (Ultralytics) sẵn sàng")
    else:
        status[PoseBackendType.YOLOV8.value] = (
            False,
            "Chưa cài 'ultralytics' (pip install ultralytics)",
        )

    cv2_spec = importlib.util.find_spec("cv2")
    if cv2_spec is not None:
        status[PoseBackendType.YOLOV8_ONNX.value] = (
            True,
            "OpenCV DNN sẵn sàng (cần file .onnx)",
        )
    else:
        status[PoseBackendType.YOLOV8_ONNX.value] = (
            False,
            "Chưa cài 'opencv-python-headless'",
        )

    tv_spec = importlib.util.find_spec("torchvision")
    if tv_spec is not None and importlib.util.find_spec("torch") is not None:
        status[PoseBackendType.TORCHVISION.value] = (
            True,
            "TorchVision KeypointRCNN sẵn sàng",
        )
    else:
        status[PoseBackendType.TORCHVISION.value] = (
            False,
            "Chưa cài 'torch' & 'torchvision'",
        )

    return status


class BasePoseDetector(ABC):
    """Abstract base class for pose detection backends."""

    backend_name: str = "base"

    @abstractmethod
    def detect(self, rgb_image: np.ndarray) -> Optional[PoseDetection]:
        """Detect primary person pose in an RGB uint8 image (H, W, 3)."""
        raise NotImplementedError

    def close(self) -> None:
        """Release underlying model resources if needed."""
        return None


class MediaPipePoseDetector(BasePoseDetector):
    """MediaPipe Pose detector supporting both mp.solutions and mp.tasks APIs."""

    def __init__(
        self,
        model_complexity: int = 1,
        min_detection_conf: float = 0.45,
        task_model_path: str = "",
    ) -> None:
        try:
            import mediapipe as mp
        except ImportError as exc:
            raise RuntimeError(
                "Thư viện 'mediapipe' chưa được cài đặt. "
                "Hãy chạy: pip install mediapipe"
            ) from exc

        self._mp = mp
        self._min_conf = float(min_detection_conf)
        self._complexity = int(model_complexity)
        self._use_tasks = False
        self._pose = None
        self._landmarker = None
        self.backend_name = f"mediapipe_c{self._complexity}"

        if hasattr(mp, "solutions") and hasattr(mp.solutions, "pose"):
            self._pose = mp.solutions.pose.Pose(
                static_image_mode=True,
                model_complexity=self._complexity,
                enable_segmentation=False,
                min_detection_confidence=self._min_conf,
            )
        else:
            self._use_tasks = True
            self._init_tasks_landmarker(task_model_path)

    def _init_tasks_landmarker(self, task_model_path: str) -> None:
        from mediapipe.tasks import python as mp_tasks
        from mediapipe.tasks.python import vision as mp_vision

        model_path = self._resolve_task_model_path(task_model_path)
        base_options = mp_tasks.BaseOptions(model_asset_path=str(model_path))
        options = mp_vision.PoseLandmarkerOptions(
            base_options=base_options,
            running_mode=mp_vision.RunningMode.IMAGE,
            num_poses=1,
            min_pose_detection_confidence=self._min_conf,
            min_pose_presence_confidence=self._min_conf,
        )
        self._landmarker = mp_vision.PoseLandmarker.create_from_options(options)

    @staticmethod
    def _resolve_task_model_path(explicit_path: str) -> Path:
        if explicit_path and Path(explicit_path).is_file():
            return Path(explicit_path)

        default_dir = Path("models")
        default_dir.mkdir(parents=True, exist_ok=True)
        local_task = default_dir / "pose_landmarker_full.task"
        if local_task.is_file():
            return local_task

        try:
            urllib.request.urlretrieve(DEFAULT_MEDIAPIPE_TASK_URL, str(local_task))
        except Exception as exc:
            raise RuntimeError(
                "Không tìm thấy file model MediaPipe Tasks (.task) và không thể tự tải về. "
                f"Vui lòng tải 'pose_landmarker_full.task' đặt vào '{local_task}' "
                "hoặc chọn đường dẫn file .task trong cấu hình."
            ) from exc
        return local_task

    def detect(self, rgb_image: np.ndarray) -> Optional[PoseDetection]:
        h, w = rgb_image.shape[:2]
        if h <= 0 or w <= 0:
            return None

        if not self._use_tasks:
            result = self._pose.process(rgb_image)
            if not result.pose_landmarks:
                return None
            landmarks = result.pose_landmarks.landmark
        else:
            mp_image = self._mp.Image(
                image_format=self._mp.ImageFormat.SRGB,
                data=np.ascontiguousarray(rgb_image),
            )
            result = self._landmarker.detect(mp_image)
            if not result.pose_landmarks:
                return None
            landmarks = result.pose_landmarks[0]

        keypoints: List[Keypoint] = []
        for mp_idx in MEDIAPIPE_TO_COCO17:
            lm = landmarks[mp_idx]
            vis = float(getattr(lm, "visibility", getattr(lm, "presence", 1.0)))
            in_frame = (-0.02 <= float(lm.x) <= 1.02) and (-0.02 <= float(lm.y) <= 1.02)
            conf = max(0.0, min(1.0, vis)) if in_frame else 0.0
            keypoints.append(
                Keypoint(
                    x=float(lm.x) * w,
                    y=float(lm.y) * h,
                    confidence=conf,
                    z=float(getattr(lm, "z", 0.0)),
                )
            )

        # Build tight bbox from visible in-frame MP landmarks
        xs: List[float] = []
        ys: List[float] = []
        confs: List[float] = []
        for lm in landmarks:
            vis = float(getattr(lm, "visibility", getattr(lm, "presence", 1.0)))
            in_frame = (-0.02 <= float(lm.x) <= 1.02) and (-0.02 <= float(lm.y) <= 1.02)
            if vis >= 0.20 and in_frame:
                px = max(0.0, min(float(w), float(lm.x) * w))
                py = max(0.0, min(float(h), float(lm.y) * h))
                xs.append(px)
                ys.append(py)
                confs.append(vis)

        if not xs or not ys:
            return None

        bbox = (min(xs), min(ys), max(xs), max(ys))
        avg_conf = float(sum(confs) / len(confs))
        return PoseDetection(
            keypoints=keypoints,
            bbox=bbox,
            confidence=avg_conf,
            image_width=w,
            image_height=h,
            backend_name=self.backend_name,
        )

    def close(self) -> None:
        if self._pose is not None:
            self._pose.close()
            self._pose = None
        if self._landmarker is not None:
            self._landmarker.close()
            self._landmarker = None


class YOLOv8PoseDetector(BasePoseDetector):
    """Ultralytics YOLOv8-Pose / YOLO11-Pose detector."""

    def __init__(
        self,
        model_path: str = "yolov8n-pose.pt",
        min_detection_conf: float = 0.35,
    ) -> None:
        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise RuntimeError(
                "Thư viện 'ultralytics' chưa được cài đặt. "
                "Hãy chạy: pip install ultralytics"
            ) from exc

        self._model_path = model_path.strip() or "yolov8n-pose.pt"
        self._min_conf = float(min_detection_conf)
        self._model = YOLO(self._model_path)
        self.backend_name = f"yolo:{Path(self._model_path).stem}"

    def detect(self, rgb_image: np.ndarray) -> Optional[PoseDetection]:
        h, w = rgb_image.shape[:2]
        if h <= 0 or w <= 0:
            return None

        # Ultralytics expects BGR when given numpy array
        bgr_image = np.ascontiguousarray(rgb_image[:, :, ::-1])
        results = self._model.predict(
            source=bgr_image,
            conf=self._min_conf,
            verbose=False,
        )
        if not results:
            return None

        res = results[0]
        if res.boxes is None or len(res.boxes) == 0 or res.keypoints is None:
            return None

        boxes_xyxy = res.boxes.xyxy.cpu().numpy()
        boxes_conf = res.boxes.conf.cpu().numpy()
        kps_xy = res.keypoints.xy.cpu().numpy()
        if res.keypoints.conf is not None:
            kps_conf = res.keypoints.conf.cpu().numpy()
        else:
            kps_conf = np.ones((len(boxes_xyxy), 17), dtype=np.float32)

        # Pick primary person: balance box area prominence & detection confidence
        img_area = float(max(1, w * h))
        best_idx = -1
        best_score = -1.0
        for idx in range(len(boxes_xyxy)):
            x1, y1, x2, y2 = boxes_xyxy[idx]
            area_ratio = max(0.0, (x2 - x1) * (y2 - y1)) / img_area
            conf = float(boxes_conf[idx])
            score = area_ratio * 0.65 + conf * 0.35
            if score > best_score:
                best_score = score
                best_idx = idx

        if best_idx < 0:
            return None

        x1, y1, x2, y2 = [float(v) for v in boxes_xyxy[best_idx]]
        person_conf = float(boxes_conf[best_idx])
        keypoints: List[Keypoint] = []
        for k_idx in range(17):
            kx, ky = kps_xy[best_idx][k_idx]
            kc = float(kps_conf[best_idx][k_idx])
            keypoints.append(Keypoint(x=float(kx), y=float(ky), confidence=kc))

        return PoseDetection(
            keypoints=keypoints,
            bbox=(
                max(0.0, x1),
                max(0.0, y1),
                min(float(w), x2),
                min(float(h), y2),
            ),
            confidence=person_conf,
            image_width=w,
            image_height=h,
            backend_name=self.backend_name,
        )


class YOLOv8OnnxPoseDetector(BasePoseDetector):
    """YOLOv8-Pose / YOLO11-Pose via OpenCV DNN ONNX (no ultralytics/torch required)."""

    def __init__(
        self,
        onnx_path: str = "models/yolov8n-pose.onnx",
        min_detection_conf: float = 0.35,
        input_size: int = 640,
    ) -> None:
        import cv2

        model_file = Path(onnx_path.strip() or "models/yolov8n-pose.onnx")
        if not model_file.is_file():
            raise RuntimeError(
                f"Không tìm thấy file model ONNX: '{model_file}'. "
                "Hãy chọn file .onnx hợp lệ hoặc dùng MediaPipe / YOLOv8 (.pt)."
            )

        self._cv2 = cv2
        self._net = cv2.dnn.readNetFromONNX(str(model_file))
        self._min_conf = float(min_detection_conf)
        self._input_size = int(input_size)
        self.backend_name = f"onnx:{model_file.stem}"

    def detect(self, rgb_image: np.ndarray) -> Optional[PoseDetection]:
        cv2 = self._cv2
        h, w = rgb_image.shape[:2]
        if h <= 0 or w <= 0:
            return None

        sz = self._input_size
        scale = min(sz / float(w), sz / float(h))
        new_w = max(1, int(round(w * scale)))
        new_h = max(1, int(round(h * scale)))
        pad_x = (sz - new_w) * 0.5
        pad_y = (sz - new_h) * 0.5

        resized = cv2.resize(rgb_image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        canvas = np.full((sz, sz, 3), 114, dtype=np.uint8)
        top = int(round(pad_y))
        left = int(round(pad_x))
        canvas[top : top + new_h, left : left + new_w] = resized

        blob = cv2.dnn.blobFromImage(
            canvas,
            scalefactor=1.0 / 255.0,
            size=(sz, sz),
            swapRB=False,
            crop=False,
        )
        self._net.setInput(blob)
        out = self._net.forward()
        if out.ndim == 3:
            out = out[0]
        if out.shape[0] == 56 and out.shape[1] != 56:
            out = out.T
        if out.shape[1] < 56:
            return None

        confs = out[:, 4]
        keep_mask = confs >= self._min_conf
        preds = out[keep_mask]
        if len(preds) == 0:
            return None

        boxes_xywh = []
        scores = []
        for row in preds:
            cx, cy, bw, bh = row[0], row[1], row[2], row[3]
            boxes_xywh.append([float(cx - bw * 0.5), float(cy - bh * 0.5), float(bw), float(bh)])
            scores.append(float(row[4]))

        indices = cv2.dnn.NMSBoxes(boxes_xywh, scores, self._min_conf, 0.45)
        if len(indices) == 0:
            return None

        flat_indices = [int(i[0]) if hasattr(i, "__len__") else int(i) for i in indices]
        img_area = float(max(1, w * h))
        best_row = None
        best_score = -1.0
        for idx in flat_indices:
            row = preds[idx]
            bw_orig = float(row[2]) / scale
            bh_orig = float(row[3]) / scale
            area_ratio = max(0.0, bw_orig * bh_orig) / img_area
            conf = float(row[4])
            score = area_ratio * 0.65 + conf * 0.35
            if score > best_score:
                best_score = score
                best_row = row

        if best_row is None:
            return None

        cx, cy, bw, bh = best_row[0], best_row[1], best_row[2], best_row[3]
        x1 = max(0.0, (float(cx - bw * 0.5) - left) / scale)
        y1 = max(0.0, (float(cy - bh * 0.5) - top) / scale)
        x2 = min(float(w), (float(cx + bw * 0.5) - left) / scale)
        y2 = min(float(h), (float(cy + bh * 0.5) - top) / scale)

        keypoints: List[Keypoint] = []
        for k_idx in range(17):
            base = 5 + k_idx * 3
            kx = (float(best_row[base]) - left) / scale
            ky = (float(best_row[base + 1]) - top) / scale
            kc = float(best_row[base + 2])
            keypoints.append(Keypoint(x=kx, y=ky, confidence=max(0.0, min(1.0, kc))))

        return PoseDetection(
            keypoints=keypoints,
            bbox=(x1, y1, x2, y2),
            confidence=float(best_row[4]),
            image_width=w,
            image_height=h,
            backend_name=self.backend_name,
        )


class TorchVisionPoseDetector(BasePoseDetector):
    """TorchVision KeypointRCNN ResNet50-FPN detector (native COCO-17)."""

    def __init__(self, min_detection_conf: float = 0.60) -> None:
        try:
            import torch
            import torchvision
            from torchvision.models.detection import (
                KeypointRCNN_ResNet50_FPN_Weights,
                keypointrcnn_resnet50_fpn,
            )
        except ImportError as exc:
            raise RuntimeError(
                "Thư viện 'torch' hoặc 'torchvision' chưa được cài đặt."
            ) from exc

        self._torch = torch
        self._device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        weights = KeypointRCNN_ResNet50_FPN_Weights.DEFAULT
        self._model = keypointrcnn_resnet50_fpn(weights=weights)
        self._model.to(self._device)
        self._model.eval()
        self._min_conf = float(min_detection_conf)
        self.backend_name = f"torchvision_kp_{self._device.type}"

    def detect(self, rgb_image: np.ndarray) -> Optional[PoseDetection]:
        h, w = rgb_image.shape[:2]
        if h <= 0 or w <= 0:
            return None

        tensor = (
            self._torch.from_numpy(np.ascontiguousarray(rgb_image))
            .permute(2, 0, 1)
            .float()
            / 255.0
        ).to(self._device)

        with self._torch.no_grad():
            outputs = self._model([tensor])

        if not outputs:
            return None
        out = outputs[0]
        scores = out["scores"].detach().cpu().numpy()
        boxes = out["boxes"].detach().cpu().numpy()
        kps = out["keypoints"].detach().cpu().numpy()
        kp_scores = out.get("keypoints_scores")
        kp_scores_np = kp_scores.detach().cpu().numpy() if kp_scores is not None else None

        img_area = float(max(1, w * h))
        best_idx = -1
        best_rank = -1.0
        for idx, conf in enumerate(scores):
            if float(conf) < self._min_conf:
                continue
            x1, y1, x2, y2 = boxes[idx]
            area_ratio = max(0.0, (x2 - x1) * (y2 - y1)) / img_area
            rank = area_ratio * 0.65 + float(conf) * 0.35
            if rank > best_rank:
                best_rank = rank
                best_idx = idx

        if best_idx < 0:
            return None

        x1, y1, x2, y2 = [float(v) for v in boxes[best_idx]]
        keypoints: List[Keypoint] = []
        for k_idx in range(17):
            kx, ky, vis = kps[best_idx][k_idx]
            if kp_scores_np is not None:
                raw_s = float(kp_scores_np[best_idx][k_idx])
                kc = 1.0 / (1.0 + float(np.exp(-raw_s))) if vis > 0 else 0.0
            else:
                kc = 0.9 if vis > 0 else 0.0
            keypoints.append(Keypoint(x=float(kx), y=float(ky), confidence=kc))

        return PoseDetection(
            keypoints=keypoints,
            bbox=(max(0.0, x1), max(0.0, y1), min(float(w), x2), min(float(h), y2)),
            confidence=float(scores[best_idx]),
            image_width=w,
            image_height=h,
            backend_name=self.backend_name,
        )


def create_pose_detector(
    backend_type: PoseBackendType,
    min_detection_conf: float = 0.35,
    yolo_model_path: str = "yolov8n-pose.pt",
    yolo_onnx_path: str = "models/yolov8n-pose.onnx",
    mediapipe_complexity: int = 1,
    mediapipe_task_path: str = "",
) -> BasePoseDetector:
    """Factory to construct the selected AI pose detector."""
    if backend_type == PoseBackendType.YOLOV8:
        return YOLOv8PoseDetector(
            model_path=yolo_model_path,
            min_detection_conf=min_detection_conf,
        )
    if backend_type == PoseBackendType.YOLOV8_ONNX:
        return YOLOv8OnnxPoseDetector(
            onnx_path=yolo_onnx_path,
            min_detection_conf=min_detection_conf,
        )
    if backend_type == PoseBackendType.TORCHVISION:
        return TorchVisionPoseDetector(
            min_detection_conf=max(0.50, min_detection_conf),
        )
    if backend_type == PoseBackendType.MEDIAPIPE:
        return MediaPipePoseDetector(
            model_complexity=mediapipe_complexity,
            min_detection_conf=min_detection_conf,
            task_model_path=mediapipe_task_path,
        )
    raise ValueError(f"Unsupported backend type: {backend_type}")
