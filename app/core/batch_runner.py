"""Multithreaded background batch processor for PySide6."""

from __future__ import annotations

import shutil
import threading
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

from PySide6.QtCore import QThread, Signal

from app.core.config_manager import load_profile
from app.core.image_processor import (
    load_image_exif_rgb,
    reserve_unique_dest_path,
    save_image_output,
    scan_images_recursive,
    smart_crop_and_resize,
)
from app.core.models import (
    ArmPoseType,
    BatchStats,
    ClassifierMode,
    ExportedItemRecord,
    FramingMode,
    PoseBackendType,
    PoseConfigProfile,
    ProcessMode,
    ProcessSettings,
)
from app.core.pose_classifier import (
    ClassificationResult,
    classify_by_config,
    classify_yaw_orientation,
)
from app.core.pose_detector import BasePoseDetector, create_pose_detector
from app.core.pose_features import extract_pose_metrics


class BatchWorkerThread(QThread):
    """Background QThread orchestrating a ThreadPoolExecutor for fast batch processing."""

    progress_updated = Signal(object)   # BatchStats snapshot
    log_message = Signal(str, str)      # (level: INFO|WARN|ERROR|OK, message)
    item_processed = Signal(dict)       # Latest item telemetry for live preview
    finished_batch = Signal(object, bool)  # (BatchStats, was_cancelled)

    def __init__(self, settings: ProcessSettings, parent=None) -> None:
        super().__init__(parent)
        self.settings = settings
        self._cancel_event = threading.Event()
        self._pause_event = threading.Event()
        self._pause_event.set()  # Set = running; cleared = paused
        self._thread_local = threading.local()
        self._detectors_lock = threading.Lock()
        self._created_detectors: List[BasePoseDetector] = []
        self._dest_lock = threading.Lock()
        self._reserved_paths: Set[str] = set()
        self._profile: Optional[PoseConfigProfile] = None
        self._profile_allows_half_body: bool = False
        self.exported_records: List[ExportedItemRecord] = []

    def request_cancel(self) -> None:
        self._cancel_event.set()
        self._pause_event.set()

    def set_paused(self, paused: bool) -> None:
        if paused:
            self._pause_event.clear()
        else:
            self._pause_event.set()

    def _get_detector(self) -> BasePoseDetector:
        det = getattr(self._thread_local, "detector", None)
        if det is None:
            s = self.settings
            det = create_pose_detector(
                backend_type=s.backend_type,
                min_detection_conf=s.min_detection_conf,
                yolo_model_path=s.yolo_model_path,
                yolo_onnx_path=s.yolo_onnx_path,
                mediapipe_complexity=s.mediapipe_model_complexity,
                mediapipe_task_path=s.mediapipe_task_path,
            )
            self._thread_local.detector = det
            with self._detectors_lock:
                self._created_detectors.append(det)
        return det

    def _close_all_detectors(self) -> None:
        with self._detectors_lock:
            for det in self._created_detectors:
                try:
                    det.close()
                except Exception:
                    pass
            self._created_detectors.clear()

    def _process_single(self, img_path: Path) -> Tuple[str, str, Optional[dict]]:
        """Process one image file. Returns (status_code, detail_msg, preview_info)."""
        self._pause_event.wait()
        if self._cancel_event.is_set():
            return ("cancelled", "", None)

        s = self.settings
        detector = self._get_detector()

        try:
            pil_img, rgb_arr = load_image_exif_rgb(img_path)
        except Exception as exc:
            return ("error", f"Lỗi đọc ảnh '{img_path.name}': {exc}", None)

        try:
            det = detector.detect(rgb_arr)
        except Exception as exc:
            return ("error", f"Lỗi AI detect '{img_path.name}': {exc}", None)

        if det is None:
            return ("no_pose", f"Không thấy người: {img_path.name}", None)

        effective_allow_half_body = (
            s.allow_half_body
            or s.framing_mode == FramingMode.HALF_BODY.value
            or self._profile_allows_half_body
        )

        metrics = extract_pose_metrics(
            det,
            min_knee_angle=s.min_knee_angle,
            max_torso_tilt=s.max_torso_tilt,
            min_body_height_ratio=s.min_body_height_ratio,
            allow_occluded_ankles=s.allow_occluded_ankles,
            allow_half_body=effective_allow_half_body,
        )

        if s.filter_standing and not metrics.standing.is_standing:
            return (
                "non_standing",
                f"Loại ({metrics.standing.reason}): {img_path.name}",
                None,
            )

        # Arm posture pre-filter (multi-select or single filter)
        arm_code = metrics.arm_pose.arm_pose
        if s.allowed_arm_poses is not None and arm_code not in s.allowed_arm_poses:
            return (
                "unmatched",
                f"Loại dáng tay ({metrics.arm_pose.label}): {img_path.name}",
                None,
            )
        if s.arm_pose_filter != ArmPoseType.ANY.value and arm_code != s.arm_pose_filter:
            return (
                "unmatched",
                f"Loại dáng tay ({metrics.arm_pose.label} != {s.arm_pose_filter}): {img_path.name}",
                None,
            )

        if s.classifier_mode == ClassifierMode.CUSTOM_CONFIG and self._profile is not None:
            cls_res: ClassificationResult = classify_by_config(
                metrics,
                self._profile,
                match_threshold=s.config_match_threshold,
            )
        else:
            cls_res = classify_yaw_orientation(
                metrics.yaw_score,
                yaw_threshold=s.yaw_threshold,
                invert_left_right=s.invert_left_right,
                body_yaw_score=metrics.body_yaw_score,
                shoulder_width_ratio=metrics.shoulder_width_ratio,
                min_center_shoulder_ratio=s.min_center_shoulder_ratio,
            )

        category = cls_res.category
        if category is None:
            if s.save_unmatched:
                category = "_khac"
            else:
                return (
                    "unmatched",
                    f"Không khớp mẫu ({cls_res.reason}): {img_path.name}",
                    None,
                )

        if s.group_by_arm_pose:
            out_dir = Path(s.output_dir) / category / arm_code
        else:
            out_dir = Path(s.output_dir) / category

        with self._dest_lock:
            dest_path = reserve_unique_dest_path(out_dir, img_path.name, self._reserved_paths)

        # Determine framing (explicit override > learned sample framing > full body)
        crop_framing = s.framing_mode
        target_top_torso: Optional[float] = None
        target_bottom_torso: Optional[float] = None
        if crop_framing == FramingMode.AUTO.value and cls_res.matched_category_config is not None:
            matched_cfg = cls_res.matched_category_config
            crop_framing = matched_cfg.framing_mode
            target_top_torso = matched_cfg.target_top_torso
            target_bottom_torso = matched_cfg.target_bottom_torso

        crop_box: Optional[Tuple[int, int, int, int]] = None
        try:
            if s.process_mode == ProcessMode.SMART_CROP_RESIZE:
                out_img, crop_box = smart_crop_and_resize(
                    pil_img=pil_img,
                    det=det,
                    target_width=s.target_width,
                    target_height=s.target_height,
                    headroom_ratio=s.headroom_ratio,
                    framing_mode=crop_framing,
                    target_top_torso=target_top_torso,
                    target_bottom_torso=target_bottom_torso,
                )
                save_image_output(out_img, dest_path, jpeg_quality=s.jpeg_quality)
            else:
                dest_path.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(img_path, dest_path)
        except Exception as exc:
            return ("error", f"Lỗi lưu ảnh '{img_path.name}': {exc}", None)

        record = ExportedItemRecord(
            dest_path=str(dest_path),
            source_path=str(img_path),
            category=category,
            arm_pose=arm_code,
            arm_pose_label=metrics.arm_pose.label,
            yaw_score=metrics.yaw_score,
            body_yaw_score=metrics.body_yaw_score,
            shoulder_width_ratio=metrics.shoulder_width_ratio,
        )
        preview_info = {
            "source_path": str(img_path),
            "dest_path": str(dest_path),
            "category": category,
            "confidence": cls_res.confidence,
            "yaw": metrics.yaw_score,
            "body_yaw": metrics.body_yaw_score,
            "sh_ratio": metrics.shoulder_width_ratio,
            "arm_pose": arm_code,
            "arm_pose_label": metrics.arm_pose.label,
            "standing": metrics.standing.is_standing,
            "crop_box": crop_box,
            "detection": det,
            "record": record,
        }
        return (
            f"matched:{category}",
            f"[{category} | {metrics.arm_pose.label}] {img_path.name} ({cls_res.reason})",
            preview_info,
        )

    def run(self) -> None:
        s = self.settings
        stats = BatchStats()

        # Pre-populate default category counters when applicable
        if s.classifier_mode == ClassifierMode.CUSTOM_CONFIG:
            if not s.config_profile_path or not Path(s.config_profile_path).is_file():
                self.log_message.emit("ERROR", "Chưa chọn file Config (.json) hợp lệ.")
                self.finished_batch.emit(stats, False)
                return
            try:
                self._profile = load_profile(s.config_profile_path)
                self._profile_allows_half_body = any(
                    c.enabled
                    and (
                        c.framing_mode == FramingMode.HALF_BODY.value
                        or (c.target_bottom_torso is not None and c.target_bottom_torso <= 1.75)
                    )
                    for c in self._profile.categories
                )
                for cat in self._profile.categories:
                    if cat.enabled:
                        stats.category_counts[cat.name] = 0
                if s.save_unmatched:
                    stats.category_counts["_khac"] = 0
                self.log_message.emit(
                    "INFO",
                    f"Đã nạp Config '{self._profile.profile_name}' ({len(stats.category_counts)} mục).",
                )
            except Exception as exc:
                self.log_message.emit("ERROR", f"Lỗi đọc Config JSON: {exc}")
                self.finished_batch.emit(stats, False)
                return
        else:
            stats.category_counts = {"pose_trai": 0, "center": 0, "pose_phai": 0}

        # Validate AI backend upfront before spawning pool
        try:
            test_det = self._get_detector()
            self.log_message.emit("INFO", f"Khởi tạo model AI thành công: {test_det.backend_name}")
        except Exception as exc:
            self.log_message.emit("ERROR", f"Không thể khởi tạo model AI: {exc}")
            self.finished_batch.emit(stats, False)
            return

        files = scan_images_recursive(s.input_dir)
        stats.total_files = len(files)
        self.progress_updated.emit(self._snapshot_stats(stats))

        if not files:
            self.log_message.emit("WARN", f"Không tìm thấy ảnh hợp lệ trong: {s.input_dir}")
            self._close_all_detectors()
            self.finished_batch.emit(stats, False)
            return

        self.log_message.emit("INFO", f"Tìm thấy {len(files)} ảnh. Bắt đầu xử lý đa luồng...")
        Path(s.output_dir).mkdir(parents=True, exist_ok=True)

        # For YOLO, cap default parallel workers gently to avoid excessive model copies in RAM
        worker_count = max(1, int(s.max_workers))
        if s.backend_type == PoseBackendType.YOLOV8 and worker_count > 2:
            worker_count = 2
            self.log_message.emit(
                "INFO",
                "YOLOv8-Pose chạy tối ưu với 2 luồng song song để tiết kiệm RAM/VRAM.",
            )

        was_cancelled = False
        try:
            with ThreadPoolExecutor(max_workers=worker_count) as executor:
                pending: Set[Future] = set()
                file_iter = iter(files)
                max_queue = worker_count * 3

                # Prime initial queue
                for _ in range(min(max_queue, len(files))):
                    try:
                        p = next(file_iter)
                    except StopIteration:
                        break
                    pending.add(executor.submit(self._process_single, p))

                while pending:
                    if self._cancel_event.is_set():
                        was_cancelled = True
                        for fut in pending:
                            fut.cancel()
                        break

                    done, pending = wait(pending, timeout=0.2, return_when=FIRST_COMPLETED)
                    for fut in done:
                        try:
                            status, msg, preview = fut.result()
                        except Exception as exc:
                            status, msg, preview = ("error", f"Lỗi luồng xử lý: {exc}", None)

                        if status == "cancelled":
                            continue

                        stats.processed_files += 1
                        if status.startswith("matched:"):
                            cat = status.split(":", 1)[1]
                            stats.matched_files += 1
                            stats.category_counts[cat] = stats.category_counts.get(cat, 0) + 1
                            if preview is not None:
                                rec = preview.get("record")
                                if rec is not None:
                                    self.exported_records.append(rec)
                                    stats.arm_pose_counts[rec.arm_pose] = (
                                        stats.arm_pose_counts.get(rec.arm_pose, 0) + 1
                                    )
                                self.item_processed.emit(preview)
                            self.log_message.emit("OK", msg)
                        elif status == "non_standing":
                            stats.rejected_non_standing += 1
                            self.log_message.emit("WARN", msg)
                        elif status == "no_pose":
                            stats.rejected_no_pose += 1
                            self.log_message.emit("WARN", msg)
                        elif status == "unmatched":
                            stats.rejected_unmatched += 1
                            self.log_message.emit("WARN", msg)
                        else:
                            stats.error_files += 1
                            self.log_message.emit("ERROR", msg)

                        self.progress_updated.emit(self._snapshot_stats(stats))

                        # Feed next file into executor
                        if not self._cancel_event.is_set():
                            try:
                                next_p = next(file_iter)
                                pending.add(executor.submit(self._process_single, next_p))
                            except StopIteration:
                                pass
        finally:
            self._close_all_detectors()

        self.progress_updated.emit(self._snapshot_stats(stats))
        self.finished_batch.emit(stats, was_cancelled)

    @staticmethod
    def _snapshot_stats(stats: BatchStats) -> BatchStats:
        return BatchStats(
            total_files=stats.total_files,
            processed_files=stats.processed_files,
            matched_files=stats.matched_files,
            rejected_non_standing=stats.rejected_non_standing,
            rejected_no_pose=stats.rejected_no_pose,
            rejected_unmatched=stats.rejected_unmatched,
            error_files=stats.error_files,
            category_counts=dict(stats.category_counts),
            arm_pose_counts=dict(stats.arm_pose_counts),
        )
