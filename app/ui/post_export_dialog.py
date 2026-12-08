"""Post-Export Arm-Pose Filter & Organizer Dialog."""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Callable, Dict, List, Optional

from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QDialog,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSplitter,
    QVBoxLayout,
)

from app.core.image_processor import load_image_exif_rgb, reserve_unique_dest_path, scan_images_recursive
from app.core.models import ARM_POSE_LABELS, ArmPoseType, ExportedItemRecord
from app.core.pose_detector import create_pose_detector
from app.core.pose_features import detect_arm_pose, compute_yaw_score, compute_body_yaw_and_frontness
from app.ui.widgets import PosePreviewWidget


class PostExportScanWorker(QThread):
    """Background worker scanning an already-exported Output directory to classify arm poses."""

    progress = Signal(int, int)
    finished_scan = Signal(list, str)  # (List[ExportedItemRecord], error_msg)

    def __init__(self, output_dir: str, backend_params: dict, parent=None) -> None:
        super().__init__(parent)
        self.output_dir = output_dir
        self.backend_params = backend_params
        self._stop_requested = False

    def request_stop(self) -> None:
        self._stop_requested = True

    def run(self) -> None:
        try:
            detector = create_pose_detector(
                backend_type=self.backend_params["backend_type"],
                yolo_model_path=self.backend_params.get("yolo_model_path", "yolov8n-pose.pt"),
                yolo_onnx_path=self.backend_params.get("yolo_onnx_path", "models/yolov8n-pose.onnx"),
                mediapipe_complexity=self.backend_params.get("mediapipe_complexity", 1),
            )
        except Exception as exc:
            self.finished_scan.emit([], f"Không khởi tạo được model AI: {exc}")
            return

        records: List[ExportedItemRecord] = []
        try:
            root = Path(self.output_dir)
            files = [
                p for p in scan_images_recursive(root)
                if "_loai_dang_tay" not in p.parts
            ]
            total = len(files)
            for idx, p in enumerate(files, start=1):
                if self._stop_requested:
                    break
                self.progress.emit(idx, total)
                try:
                    _, rgb_arr = load_image_exif_rgb(p)
                    det = detector.detect(rgb_arr)
                except Exception:
                    det = None
                if det is None:
                    arm_code = ArmPoseType.UNKNOWN.value
                    arm_label = ARM_POSE_LABELS[arm_code]
                    yaw = 0.0
                    byaw = 0.0
                    sh_r = 0.6
                else:
                    arm = detect_arm_pose(det)
                    arm_code = arm.arm_pose
                    arm_label = arm.label
                    yaw = compute_yaw_score(det)
                    byaw, sh_r = compute_body_yaw_and_frontness(det)

                rel = p.relative_to(root)
                cat = rel.parts[0] if len(rel.parts) > 1 else "root"
                records.append(
                    ExportedItemRecord(
                        dest_path=str(p),
                        source_path=str(p),
                        category=cat,
                        arm_pose=arm_code,
                        arm_pose_label=arm_label,
                        yaw_score=yaw,
                        body_yaw_score=byaw,
                        shoulder_width_ratio=sh_r,
                    )
                )
        finally:
            detector.close()

        self.finished_scan.emit(records, "")


class PostExportFilterDialog(QDialog):
    """Filter or organize exported images by detected arm posture (khoanh tay, chong hong, ...)."""

    def __init__(
        self,
        output_dir: str,
        records: List[ExportedItemRecord],
        backend_provider: Callable[[], dict],
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Lọc & Phân loại dáng tay sau khi Export (Khoanh tay, Chống hông...)")
        self.resize(960, 640)
        self._output_dir = Path(output_dir)
        self._records = [r for r in records if Path(r.dest_path).is_file()]
        self._backend_provider = backend_provider
        self._worker: Optional[PostExportScanWorker] = None
        self._pose_checks: Dict[str, QCheckBox] = {}
        self._setup_ui()

        if self._records:
            self._populate_from_records()
        else:
            self._rescan_output_folder()

    def _setup_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setSpacing(10)

        top_row = QHBoxLayout()
        top_row.addWidget(QLabel(f"Thư mục Output: <b>{self._output_dir}</b>"), 1)
        self.btn_rescan = QPushButton("🔄 Quét lại thư mục Output bằng AI")
        self.btn_rescan.clicked.connect(self._rescan_output_folder)
        top_row.addWidget(self.btn_rescan)
        layout.addLayout(top_row)

        self.progress_bar = QProgressBar()
        self.progress_bar.setVisible(False)
        layout.addWidget(self.progress_bar)

        splitter = QSplitter(Qt.Orientation.Horizontal)

        # Left: Arm Pose checkboxes + action buttons
        left_group = QGroupBox("Chọn các dáng muốn GIỮ / TÁCH")
        left_v = QVBoxLayout(left_group)

        for code in (
            ArmPoseType.CROSSED_ARMS.value,
            ArmPoseType.HANDS_ON_HIPS.value,
            ArmPoseType.BENT_IN_FRONT.value,
            ArmPoseType.ARMS_DOWN.value,
            ArmPoseType.RAISED_ARMS.value,
            ArmPoseType.UNKNOWN.value,
        ):
            chk = QCheckBox(f"{ARM_POSE_LABELS[code]} (0)")
            chk.setChecked(True)
            chk.toggled.connect(self._refresh_item_list)
            self._pose_checks[code] = chk
            left_v.addWidget(chk)

        sel_row = QHBoxLayout()
        btn_all = QPushButton("Chọn tất cả")
        btn_all.clicked.connect(lambda: self._set_all_checks(True))
        btn_only_crossed = QPushButton("Chỉ Khoanh tay")
        btn_only_crossed.clicked.connect(self._select_only_crossed)
        sel_row.addWidget(btn_all)
        sel_row.addWidget(btn_only_crossed)
        left_v.addLayout(sel_row)

        left_v.addStretch()

        self.btn_keep_selected = QPushButton("✂ Chỉ giữ dáng đã chọn (Chuyển ảnh thừa vào _loai_dang_tay)")
        self.btn_keep_selected.setObjectName("PrimaryButton")
        self.btn_keep_selected.setMinimumHeight(36)
        self.btn_keep_selected.clicked.connect(self._keep_only_selected)

        self.btn_split_folders = QPushButton("📁 Tách ảnh đã chọn vào thư mục con theo dáng tay")
        self.btn_split_folders.setObjectName("SuccessButton")
        self.btn_split_folders.setMinimumHeight(36)
        self.btn_split_folders.clicked.connect(self._split_into_arm_subfolders)

        left_v.addWidget(self.btn_keep_selected)
        left_v.addWidget(self.btn_split_folders)
        splitter.addWidget(left_group)

        # Middle: Matching file list
        mid_group = QGroupBox("Danh sách ảnh thuộc các dáng đang chọn")
        mid_v = QVBoxLayout(mid_group)
        self.item_list = QListWidget()
        self.item_list.currentRowChanged.connect(self._on_item_selected)
        mid_v.addWidget(self.item_list, 1)
        self.summary_label = QLabel("")
        self.summary_label.setObjectName("MutedLabel")
        mid_v.addWidget(self.summary_label)
        splitter.addWidget(mid_group)

        # Right: Preview
        prev_group = QGroupBox("Xem trước ảnh")
        prev_v = QVBoxLayout(prev_group)
        self.preview_widget = PosePreviewWidget("Chọn một ảnh ở giữa để xem trước")
        prev_v.addWidget(self.preview_widget)
        splitter.addWidget(prev_group)

        splitter.setSizes([310, 320, 310])
        layout.addWidget(splitter, 1)

        bottom_row = QHBoxLayout()
        bottom_row.addStretch()
        btn_close = QPushButton("Đóng")
        btn_close.clicked.connect(self.accept)
        bottom_row.addWidget(btn_close)
        layout.addLayout(bottom_row)

    def _set_all_checks(self, checked: bool) -> None:
        for chk in self._pose_checks.values():
            chk.blockSignals(True)
            chk.setChecked(checked)
            chk.blockSignals(False)
        self._refresh_item_list()

    def _select_only_crossed(self) -> None:
        for code, chk in self._pose_checks.items():
            chk.blockSignals(True)
            chk.setChecked(code == ArmPoseType.CROSSED_ARMS.value)
            chk.blockSignals(False)
        self._refresh_item_list()

    def _rescan_output_folder(self) -> None:
        if not self._output_dir.is_dir():
            QMessageBox.warning(self, "Không thấy Output", f"Thư mục không tồn tại:\n{self._output_dir}")
            return
        if self._worker is not None and self._worker.isRunning():
            return
        self.btn_rescan.setEnabled(False)
        self.progress_bar.setVisible(True)
        self.progress_bar.setValue(0)
        self._worker = PostExportScanWorker(
            str(self._output_dir),
            self._backend_provider(),
            self,
        )
        self._worker.progress.connect(
            lambda cur, tot: self.progress_bar.setValue(int(round(cur / max(1, tot) * 100)))
        )
        self._worker.finished_scan.connect(self._on_scan_finished)
        self._worker.start()

    def _on_scan_finished(self, records: list, err: str) -> None:
        self.btn_rescan.setEnabled(True)
        self.progress_bar.setVisible(False)
        if err:
            QMessageBox.warning(self, "Lỗi quét ảnh", err)
            return
        self._records = records
        self._populate_from_records()

    def _populate_from_records(self) -> None:
        counts: Dict[str, int] = {code: 0 for code in self._pose_checks}
        for r in self._records:
            counts[r.arm_pose] = counts.get(r.arm_pose, 0) + 1

        for code, chk in self._pose_checks.items():
            chk.setText(f"{ARM_POSE_LABELS.get(code, code)} ({counts.get(code, 0)})")
        self._refresh_item_list()

    def _selected_codes(self) -> set[str]:
        return {code for code, chk in self._pose_checks.items() if chk.isChecked()}

    def _refresh_item_list(self) -> None:
        selected = self._selected_codes()
        self.item_list.clear()
        self._visible_records: List[ExportedItemRecord] = []

        for r in self._records:
            if r.arm_pose in selected and Path(r.dest_path).is_file():
                self._visible_records.append(r)
                item = QListWidgetItem(
                    f"[{r.category}] {Path(r.dest_path).name}  —  {r.arm_pose_label}"
                )
                self.item_list.addItem(item)

        self.summary_label.setText(
            f"Đang hiển thị {len(self._visible_records)} / {len(self._records)} ảnh đã xuất."
        )
        if self._visible_records:
            self.item_list.setCurrentRow(0)
        else:
            self.preview_widget.clear("Không có ảnh nào khớp các dáng đã tick.")

    def _on_item_selected(self, row: int) -> None:
        if not (0 <= row < len(getattr(self, "_visible_records", []))):
            return
        rec = self._visible_records[row]
        if Path(rec.dest_path).is_file():
            self.preview_widget.set_preview(
                rec.dest_path,
                caption=(
                    f"{rec.category} | {rec.arm_pose_label} | "
                    f"yaw={rec.yaw_score:+.2f} | vai={rec.shoulder_width_ratio:.2f}"
                ),
            )

    def _keep_only_selected(self) -> None:
        selected = self._selected_codes()
        to_move = [
            r for r in self._records
            if r.arm_pose not in selected and Path(r.dest_path).is_file()
        ]
        if not to_move:
            QMessageBox.information(self, "Thông báo", "Không có ảnh nào cần lọc bỏ.")
            return

        reply = QMessageBox.question(
            self,
            "Xác nhận lọc ảnh đã xuất",
            f"Di chuyển {len(to_move)} ảnh không thuộc các dáng đã chọn vào thư mục '_loai_dang_tay'?",
        )
        if reply != QMessageBox.StandardButton.Yes:
            return

        reject_root = self._output_dir / "_loai_dang_tay"
        reserved = set()
        moved = 0
        for r in to_move:
            src = Path(r.dest_path)
            dest = reserve_unique_dest_path(reject_root / r.category, src.name, reserved)
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(src), str(dest))
            r.dest_path = str(dest)
            moved += 1

        self._records = [r for r in self._records if r.arm_pose in selected]
        self._populate_from_records()
        QMessageBox.information(self, "Hoàn tất", f"Đã chuyển {moved} ảnh vào '_loai_dang_tay'.")

    def _split_into_arm_subfolders(self) -> None:
        selected = self._selected_codes()
        targets = [
            r for r in self._records
            if r.arm_pose in selected and Path(r.dest_path).is_file()
        ]
        if not targets:
            QMessageBox.information(self, "Thông báo", "Chưa có ảnh nào được chọn để tách.")
            return

        reserved = set()
        moved = 0
        for r in targets:
            src = Path(r.dest_path)
            dest_dir = self._output_dir / r.category / r.arm_pose
            if src.parent == dest_dir:
                continue
            dest = reserve_unique_dest_path(dest_dir, src.name, reserved)
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(src), str(dest))
            r.dest_path = str(dest)
            moved += 1

        self._refresh_item_list()
        QMessageBox.information(
            self,
            "Hoàn tất",
            f"Đã tách {moved} ảnh vào thư mục con theo từng dáng tay (vd: center/khoanh_tay/).",
        )

    def closeEvent(self, event) -> None:  # noqa: N802
        if self._worker is not None and self._worker.isRunning():
            self._worker.request_stop()
            self._worker.wait(3000)
        super().closeEvent(event)
