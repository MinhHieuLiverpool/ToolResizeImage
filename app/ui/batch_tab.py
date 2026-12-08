"""Batch Processing Tab (Tab 1) for ToolResizeImage."""

from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Callable, Dict, List, Optional

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QTextCursor
from PySide6.QtWidgets import (
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QRadioButton,
    QScrollArea,
    QSlider,
    QSpinBox,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from app.core.batch_runner import BatchWorkerThread
from app.core.config_manager import CONFIGS_DIR, list_saved_configs
from app.core.models import (
    ARM_POSE_LABELS,
    ArmPoseType,
    BatchStats,
    ClassifierMode,
    ExportedItemRecord,
    FramingMode,
    PoseBackendType,
    ProcessMode,
    ProcessSettings,
)
from app.core.pose_detector import check_backend_availability
from app.ui.post_export_dialog import PostExportFilterDialog
from app.ui.widgets import PosePreviewWidget, StatCard


class BatchProcessingTab(QWidget):
    """Main tab for configuring and executing multithreaded pose filtering & resizing."""

    backend_changed = Signal(str)

    def __init__(
        self,
        install_deps_callback: Optional[Callable[[bool], None]] = None,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self._install_deps_callback = install_deps_callback
        self._worker: Optional[BatchWorkerThread] = None
        self._is_paused: bool = False
        self._exported_records: List[ExportedItemRecord] = []
        self._arm_pose_checks: Dict[str, QCheckBox] = {}
        self._backend_status = check_backend_availability()
        self._setup_ui()
        self.refresh_config_list()
        self._update_backend_ui()
        self._update_ratio_label()

    def _setup_ui(self) -> None:
        root_layout = QHBoxLayout(self)
        root_layout.setContentsMargins(10, 10, 10, 10)
        root_layout.setSpacing(10)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        root_layout.addWidget(splitter)

        # ---- LEFT: Configuration Panel inside ScrollArea ----
        left_scroll = QScrollArea()
        left_scroll.setWidgetResizable(True)
        left_scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        left_container = QWidget()
        left_layout = QVBoxLayout(left_container)
        left_layout.setContentsMargins(2, 2, 8, 2)
        left_layout.setSpacing(10)

        # 1. Input / Output Folders
        io_group = QGroupBox("1. Thư mục Đầu vào & Đầu ra")
        io_grid = QGridLayout(io_group)
        io_grid.setSpacing(8)

        self.input_edit = QLineEdit()
        self.input_edit.setPlaceholderText("Chọn thư mục ảnh nguồn (quét đệ quy thư mục con)...")
        btn_input = QPushButton("Chọn Input...")
        btn_input.clicked.connect(self._choose_input_dir)

        self.output_edit = QLineEdit()
        self.output_edit.setPlaceholderText("Chọn thư mục xuất kết quả...")
        btn_output = QPushButton("Chọn Output...")
        btn_output.clicked.connect(self._choose_output_dir)

        io_grid.addWidget(QLabel("Input Folder:"), 0, 0)
        io_grid.addWidget(self.input_edit, 0, 1)
        io_grid.addWidget(btn_input, 0, 2)
        io_grid.addWidget(QLabel("Output Folder:"), 1, 0)
        io_grid.addWidget(self.output_edit, 1, 1)
        io_grid.addWidget(btn_output, 1, 2)

        ext_note = QLabel("Hỗ trợ định dạng: .jpg, .jpeg, .png, .webp (quét toàn bộ thư mục con)")
        ext_note.setObjectName("MutedLabel")
        io_grid.addWidget(ext_note, 2, 0, 1, 3)
        left_layout.addWidget(io_group)

        # 2. Output Size & Processing Mode
        size_group = QGroupBox("2. Kích thước & Chế độ xử lý")
        size_layout = QVBoxLayout(size_group)
        size_layout.setSpacing(8)

        dim_row = QHBoxLayout()
        self.width_spin = QSpinBox()
        self.width_spin.setRange(64, 10000)
        self.width_spin.setValue(1200)
        self.width_spin.valueChanged.connect(self._update_ratio_label)

        self.height_spin = QSpinBox()
        self.height_spin.setRange(64, 10000)
        self.height_spin.setValue(1600)
        self.height_spin.valueChanged.connect(self._update_ratio_label)

        self.ratio_label = QLabel("Tỉ lệ: 3:4")
        self.ratio_label.setObjectName("StatusBadgeOk")

        dim_row.addWidget(QLabel("Rộng:"))
        dim_row.addWidget(self.width_spin)
        dim_row.addWidget(QLabel("× Cao:"))
        dim_row.addWidget(self.height_spin)
        dim_row.addWidget(self.ratio_label)
        dim_row.addStretch()
        size_layout.addLayout(dim_row)

        preset_row = QHBoxLayout()
        preset_row.addWidget(QLabel("Nhanh:"))
        for label, pw, ph in (
            ("3:4 (1200×1600)", 1200, 1600),
            ("2:3 (1200×1800)", 1200, 1800),
            ("4:5 (1080×1350)", 1080, 1350),
            ("1:1 (1080×1080)", 1080, 1080),
        ):
            pbtn = QPushButton(label)
            pbtn.setStyleSheet("padding: 4px 8px; font-size: 11px;")
            pbtn.clicked.connect(lambda _=False, w=pw, h=ph: self._apply_size_preset(w, h))
            preset_row.addWidget(pbtn)
        preset_row.addStretch()
        size_layout.addLayout(preset_row)

        self.mode_group = QButtonGroup(self)
        self.radio_smart_crop = QRadioButton("Smart Crop theo người + Resize (LANCZOS)")
        self.radio_smart_crop.setChecked(True)
        self.radio_copy_only = QRadioButton("Chỉ lọc & copy giữ nguyên gốc")
        self.mode_group.addButton(self.radio_smart_crop)
        self.mode_group.addButton(self.radio_copy_only)
        size_layout.addWidget(self.radio_smart_crop)
        size_layout.addWidget(self.radio_copy_only)

        headroom_row = QHBoxLayout()
        headroom_row.addWidget(QLabel("Khoảng thở đỉnh đầu:"))
        self.headroom_slider = QSlider(Qt.Orientation.Horizontal)
        self.headroom_slider.setRange(0, 25)
        self.headroom_slider.setValue(10)
        self.headroom_val_label = QLabel("10%")
        self.headroom_slider.valueChanged.connect(
            lambda v: self.headroom_val_label.setText(f"{v}%")
        )
        headroom_row.addWidget(self.headroom_slider)
        headroom_row.addWidget(self.headroom_val_label)
        size_layout.addLayout(headroom_row)

        self.radio_smart_crop.toggled.connect(
            lambda checked: (
                self.headroom_slider.setEnabled(checked),
                self.framing_combo.setEnabled(checked),
            )
        )

        framing_row = QHBoxLayout()
        framing_row.addWidget(QLabel("Khung Smart Crop:"))
        self.framing_combo = QComboBox()
        self.framing_combo.addItem("Tự động (theo Config mẫu / Toàn thân)", FramingMode.AUTO.value)
        self.framing_combo.addItem("Toàn thân (Full body)", FramingMode.FULL_BODY.value)
        self.framing_combo.addItem("Nửa thân (Half body - ngang eo/hông)", FramingMode.HALF_BODY.value)
        self.framing_combo.addItem("3/4 thân (Ngang đầu gối)", FramingMode.THREE_QUARTER.value)
        framing_row.addWidget(self.framing_combo, 1)
        size_layout.addLayout(framing_row)
        left_layout.addWidget(size_group)

        # 3. AI Model & Standing Filter
        ai_group = QGroupBox("3. AI Pose & Lọc dáng đứng (Standing)")
        ai_layout = QVBoxLayout(ai_group)
        ai_layout.setSpacing(8)

        backend_row = QHBoxLayout()
        backend_row.addWidget(QLabel("Model AI:"))
        self.backend_combo = QComboBox()
        self.backend_combo.addItem("MediaPipe Pose", PoseBackendType.MEDIAPIPE.value)
        self.backend_combo.addItem("YOLOv8-Pose (Ultralytics .pt)", PoseBackendType.YOLOV8.value)
        self.backend_combo.addItem("YOLOv8-Pose (OpenCV ONNX .onnx)", PoseBackendType.YOLOV8_ONNX.value)
        self.backend_combo.addItem("TorchVision KeypointRCNN", PoseBackendType.TORCHVISION.value)
        self.backend_combo.currentIndexChanged.connect(self._on_backend_changed)
        backend_row.addWidget(self.backend_combo, 1)

        self.backend_status_label = QLabel()
        backend_row.addWidget(self.backend_status_label)

        self.btn_quick_install = QPushButton("⬇ Cài ngay")
        self.btn_quick_install.setObjectName("PrimaryButton")
        self.btn_quick_install.setStyleSheet("padding: 4px 10px; font-size: 11px;")
        self.btn_quick_install.clicked.connect(self._on_quick_install_clicked)
        backend_row.addWidget(self.btn_quick_install)

        ai_layout.addLayout(backend_row)

        # Model-specific options
        self.mp_opts_widget = QWidget()
        mp_row = QHBoxLayout(self.mp_opts_widget)
        mp_row.setContentsMargins(0, 0, 0, 0)
        mp_row.addWidget(QLabel("Độ chính xác MediaPipe:"))
        self.mp_complexity_combo = QComboBox()
        self.mp_complexity_combo.addItem("0 - Lite (Nhanh nhất)", 0)
        self.mp_complexity_combo.addItem("1 - Full (Cân bằng)", 1)
        self.mp_complexity_combo.addItem("2 - Heavy (Chính xác cao)", 2)
        self.mp_complexity_combo.setCurrentIndex(1)
        mp_row.addWidget(self.mp_complexity_combo, 1)
        ai_layout.addWidget(self.mp_opts_widget)

        self.yolo_opts_widget = QWidget()
        yolo_row = QHBoxLayout(self.yolo_opts_widget)
        yolo_row.setContentsMargins(0, 0, 0, 0)
        yolo_row.addWidget(QLabel("File model YOLO:"))
        self.yolo_path_edit = QLineEdit("yolov8n-pose.pt")
        btn_yolo = QPushButton("Chọn .pt/.onnx")
        btn_yolo.clicked.connect(self._choose_yolo_model)
        yolo_row.addWidget(self.yolo_path_edit, 1)
        yolo_row.addWidget(btn_yolo)
        ai_layout.addWidget(self.yolo_opts_widget)

        self.onnx_opts_widget = QWidget()
        onnx_row = QHBoxLayout(self.onnx_opts_widget)
        onnx_row.setContentsMargins(0, 0, 0, 0)
        onnx_row.addWidget(QLabel("File model ONNX:"))
        self.onnx_path_edit = QLineEdit("models/yolov8n-pose.onnx")
        btn_onnx = QPushButton("Chọn .onnx")
        btn_onnx.clicked.connect(self._choose_onnx_model)
        onnx_row.addWidget(self.onnx_path_edit, 1)
        onnx_row.addWidget(btn_onnx)
        ai_layout.addWidget(self.onnx_opts_widget)

        self.chk_standing = QCheckBox(
            "Lọc dáng đứng (Standing: kiểm tra vai → hông → gối → mắt cá & góc duỗi gối)"
        )
        self.chk_standing.setChecked(True)
        ai_layout.addWidget(self.chk_standing)

        self.chk_allow_no_ankles = QCheckBox(
            "Cho phép che mắt cá chân (váy dài hoặc crop ngang bắp chân)"
        )
        self.chk_allow_no_ankles.setChecked(False)
        ai_layout.addWidget(self.chk_allow_no_ankles)

        self.chk_allow_half_body = QCheckBox(
            "Cho phép ảnh nửa thân (từ hông/eo trở lên, không cần thấy gối/mắt cá)"
        )
        self.chk_allow_half_body.setChecked(True)
        ai_layout.addWidget(self.chk_allow_half_body)

        stand_params_row = QHBoxLayout()
        stand_params_row.addWidget(QLabel("Góc gối tối thiểu (°):"))
        self.knee_angle_spin = QSpinBox()
        self.knee_angle_spin.setRange(110, 170)
        self.knee_angle_spin.setValue(142)

        stand_params_row.addWidget(self.knee_angle_spin)
        stand_params_row.addWidget(QLabel("Nghiêng thân tối đa (°):"))
        self.torso_tilt_spin = QSpinBox()
        self.torso_tilt_spin.setRange(10, 45)
        self.torso_tilt_spin.setValue(28)
        stand_params_row.addWidget(self.torso_tilt_spin)
        ai_layout.addLayout(stand_params_row)

        workers_row = QHBoxLayout()
        workers_row.addWidget(QLabel("Số luồng xử lý (Threads):"))
        self.workers_spin = QSpinBox()
        self.workers_spin.setRange(1, 8)
        self.workers_spin.setValue(4)
        workers_row.addWidget(self.workers_spin)
        workers_row.addStretch()
        ai_layout.addLayout(workers_row)

        left_layout.addWidget(ai_group)

        # 4. Pose Classification / Custom Config Mode
        cls_group = QGroupBox("4. Phân loại hướng Pose & Config Ảnh mẫu")
        cls_layout = QVBoxLayout(cls_group)
        cls_layout.setSpacing(8)

        self.cls_btn_group = QButtonGroup(self)
        self.radio_yaw_mode = QRadioButton(
            "Tự động 3 hướng (pose_trai / center / pose_phai theo Yaw)"
        )
        self.radio_yaw_mode.setChecked(True)
        self.radio_config_mode = QRadioButton(
            "Tracking & nhận diện theo Config Ảnh mẫu (.json)"
        )
        self.cls_btn_group.addButton(self.radio_yaw_mode)
        self.cls_btn_group.addButton(self.radio_config_mode)

        cls_layout.addWidget(self.radio_yaw_mode)

        # Yaw controls
        self.yaw_panel = QWidget()
        yaw_v = QVBoxLayout(self.yaw_panel)
        yaw_v.setContentsMargins(18, 2, 0, 4)
        yaw_slider_row = QHBoxLayout()
        yaw_slider_row.addWidget(QLabel("Ngưỡng nhạy Yaw:"))
        self.yaw_slider = QSlider(Qt.Orientation.Horizontal)
        self.yaw_slider.setRange(5, 55)
        self.yaw_slider.setValue(18)
        self.yaw_val_label = QLabel("0.18")
        self.yaw_slider.valueChanged.connect(
            lambda v: self.yaw_val_label.setText(f"{v / 100.0:.2f}")
        )
        yaw_slider_row.addWidget(self.yaw_slider)
        yaw_slider_row.addWidget(self.yaw_val_label)
        yaw_v.addLayout(yaw_slider_row)

        self.chk_invert_lr = QCheckBox("Đảo hướng Trái/Phải (theo góc nhìn nhân vật)")
        yaw_v.addWidget(self.chk_invert_lr)

        center_sh_row = QHBoxLayout()
        center_sh_row.addWidget(QLabel("Độ thẳng vai tối thiểu cho Center:"))
        self.center_sh_spin = QDoubleSpinBox()
        self.center_sh_spin.setRange(0.35, 0.72)
        self.center_sh_spin.setSingleStep(0.02)
        self.center_sh_spin.setValue(0.54)
        self.center_sh_spin.setToolTip(
            "Tăng lên (vd 0.56-0.60) để loại bỏ người thân hơi nghiêng khỏi thư mục center"
        )
        center_sh_row.addWidget(self.center_sh_spin)
        center_sh_row.addStretch()
        yaw_v.addLayout(center_sh_row)
        cls_layout.addWidget(self.yaw_panel)

        cls_layout.addWidget(self.radio_config_mode)

        # Custom Config controls
        self.cfg_panel = QWidget()
        cfg_v = QVBoxLayout(self.cfg_panel)
        cfg_v.setContentsMargins(18, 2, 0, 2)
        cfg_row = QHBoxLayout()
        self.config_combo = QComboBox()
        btn_cfg_browse = QPushButton("Chọn .json...")
        btn_cfg_browse.clicked.connect(self._browse_config_file)
        btn_cfg_refresh = QPushButton("Làm mới")
        btn_cfg_refresh.clicked.connect(self.refresh_config_list)
        cfg_row.addWidget(self.config_combo, 1)
        cfg_row.addWidget(btn_cfg_browse)
        cfg_row.addWidget(btn_cfg_refresh)
        cfg_v.addLayout(cfg_row)

        cfg_thresh_row = QHBoxLayout()
        cfg_thresh_row.addWidget(QLabel("Ngưỡng khớp Config:"))
        self.cfg_match_spin = QDoubleSpinBox()
        self.cfg_match_spin.setRange(0.30, 0.95)
        self.cfg_match_spin.setSingleStep(0.02)
        self.cfg_match_spin.setValue(0.72)
        cfg_thresh_row.addWidget(self.cfg_match_spin)

        self.chk_save_unmatched = QCheckBox("Lưu ảnh không khớp vào '_khac'")
        cfg_thresh_row.addWidget(self.chk_save_unmatched)
        cfg_thresh_row.addStretch()
        cfg_v.addLayout(cfg_thresh_row)
        cls_layout.addWidget(self.cfg_panel)

        self.radio_yaw_mode.toggled.connect(self._toggle_classifier_panels)
        self._toggle_classifier_panels()
        left_layout.addWidget(cls_group)

        # 5. Arm Posture Filter (Khoanh tay, Chong hong, Tha tay...)
        arm_group = QGroupBox("5. Lọc theo dáng tay (Khoanh tay, Chống hông...)")
        arm_layout = QVBoxLayout(arm_group)
        arm_layout.setSpacing(6)

        arm_grid = QGridLayout()
        arm_codes = (
            ArmPoseType.CROSSED_ARMS.value,
            ArmPoseType.HANDS_ON_HIPS.value,
            ArmPoseType.BENT_IN_FRONT.value,
            ArmPoseType.ARMS_DOWN.value,
            ArmPoseType.RAISED_ARMS.value,
            ArmPoseType.UNKNOWN.value,
        )
        for idx, code in enumerate(arm_codes):
            chk = QCheckBox(ARM_POSE_LABELS[code])
            chk.setChecked(True)
            self._arm_pose_checks[code] = chk
            arm_grid.addWidget(chk, idx // 2, idx % 2)
        arm_layout.addLayout(arm_grid)

        self.chk_group_by_arm = QCheckBox(
            "Tạo thư mục con theo dáng tay (vd: center/khoanh_tay/)"
        )
        self.chk_group_by_arm.setChecked(False)
        arm_layout.addWidget(self.chk_group_by_arm)
        left_layout.addWidget(arm_group)

        left_layout.addStretch()

        left_scroll.setWidget(left_container)
        splitter.addWidget(left_scroll)

        # ---- RIGHT: Execution, Progress, Stats, Live Preview & Logs ----
        right_panel = QWidget()
        right_layout = QVBoxLayout(right_panel)
        right_layout.setContentsMargins(4, 2, 2, 2)
        right_layout.setSpacing(10)

        # Action Bar
        action_row = QHBoxLayout()
        self.btn_start = QPushButton("▶ Bắt đầu xử lý")
        self.btn_start.setObjectName("PrimaryButton")
        self.btn_start.setMinimumHeight(38)
        self.btn_start.clicked.connect(self.start_batch)

        self.btn_pause = QPushButton("⏸ Tạm dừng")
        self.btn_pause.setMinimumHeight(38)
        self.btn_pause.setEnabled(False)
        self.btn_pause.clicked.connect(self.toggle_pause)

        self.btn_stop = QPushButton("⏹ Dừng")
        self.btn_stop.setObjectName("DangerButton")
        self.btn_stop.setMinimumHeight(38)
        self.btn_stop.setEnabled(False)
        self.btn_stop.clicked.connect(self.stop_batch)

        self.btn_open_output = QPushButton("📂 Mở thư mục kết quả")
        self.btn_open_output.setObjectName("SuccessButton")
        self.btn_open_output.setMinimumHeight(38)
        self.btn_open_output.setEnabled(False)
        self.btn_open_output.clicked.connect(self.open_output_folder)

        self.btn_post_filter = QPushButton("🎯 Lọc dáng tay đã xuất")
        self.btn_post_filter.setMinimumHeight(38)
        self.btn_post_filter.setEnabled(False)
        self.btn_post_filter.clicked.connect(self.open_post_export_filter)

        action_row.addWidget(self.btn_start, 2)
        action_row.addWidget(self.btn_pause, 1)
        action_row.addWidget(self.btn_stop, 1)
        action_row.addWidget(self.btn_open_output, 2)
        action_row.addWidget(self.btn_post_filter, 2)
        right_layout.addLayout(action_row)

        # Progress bar
        prog_group = QGroupBox("Tiến trình & Thống kê")
        prog_layout = QVBoxLayout(prog_group)
        prog_layout.setSpacing(8)

        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_status_label = QLabel("Sẵn sàng. Hãy chọn thư mục Input / Output.")
        self.progress_status_label.setObjectName("MutedLabel")

        prog_layout.addWidget(self.progress_bar)
        prog_layout.addWidget(self.progress_status_label)

        cards_row = QHBoxLayout()
        self.card_scanned = StatCard("ĐÃ QUÉT", "0", "#E6ECF5")
        self.card_left = StatCard("pose_trai", "0", "#5EB1FF")
        self.card_center = StatCard("center", "0", "#4CE39A")
        self.card_right = StatCard("pose_phai", "0", "#FFB84D")
        self.card_rejected = StatCard("LOẠI / LỖI", "0", "#FF7878")
        for c in (
            self.card_scanned,
            self.card_left,
            self.card_center,
            self.card_right,
            self.card_rejected,
        ):
            cards_row.addWidget(c)
        prog_layout.addLayout(cards_row)

        self.custom_counts_label = QLabel("")
        self.custom_counts_label.setObjectName("MutedLabel")
        self.custom_counts_label.setWordWrap(True)
        self.custom_counts_label.hide()
        prog_layout.addWidget(self.custom_counts_label)

        right_layout.addWidget(prog_group)

        # Live Preview + Log Splitter
        bottom_split = QSplitter(Qt.Orientation.Vertical)

        preview_group = QGroupBox("Xem trước kết quả gần nhất (Skeleton + Smart Crop)")
        pv_layout = QVBoxLayout(preview_group)
        self.preview_widget = PosePreviewWidget(
            "Ảnh khớp dáng mới nhất sẽ hiển thị tại đây trong lúc chạy..."
        )
        pv_layout.addWidget(self.preview_widget)
        bottom_split.addWidget(preview_group)

        log_group = QGroupBox("Nhật ký xử lý & Lỗi")
        log_layout = QVBoxLayout(log_group)
        log_hdr = QHBoxLayout()
        log_hdr.addStretch()
        btn_clear_log = QPushButton("Xóa log")
        btn_clear_log.setStyleSheet("padding: 3px 10px; font-size: 11px;")
        btn_clear_log.clicked.connect(lambda: self.log_text.clear())
        log_hdr.addWidget(btn_clear_log)
        log_layout.addLayout(log_hdr)

        self.log_text = QPlainTextEdit()
        self.log_text.setReadOnly(True)
        self.log_text.setMaximumBlockCount(3000)
        log_layout.addWidget(self.log_text)
        bottom_split.addWidget(log_group)

        bottom_split.setSizes([280, 220])
        right_layout.addWidget(bottom_split, 1)

        splitter.addWidget(right_panel)
        splitter.setSizes([470, 610])

    # ---- UI Helpers ----

    def _choose_input_dir(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Chọn thư mục ảnh nguồn (Input)")
        if folder:
            self.input_edit.setText(folder)

    def _choose_output_dir(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Chọn thư mục xuất kết quả (Output)")
        if folder:
            self.output_edit.setText(folder)
            if Path(folder).is_dir():
                self.btn_open_output.setEnabled(True)
                self.btn_post_filter.setEnabled(True)

    def _choose_yolo_model(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Chọn file model YOLOv8/YOLO11 Pose",
            "",
            "Model Files (*.pt *.onnx);;All Files (*)",
        )
        if path:
            self.yolo_path_edit.setText(path)

    def _choose_onnx_model(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Chọn file model YOLOv8-Pose ONNX (.onnx)",
            "",
            "ONNX Model (*.onnx);;All Files (*)",
        )
        if path:
            self.onnx_path_edit.setText(path)

    def _apply_size_preset(self, w: int, h: int) -> None:
        self.width_spin.setValue(w)
        self.height_spin.setValue(h)

    def _update_ratio_label(self) -> None:
        w = max(1, self.width_spin.value())
        h = max(1, self.height_spin.value())
        g = math.gcd(w, h)
        rw, rh = w // g, h // g
        if rw > 20 or rh > 20:
            self.ratio_label.setText(f"Tỉ lệ: {w / h:.2f}")
        else:
            self.ratio_label.setText(f"Tỉ lệ: {rw}:{rh}")

    def _on_backend_changed(self) -> None:
        self._update_backend_ui()
        self.backend_changed.emit(self.backend_combo.currentData())

    def refresh_backend_status(self) -> None:
        self._backend_status = check_backend_availability()
        self._update_backend_ui()

    def _on_quick_install_clicked(self) -> None:
        if self._install_deps_callback is not None:
            self._install_deps_callback(True)

    def _update_backend_ui(self) -> None:
        backend_val = self.backend_combo.currentData()
        self.mp_opts_widget.setVisible(backend_val == PoseBackendType.MEDIAPIPE.value)
        self.yolo_opts_widget.setVisible(backend_val == PoseBackendType.YOLOV8.value)
        self.onnx_opts_widget.setVisible(backend_val == PoseBackendType.YOLOV8_ONNX.value)

        ok, msg = self._backend_status.get(backend_val, (False, "Không rõ"))
        self.backend_status_label.setText(msg)
        self.backend_status_label.setObjectName("StatusBadgeOk" if ok else "StatusBadgeWarn")
        self.backend_status_label.style().unpolish(self.backend_status_label)
        self.backend_status_label.style().polish(self.backend_status_label)
        self.btn_quick_install.setVisible(not ok and self._install_deps_callback is not None)

    def _toggle_classifier_panels(self) -> None:
        use_yaw = self.radio_yaw_mode.isChecked()
        self.yaw_panel.setEnabled(use_yaw)
        self.cfg_panel.setEnabled(not use_yaw)

    def refresh_config_list(self, select_path: Optional[str] = None) -> None:
        current = select_path or self.config_combo.currentData()
        self.config_combo.clear()
        configs = list_saved_configs(CONFIGS_DIR)
        for p in configs:
            self.config_combo.addItem(p.name, str(p.resolve()))

        if current:
            resolved = str(Path(current).resolve())
            idx = self.config_combo.findData(resolved)
            if idx < 0:
                self.config_combo.addItem(Path(resolved).name, resolved)
                idx = self.config_combo.findData(resolved)
            if idx >= 0:
                self.config_combo.setCurrentIndex(idx)

    def select_custom_config(self, config_path: str) -> None:
        self.radio_config_mode.setChecked(True)
        self.refresh_config_list(select_path=config_path)

    def _browse_config_file(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Chọn file Pose Config (.json)",
            str(CONFIGS_DIR.resolve()),
            "JSON Config (*.json)",
        )
        if path:
            self.refresh_config_list(select_path=path)

    def get_current_backend_params(self) -> dict:
        return {
            "backend_type": PoseBackendType(self.backend_combo.currentData()),
            "yolo_model_path": self.yolo_path_edit.text().strip() or "yolov8n-pose.pt",
            "yolo_onnx_path": self.onnx_path_edit.text().strip() or "models/yolov8n-pose.onnx",
            "mediapipe_complexity": int(self.mp_complexity_combo.currentData()),
        }

    # ---- Batch Execution ----

    def _build_settings(self) -> ProcessSettings:
        backend_type = PoseBackendType(self.backend_combo.currentData())
        proc_mode = (
            ProcessMode.SMART_CROP_RESIZE
            if self.radio_smart_crop.isChecked()
            else ProcessMode.FILTER_COPY_ORIGINAL
        )
        cls_mode = (
            ClassifierMode.CUSTOM_CONFIG
            if self.radio_config_mode.isChecked()
            else ClassifierMode.YAW_HEURISTIC
        )
        cfg_path = self.config_combo.currentData() or ""

        allowed_arms = [
            code for code, chk in self._arm_pose_checks.items() if chk.isChecked()
        ]
        if len(allowed_arms) == len(self._arm_pose_checks):
            allowed_arms_opt = None
        else:
            allowed_arms_opt = allowed_arms

        return ProcessSettings(
            input_dir=self.input_edit.text().strip(),
            output_dir=self.output_edit.text().strip(),
            target_width=self.width_spin.value(),
            target_height=self.height_spin.value(),
            process_mode=proc_mode,
            classifier_mode=cls_mode,
            backend_type=backend_type,
            yolo_model_path=self.yolo_path_edit.text().strip() or "yolov8n-pose.pt",
            yolo_onnx_path=self.onnx_path_edit.text().strip() or "models/yolov8n-pose.onnx",
            mediapipe_model_complexity=int(self.mp_complexity_combo.currentData()),
            filter_standing=self.chk_standing.isChecked(),
            allow_half_body=self.chk_allow_half_body.isChecked(),
            allow_occluded_ankles=self.chk_allow_no_ankles.isChecked(),
            min_knee_angle=float(self.knee_angle_spin.value()),
            max_torso_tilt=float(self.torso_tilt_spin.value()),
            yaw_threshold=self.yaw_slider.value() / 100.0,
            min_center_shoulder_ratio=float(self.center_sh_spin.value()),
            invert_left_right=self.chk_invert_lr.isChecked(),
            allowed_arm_poses=allowed_arms_opt,
            group_by_arm_pose=self.chk_group_by_arm.isChecked(),
            framing_mode=str(self.framing_combo.currentData()),
            config_profile_path=str(cfg_path),
            config_match_threshold=float(self.cfg_match_spin.value()),
            save_unmatched=self.chk_save_unmatched.isChecked(),
            headroom_ratio=self.headroom_slider.value() / 100.0,
            max_workers=self.workers_spin.value(),
        )

    def start_batch(self) -> None:
        if self._worker is not None and self._worker.isRunning():
            return

        settings = self._build_settings()
        self._backend_status = check_backend_availability()
        backend_ok, backend_msg = self._backend_status.get(settings.backend_type.value, (True, ""))
        if not backend_ok:
            if self._install_deps_callback is not None:
                box = QMessageBox(self)
                box.setIcon(QMessageBox.Icon.Warning)
                box.setWindowTitle("Thiếu thư viện AI")
                box.setText(f"{backend_msg}\nBạn có muốn cài đặt tự động ngay bây giờ không?")
                btn_install = box.addButton("⬇ Cài thư viện thiếu ngay", QMessageBox.ButtonRole.AcceptRole)
                box.addButton("Hủy", QMessageBox.ButtonRole.RejectRole)
                box.exec()
                if box.clickedButton() == btn_install:
                    self._install_deps_callback(True)
            else:
                QMessageBox.warning(self, "Thiếu thư viện AI", backend_msg)
            return

        if not settings.input_dir or not Path(settings.input_dir).is_dir():
            QMessageBox.warning(self, "Thiếu Input Folder", "Vui lòng chọn thư mục Input hợp lệ.")
            return
        if not settings.output_dir:
            QMessageBox.warning(self, "Thiếu Output Folder", "Vui lòng chọn thư mục Output.")
            return
        if settings.classifier_mode == ClassifierMode.CUSTOM_CONFIG and not settings.config_profile_path:
            QMessageBox.warning(
                self,
                "Thiếu file Config",
                "Bạn đang chọn chế độ Config Ảnh mẫu nhưng chưa chọn file .json.",
            )
            return

        self._reset_stats_ui(settings)
        self.log_text.clear()
        self._append_log("INFO", "Bắt đầu phiên xử lý mới...")

        self._is_paused = False
        self._exported_records = []
        self.btn_start.setEnabled(False)
        self.btn_pause.setEnabled(True)
        self.btn_pause.setText("⏸ Tạm dừng")
        self.btn_stop.setEnabled(True)
        self.btn_open_output.setEnabled(False)
        self.btn_post_filter.setEnabled(False)

        self._worker = BatchWorkerThread(settings, self)
        self._worker.progress_updated.connect(self._on_progress_updated)
        self._worker.log_message.connect(self._append_log)
        self._worker.item_processed.connect(self._on_item_processed)
        self._worker.finished_batch.connect(self._on_batch_finished)
        self._worker.start()

    def toggle_pause(self) -> None:
        if self._worker is None or not self._worker.isRunning():
            return
        self._is_paused = not self._is_paused
        self._worker.set_paused(self._is_paused)
        self.btn_pause.setText("▶ Tiếp tục" if self._is_paused else "⏸ Tạm dừng")
        self._append_log("INFO", "Đã tạm dừng." if self._is_paused else "Đã tiếp tục xử lý.")

    def stop_batch(self) -> None:
        if self._worker is not None and self._worker.isRunning():
            self._worker.request_cancel()
            self._append_log("WARN", "Đang dừng các luồng xử lý...")
            self.btn_stop.setEnabled(False)
            self.btn_pause.setEnabled(False)

    def open_output_folder(self) -> None:
        out_dir = self.output_edit.text().strip()
        if out_dir and Path(out_dir).exists():
            os.startfile(out_dir)

    def open_post_export_filter(self) -> None:
        out_dir = self.output_edit.text().strip()
        if not out_dir or not Path(out_dir).is_dir():
            QMessageBox.warning(self, "Thiếu Output", "Hãy chọn thư mục Output hợp lệ.")
            return
        dlg = PostExportFilterDialog(
            output_dir=out_dir,
            records=self._exported_records,
            backend_provider=self.get_current_backend_params,
            parent=self,
        )
        dlg.exec()

    def _reset_stats_ui(self, settings: ProcessSettings) -> None:
        self.progress_bar.setValue(0)
        self.progress_status_label.setText("Đang khởi tạo model AI và quét thư mục...")
        self.card_scanned.set_value(0)
        self.card_left.set_value(0)
        self.card_center.set_value(0)
        self.card_right.set_value(0)
        self.card_rejected.set_value(0)
        self.preview_widget.clear("Đang chờ ảnh đầu tiên...")

        is_custom = settings.classifier_mode == ClassifierMode.CUSTOM_CONFIG
        self.card_left.setVisible(not is_custom)
        self.card_center.setVisible(not is_custom)
        self.card_right.setVisible(not is_custom)
        self.custom_counts_label.setVisible(is_custom)
        self.custom_counts_label.setText("")

    def _on_progress_updated(self, stats: BatchStats) -> None:
        total = max(1, stats.total_files)
        pct = int(round((stats.processed_files / total) * 100)) if stats.total_files > 0 else 0
        self.progress_bar.setValue(pct)
        self.progress_status_label.setText(
            f"Đã quét: {stats.processed_files}/{stats.total_files} ảnh | "
            f"Khớp: {stats.matched_files} | Loại/Không thấy người: "
            f"{stats.rejected_non_standing + stats.rejected_no_pose + stats.rejected_unmatched} | "
            f"Lỗi: {stats.error_files}"
        )
        self.card_scanned.set_value(f"{stats.processed_files}/{stats.total_files}")
        self.card_left.set_value(stats.category_counts.get("pose_trai", 0))
        self.card_center.set_value(stats.category_counts.get("center", 0))
        self.card_right.set_value(stats.category_counts.get("pose_phai", 0))
        rejected_total = (
            stats.rejected_non_standing
            + stats.rejected_no_pose
            + stats.rejected_unmatched
            + stats.error_files
        )
        self.card_rejected.set_value(rejected_total)

        if self.custom_counts_label.isVisible():
            parts = [f"{k}: {v}" for k, v in stats.category_counts.items()]
            self.custom_counts_label.setText("Phân loại theo Config → " + "  |  ".join(parts))

    def _on_item_processed(self, info: dict) -> None:
        caption = (
            f"[{info['category']} | {info.get('arm_pose_label', '')}]  "
            f"yaw={info['yaw']:+.2f}  vai={info.get('sh_ratio', 0.0):.2f}  "
            f"→  {Path(info['dest_path']).name}"
        )
        self.preview_widget.set_preview(
            image_path=info["source_path"],
            detection=info.get("detection"),
            crop_box=info.get("crop_box"),
            caption=caption,
        )

    def _on_batch_finished(self, stats: BatchStats, was_cancelled: bool) -> None:
        self.btn_start.setEnabled(True)
        self.btn_pause.setEnabled(False)
        self.btn_stop.setEnabled(False)

        if self._worker is not None:
            self._exported_records = list(self._worker.exported_records)

        out_dir = self.output_edit.text().strip()
        if out_dir and Path(out_dir).is_dir():
            self.btn_open_output.setEnabled(True)
            self.btn_post_filter.setEnabled(True)

        arm_summary = ", ".join(
            f"{ARM_POSE_LABELS.get(k, k)}: {v}" for k, v in stats.arm_pose_counts.items() if v > 0
        )
        summary = (
            f"{'Đã hủy' if was_cancelled else 'Hoàn tất'}! "
            f"Tổng: {stats.processed_files}/{stats.total_files} ảnh | "
            f"Xuất thành công: {stats.matched_files} ảnh | "
            f"Lỗi: {stats.error_files}."
        )
        if arm_summary:
            self._append_log("INFO", f"Thống kê dáng tay: {arm_summary}")
        self._append_log("INFO", summary)
        self.progress_status_label.setText(summary)

    def _append_log(self, level: str, text: str) -> None:
        color_map: Dict[str, str] = {
            "INFO": "#8FB2FF",
            "OK": "#4CE39A",
            "WARN": "#F6B951",
            "ERROR": "#FF7878",
        }
        color = color_map.get(level, "#DCE4F2")
        safe = (
            text.replace("&", "&amp;")
            .replace("<", "&lt;")
            .replace(">", "&gt;")
        )
        self.log_text.appendHtml(
            f'<span style="color:{color};">[{level}]</span> {safe}'
        )
        cursor = self.log_text.textCursor()
        cursor.movePosition(QTextCursor.MoveOperation.End)
        self.log_text.setTextCursor(cursor)
