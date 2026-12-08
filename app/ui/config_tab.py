"""Custom Pose Config & Sample Import Studio Tab (Tab 2)."""

from __future__ import annotations

from pathlib import Path
from typing import Callable, List, Optional

from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QGroupBox,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from app.core.config_manager import (
    CONFIGS_DIR,
    create_default_profile,
    extract_sample_entry,
    import_sample_folder_tree,
    load_profile,
    recompute_category_centroid,
    reextract_profile_with_detector,
    save_profile,
)
from app.core.image_processor import load_image_exif_rgb
from app.core.models import (
    FramingMode,
    PoseBackendType,
    PoseCategoryConfig,
    PoseConfigProfile,
    PoseDetection,
    SampleEntry,
)
from app.core.pose_detector import create_pose_detector
from app.ui.widgets import PosePreviewWidget


class SampleExtractWorker(QThread):
    """Background thread for extracting pose features from imported sample images."""

    log_line = Signal(str)
    finished_extract = Signal(object, str)  # (updated_data_or_None, error_msg)

    def __init__(
        self,
        task_kind: str,
        backend_params: dict,
        image_paths: Optional[List[str]] = None,
        folder_root: Optional[str] = None,
        profile: Optional[PoseConfigProfile] = None,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.task_kind = task_kind  # "images" | "folder" | "reextract"
        self.backend_params = backend_params
        self.image_paths = image_paths or []
        self.folder_root = folder_root or ""
        self.profile = profile

    def run(self) -> None:
        try:
            detector = create_pose_detector(
                backend_type=self.backend_params["backend_type"],
                yolo_model_path=self.backend_params.get("yolo_model_path", "yolov8n-pose.pt"),
                yolo_onnx_path=self.backend_params.get("yolo_onnx_path", "models/yolov8n-pose.onnx"),
                mediapipe_complexity=self.backend_params.get("mediapipe_complexity", 1),
            )
        except Exception as exc:
            self.finished_extract.emit(None, f"Không khởi tạo được model AI: {exc}")
            return

        try:
            if self.task_kind == "images":
                entries: List[SampleEntry] = []
                for p in self.image_paths:
                    entry, _, _, msg = extract_sample_entry(p, detector)
                    self.log_line.emit(msg)
                    if entry is not None:
                        entries.append(entry)
                self.finished_extract.emit(entries, "")
            elif self.task_kind == "folder":
                prof, logs = import_sample_folder_tree(
                    self.folder_root, detector, profile=self.profile
                )
                for line in logs:
                    self.log_line.emit(line)
                self.finished_extract.emit(prof, "")
            elif self.task_kind == "reextract" and self.profile is not None:
                logs = reextract_profile_with_detector(self.profile, detector)
                for line in logs:
                    self.log_line.emit(line)
                self.finished_extract.emit(self.profile, "")
        except Exception as exc:
            self.finished_extract.emit(None, str(exc))
        finally:
            detector.close()


class ConfigStudioTab(QWidget):
    """Tab for creating custom standing pose folders, importing samples, and saving JSON configs."""

    config_saved = Signal(str)        # Emitted with saved .json path
    apply_config_requested = Signal(str)  # Switch to batch tab & apply config

    def __init__(
        self,
        backend_provider: Callable[[], dict],
        install_deps_callback: Optional[Callable[[bool], None]] = None,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self._backend_provider = backend_provider
        self._install_deps_callback = install_deps_callback
        self._profile: PoseConfigProfile = create_default_profile("Custom_Pose_Config")
        self._current_file_path: Optional[Path] = None
        self._worker: Optional[SampleExtractWorker] = None
        self._setup_ui()
        self._sync_profile_to_ui()

    def _setup_ui(self) -> None:
        root_layout = QVBoxLayout(self)
        root_layout.setContentsMargins(10, 10, 10, 10)
        root_layout.setSpacing(10)

        # Top Profile Toolbar
        top_group = QGroupBox("Hồ sơ Config Pose (Lưu & Tái sử dụng cho các Model sau)")
        top_layout = QVBoxLayout(top_group)
        top_layout.setSpacing(8)

        row1 = QHBoxLayout()
        row1.addWidget(QLabel("Tên Config:"))
        self.profile_name_edit = QLineEdit(self._profile.profile_name)
        self.profile_name_edit.textChanged.connect(self._on_profile_meta_changed)
        row1.addWidget(self.profile_name_edit, 2)

        row1.addWidget(QLabel("Ngưỡng khớp mặc định:"))
        self.match_thresh_spin = QDoubleSpinBox()
        self.match_thresh_spin.setRange(0.30, 0.95)
        self.match_thresh_spin.setSingleStep(0.02)
        self.match_thresh_spin.setValue(self._profile.match_threshold)
        self.match_thresh_spin.valueChanged.connect(self._on_profile_meta_changed)
        row1.addWidget(self.match_thresh_spin)

        btn_new = QPushButton("Mới (Trống)")
        btn_new.clicked.connect(self._new_blank_profile)
        btn_default = QPushButton("Tạo nhanh 3 hướng")
        btn_default.clicked.connect(self._new_default_profile)
        btn_load = QPushButton("Mở Config...")
        btn_load.clicked.connect(self._load_config_dialog)
        btn_save = QPushButton("💾 Lưu Config")
        btn_save.setObjectName("PrimaryButton")
        btn_save.clicked.connect(self._save_config)
        btn_save_as = QPushButton("Lưu thành...")
        btn_save_as.clicked.connect(self._save_config_as)

        for b in (btn_new, btn_default, btn_load, btn_save, btn_save_as):
            row1.addWidget(b)
        top_layout.addLayout(row1)

        row2 = QHBoxLayout()
        self.file_path_label = QLabel("Chưa lưu file (hãy nhấn 'Lưu Config' để dùng cho các model sau)")
        self.file_path_label.setObjectName("MutedLabel")
        row2.addWidget(self.file_path_label, 1)

        btn_import_tree = QPushButton("📁 Import thư mục mẫu (Mỗi thư mục con = 1 mục dáng)")
        btn_import_tree.clicked.connect(self._import_folder_tree)
        btn_reextract = QPushButton("🔄 Trích xuất lại bằng Model hiện tại")
        btn_reextract.clicked.connect(self._reextract_all_samples)
        btn_apply = QPushButton("✔ Áp dụng Config này để chạy lọc")
        btn_apply.setObjectName("SuccessButton")
        btn_apply.clicked.connect(self._apply_to_batch_tab)

        row2.addWidget(btn_import_tree)
        row2.addWidget(btn_reextract)
        row2.addWidget(btn_apply)
        top_layout.addLayout(row2)

        root_layout.addWidget(top_group)

        # Middle 3-column splitter: Categories | Samples | Skeleton Preview & Info
        splitter = QSplitter(Qt.Orientation.Horizontal)

        # Col 1: Custom Categories (Output Folder Names)
        cat_group = QGroupBox("1. Danh sách Mục dáng (Tên Folder Output)")
        cat_layout = QVBoxLayout(cat_group)

        cat_btns = QHBoxLayout()
        btn_add_cat = QPushButton("+ Tạo mục")
        btn_add_cat.setObjectName("PrimaryButton")
        btn_add_cat.clicked.connect(self._add_category)
        btn_ren_cat = QPushButton("Đổi tên")
        btn_ren_cat.clicked.connect(self._rename_category)
        btn_del_cat = QPushButton("Xóa mục")
        btn_del_cat.setObjectName("DangerButton")
        btn_del_cat.clicked.connect(self._delete_category)
        cat_btns.addWidget(btn_add_cat)
        cat_btns.addWidget(btn_ren_cat)
        cat_btns.addWidget(btn_del_cat)
        cat_layout.addLayout(cat_btns)

        self.cat_list = QListWidget()
        self.cat_list.currentRowChanged.connect(self._on_category_selected)
        self.cat_list.itemChanged.connect(self._on_category_item_changed)
        cat_layout.addWidget(self.cat_list, 1)

        self.chk_cat_standing = QCheckBox("Yêu cầu chuẩn dáng đứng cho mục đang chọn")
        self.chk_cat_standing.setChecked(True)
        self.chk_cat_standing.toggled.connect(self._on_cat_standing_toggled)
        cat_layout.addWidget(self.chk_cat_standing)

        cat_frame_row = QHBoxLayout()
        cat_frame_row.addWidget(QLabel("Khung crop:"))
        self.cat_framing_combo = QComboBox()
        self.cat_framing_combo.addItem("Tự động học từ ảnh mẫu", FramingMode.AUTO.value)
        self.cat_framing_combo.addItem("Toàn thân (Full body)", FramingMode.FULL_BODY.value)
        self.cat_framing_combo.addItem("Nửa thân (Half body)", FramingMode.HALF_BODY.value)
        self.cat_framing_combo.addItem("3/4 thân (Ngang gối)", FramingMode.THREE_QUARTER.value)
        self.cat_framing_combo.currentIndexChanged.connect(self._on_cat_framing_changed)
        cat_frame_row.addWidget(self.cat_framing_combo, 1)
        cat_layout.addLayout(cat_frame_row)

        splitter.addWidget(cat_group)

        # Col 2: Sample Images in Selected Category
        sample_group = QGroupBox("2. Ảnh mẫu của mục đang chọn")
        sample_layout = QVBoxLayout(sample_group)

        sample_btns = QHBoxLayout()
        self.btn_add_samples = QPushButton("+ Import ảnh mẫu...")
        self.btn_add_samples.setObjectName("PrimaryButton")
        self.btn_add_samples.clicked.connect(self._import_sample_images)
        btn_remove_sample = QPushButton("Xóa ảnh chọn")
        btn_remove_sample.clicked.connect(self._remove_selected_sample)
        sample_btns.addWidget(self.btn_add_samples)
        sample_btns.addWidget(btn_remove_sample)
        sample_layout.addLayout(sample_btns)

        self.sample_list = QListWidget()
        self.sample_list.currentRowChanged.connect(self._on_sample_selected)
        sample_layout.addWidget(self.sample_list, 1)

        self.sample_stats_label = QLabel("Chọn một mục bên trái và import ảnh mẫu.")
        self.sample_stats_label.setObjectName("MutedLabel")
        self.sample_stats_label.setWordWrap(True)
        sample_layout.addWidget(self.sample_stats_label)

        splitter.addWidget(sample_group)

        # Col 3: Preview & Extraction Log
        prev_group = QGroupBox("3. Xem trước Skeleton & Thông số nhận diện")
        prev_layout = QVBoxLayout(prev_group)
        self.preview_widget = PosePreviewWidget(
            "Chọn ảnh mẫu để kiểm tra khung xương & góc dáng đứng"
        )
        prev_layout.addWidget(self.preview_widget, 2)

        self.extract_log = QPlainTextEdit()
        self.extract_log.setReadOnly(True)
        self.extract_log.setMaximumHeight(140)
        self.extract_log.setPlaceholderText("Log trích xuất đặc trưng ảnh mẫu...")
        prev_layout.addWidget(self.extract_log, 1)

        splitter.addWidget(prev_group)
        splitter.setSizes([270, 320, 420])
        root_layout.addWidget(splitter, 1)

    # ---- Profile / Category Actions ----

    def _on_profile_meta_changed(self) -> None:
        self._profile.profile_name = self.profile_name_edit.text().strip() or "Pose_Profile"
        self._profile.match_threshold = float(self.match_thresh_spin.value())

    def _new_blank_profile(self) -> None:
        self._profile = PoseConfigProfile(profile_name="Custom_Pose_Config")
        self._current_file_path = None
        self._sync_profile_to_ui()

    def _new_default_profile(self) -> None:
        self._profile = create_default_profile("Mac_Dinh_3_Huong")
        self._current_file_path = None
        self._sync_profile_to_ui()

    def _load_config_dialog(self) -> None:
        CONFIGS_DIR.mkdir(parents=True, exist_ok=True)
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Mở file Config Pose (.json)",
            str(CONFIGS_DIR.resolve()),
            "JSON Config (*.json)",
        )
        if not path:
            return
        try:
            self._profile = load_profile(path)
            self._current_file_path = Path(path)
            self._sync_profile_to_ui()
            self.extract_log.appendPlainText(f"Đã mở config: {path}")
        except Exception as exc:
            QMessageBox.critical(self, "Lỗi mở Config", str(exc))

    def _save_config(self) -> Optional[Path]:
        if self._current_file_path is None:
            safe_name = "".join(
                ch if ch.isalnum() or ch in ("-", "_") else "_"
                for ch in (self._profile.profile_name or "pose_config")
            ).strip("_") or "pose_config"
            CONFIGS_DIR.mkdir(parents=True, exist_ok=True)
            self._current_file_path = CONFIGS_DIR / f"{safe_name}.json"

        try:
            saved = save_profile(self._profile, self._current_file_path)
            self._update_path_label()
            self.extract_log.appendPlainText(f"Đã lưu config: {saved}")
            self.config_saved.emit(str(saved.resolve()))
            return saved
        except Exception as exc:
            QMessageBox.critical(self, "Lỗi lưu Config", str(exc))
            return None

    def _save_config_as(self) -> None:
        CONFIGS_DIR.mkdir(parents=True, exist_ok=True)
        default_name = f"{self._profile.profile_name or 'pose_config'}.json"
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Lưu Pose Config thành...",
            str((CONFIGS_DIR / default_name).resolve()),
            "JSON Config (*.json)",
        )
        if not path:
            return
        self._current_file_path = Path(path)
        self._save_config()

    def _apply_to_batch_tab(self) -> None:
        saved = self._save_config()
        if saved is not None:
            self.apply_config_requested.emit(str(saved.resolve()))

    def _sync_profile_to_ui(self) -> None:
        self.profile_name_edit.blockSignals(True)
        self.match_thresh_spin.blockSignals(True)
        self.profile_name_edit.setText(self._profile.profile_name)
        self.match_thresh_spin.setValue(self._profile.match_threshold)
        self.profile_name_edit.blockSignals(False)
        self.match_thresh_spin.blockSignals(False)

        self._update_path_label()
        self._refresh_category_list()

    def _update_path_label(self) -> None:
        if self._current_file_path is None:
            self.file_path_label.setText(
                "Chưa lưu file (nhấn 'Lưu Config' để lưu thành .json dùng cho các model sau)"
            )
        else:
            self.file_path_label.setText(f"File hiện tại: {self._current_file_path}")

    def _refresh_category_list(self, select_row: int = 0) -> None:
        self.cat_list.blockSignals(True)
        self.cat_list.clear()
        for cat in self._profile.categories:
            item = QListWidgetItem(f"{cat.name}  ({len(cat.samples)} mẫu)")
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            item.setCheckState(
                Qt.CheckState.Checked if cat.enabled else Qt.CheckState.Unchecked
            )
            self.cat_list.addItem(item)
        self.cat_list.blockSignals(False)

        if self._profile.categories:
            row = max(0, min(select_row, len(self._profile.categories) - 1))
            self.cat_list.setCurrentRow(row)
        else:
            self.sample_list.clear()
            self.preview_widget.clear("Chưa có mục dáng nào. Nhấn '+ Tạo mục' để bắt đầu.")

    def _current_category(self) -> Optional[PoseCategoryConfig]:
        row = self.cat_list.currentRow()
        if 0 <= row < len(self._profile.categories):
            return self._profile.categories[row]
        return None

    def _on_category_item_changed(self, item: QListWidgetItem) -> None:
        row = self.cat_list.row(item)
        if 0 <= row < len(self._profile.categories):
            self._profile.categories[row].enabled = (
                item.checkState() == Qt.CheckState.Checked
            )

    def _on_category_selected(self, row: int) -> None:
        cat = self._current_category()
        if cat is None:
            self.sample_list.clear()
            self.preview_widget.clear()
            return

        self.chk_cat_standing.blockSignals(True)
        self.chk_cat_standing.setChecked(cat.require_standing)
        self.chk_cat_standing.blockSignals(False)

        self.cat_framing_combo.blockSignals(True)
        idx = self.cat_framing_combo.findData(cat.framing_mode)
        self.cat_framing_combo.setCurrentIndex(idx if idx >= 0 else 0)
        self.cat_framing_combo.blockSignals(False)

        self._refresh_sample_list()

    def _on_cat_standing_toggled(self, checked: bool) -> None:
        cat = self._current_category()
        if cat is not None:
            cat.require_standing = checked

    def _on_cat_framing_changed(self) -> None:
        cat = self._current_category()
        if cat is not None:
            cat.framing_mode = str(self.cat_framing_combo.currentData())

    def _add_category(self) -> None:
        name, ok = QInputDialog.getText(
            self,
            "Tạo mục dáng đứng (Folder Output)",
            "Nhập tên mục / thư mục con (ví dụ: dung_nghieng_trai, pose_chong_hong):",
        )
        if not ok:
            return
        clean = name.strip().replace("\\", "_").replace("/", "_")
        if not clean:
            return
        if any(c.name.lower() == clean.lower() for c in self._profile.categories):
            QMessageBox.warning(self, "Trùng tên", f"Mục '{clean}' đã tồn tại.")
            return
        self._profile.categories.append(PoseCategoryConfig(name=clean, enabled=True))
        self._refresh_category_list(select_row=len(self._profile.categories) - 1)

    def _rename_category(self) -> None:
        cat = self._current_category()
        if cat is None:
            return
        name, ok = QInputDialog.getText(
            self,
            "Đổi tên mục dáng",
            "Tên thư mục mới:",
            text=cat.name,
        )
        if not ok:
            return
        clean = name.strip().replace("\\", "_").replace("/", "_")
        if not clean:
            return
        cat.name = clean
        self._refresh_category_list(select_row=self.cat_list.currentRow())

    def _delete_category(self) -> None:
        row = self.cat_list.currentRow()
        if not (0 <= row < len(self._profile.categories)):
            return
        cat = self._profile.categories[row]
        reply = QMessageBox.question(
            self,
            "Xóa mục dáng",
            f"Bạn có chắc muốn xóa mục '{cat.name}' ({len(cat.samples)} ảnh mẫu)?",
        )
        if reply == QMessageBox.StandardButton.Yes:
            self._profile.categories.pop(row)
            self._refresh_category_list(select_row=max(0, row - 1))

    # ---- Sample Images & Feature Extraction ----

    def _refresh_sample_list(self) -> None:
        cat = self._current_category()
        self.sample_list.clear()
        if cat is None:
            return
        frame_vi_map = {
            FramingMode.FULL_BODY.value: "Toàn thân",
            FramingMode.THREE_QUARTER.value: "3/4 thân",
            FramingMode.HALF_BODY.value: "Nửa thân",
        }
        for s in cat.samples:
            fname = Path(s.image_path).name
            f_txt = frame_vi_map.get(s.framing_style, s.framing_style)
            self.sample_list.addItem(
                f"{fname}  |  {s.arm_pose_label}  |  {f_txt}  |  yaw={s.yaw_score:+.2f}"
            )
        learned_depth = (
            f"{cat.target_bottom_torso:.2f}×thân"
            if cat.target_bottom_torso is not None
            else "Chưa học"
        )
        self.sample_stats_label.setText(
            f"Mục '{cat.name}': {len(cat.samples)} ảnh mẫu | "
            f"Khung học từ mẫu: {learned_depth}"
        )
        if cat.samples:
            self.sample_list.setCurrentRow(0)
        else:
            self.preview_widget.clear(f"Mục '{cat.name}' chưa có ảnh mẫu. Nhấn '+ Import ảnh mẫu...'")

    def _import_sample_images(self) -> None:
        cat = self._current_category()
        if cat is None:
            QMessageBox.information(self, "Chưa chọn mục", "Hãy tạo hoặc chọn một mục dáng bên trái trước.")
            return
        if self._worker is not None and self._worker.isRunning():
            return

        files, _ = QFileDialog.getOpenFileNames(
            self,
            f"Chọn ảnh mẫu cho mục '{cat.name}'",
            "",
            "Images (*.jpg *.jpeg *.png *.webp)",
        )
        if not files:
            return

        existing = {str(Path(s.image_path).resolve()) for s in cat.samples}
        new_files = [f for f in files if str(Path(f).resolve()) not in existing]
        if not new_files:
            QMessageBox.information(self, "Thông báo", "Tất cả ảnh đã chọn đều đã có trong mục này.")
            return

        self._set_busy(True)
        self.extract_log.appendPlainText(
            f"Đang trích xuất đặc trưng {len(new_files)} ảnh mẫu cho '{cat.name}'..."
        )
        self._worker = SampleExtractWorker(
            task_kind="images",
            backend_params=self._backend_provider(),
            image_paths=new_files,
            parent=self,
        )
        self._worker.log_line.connect(self.extract_log.appendPlainText)
        self._worker.finished_extract.connect(
            lambda data, err, target_cat=cat: self._on_images_extracted(target_cat, data, err)
        )
        self._worker.start()

    def _show_extract_error(self, title: str, err: str) -> None:
        if "chưa được cài đặt" in err and self._install_deps_callback is not None:
            box = QMessageBox(self)
            box.setIcon(QMessageBox.Icon.Warning)
            box.setWindowTitle(title)
            box.setText(err)
            btn_install = box.addButton("⬇ Cài thư viện thiếu ngay", QMessageBox.ButtonRole.AcceptRole)
            box.addButton("Đóng", QMessageBox.ButtonRole.RejectRole)
            box.exec()
            if box.clickedButton() == btn_install:
                self._install_deps_callback(True)
        else:
            QMessageBox.critical(self, title, err)

    def _on_images_extracted(self, target_cat: PoseCategoryConfig, entries, err: str) -> None:
        self._set_busy(False)
        if err:
            self._show_extract_error("Lỗi trích xuất ảnh mẫu", err)
            return
        if entries:
            target_cat.samples.extend(entries)
            recompute_category_centroid(target_cat)
            self._profile.source_backend = entries[-1].extracted_by
            self._refresh_category_list(select_row=self.cat_list.currentRow())
        else:
            QMessageBox.warning(
                self,
                "Không trích xuất được",
                "Không phát hiện được dáng người trong các ảnh đã chọn.",
            )

    def _import_folder_tree(self) -> None:
        if self._worker is not None and self._worker.isRunning():
            return
        folder = QFileDialog.getExistingDirectory(
            self,
            "Chọn thư mục cha chứa các thư mục con ảnh mẫu",
        )
        if not folder:
            return
        self._set_busy(True)
        self.extract_log.appendPlainText(f"Đang import toàn bộ cây thư mục mẫu: {folder}")
        self._worker = SampleExtractWorker(
            task_kind="folder",
            backend_params=self._backend_provider(),
            folder_root=folder,
            profile=self._profile,
            parent=self,
        )
        self._worker.log_line.connect(self.extract_log.appendPlainText)
        self._worker.finished_extract.connect(self._on_folder_imported)
        self._worker.start()

    def _on_folder_imported(self, updated_profile, err: str) -> None:
        self._set_busy(False)
        if err:
            self._show_extract_error("Lỗi import thư mục mẫu", err)
            return
        if updated_profile is not None:
            self._profile = updated_profile
            self._sync_profile_to_ui()

    def _reextract_all_samples(self) -> None:
        if self._worker is not None and self._worker.isRunning():
            return
        total_samples = sum(len(c.samples) for c in self._profile.categories)
        if total_samples == 0:
            QMessageBox.information(self, "Chưa có ảnh mẫu", "Chưa có ảnh mẫu nào để trích xuất lại.")
            return
        self._set_busy(True)
        self.extract_log.appendPlainText(
            f"Đang trích xuất lại {total_samples} ảnh mẫu bằng model hiện tại..."
        )
        self._worker = SampleExtractWorker(
            task_kind="reextract",
            backend_params=self._backend_provider(),
            profile=self._profile,
            parent=self,
        )
        self._worker.log_line.connect(self.extract_log.appendPlainText)
        self._worker.finished_extract.connect(self._on_folder_imported)
        self._worker.start()

    def _remove_selected_sample(self) -> None:
        cat = self._current_category()
        row = self.sample_list.currentRow()
        if cat is None or not (0 <= row < len(cat.samples)):
            return
        cat.samples.pop(row)
        recompute_category_centroid(cat)
        self._refresh_category_list(select_row=self.cat_list.currentRow())

    def _on_sample_selected(self, row: int) -> None:
        cat = self._current_category()
        if cat is None or not (0 <= row < len(cat.samples)):
            return
        sample = cat.samples[row]
        if not Path(sample.image_path).is_file():
            self.preview_widget.clear(f"Không tìm thấy file:\n{sample.image_path}")
            return

        # Reconstruct approximate pixel detection from normalized keypoints for quick skeleton preview
        det: Optional[PoseDetection] = None
        if sample.keypoints_normalized:
            try:
                pil_img, _ = load_image_exif_rgb(sample.image_path)
                w, h = pil_img.size
                # Display raw image cleanly; normalized coords are centered at hip_mid
                # Show info caption with yaw & knee metrics
                det = None
                _ = (w, h)
            except Exception:
                pass

        frame_vi_map = {
            FramingMode.FULL_BODY.value: "Toàn thân",
            FramingMode.THREE_QUARTER.value: "3/4 thân",
            FramingMode.HALF_BODY.value: "Nửa thân",
        }
        f_txt = frame_vi_map.get(sample.framing_style, sample.framing_style)
        caption = (
            f"{cat.name} | {sample.arm_pose_label} | {f_txt} | "
            f"yaw={sample.yaw_score:+.2f} | vai={sample.shoulder_width_ratio:.2f}"
        )
        self.preview_widget.set_preview(
            image_path=sample.image_path,
            detection=det,
            caption=caption,
        )

    def _set_busy(self, busy: bool) -> None:
        self.btn_add_samples.setEnabled(not busy)
