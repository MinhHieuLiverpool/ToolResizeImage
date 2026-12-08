"""One-click Dependency Checker & Installer Dialog."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import List, Optional

from PySide6.QtCore import Signal
from PySide6.QtGui import QColor, QGuiApplication, QTextCursor
from PySide6.QtWidgets import (
    QDialog,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
)

from app.core.dependency_manager import (
    PACKAGE_SPECS,
    PipInstallWorker,
    detect_python_312,
    get_missing_packages,
    inspect_dependencies,
    write_run_bat,
)


class DependencyInstallerDialog(QDialog):
    """Modal dialog to inspect missing packages and install them with 1 click."""

    dependencies_updated = Signal()

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Kiểm tra & Cài đặt thư viện còn thiếu")
        self.resize(800, 600)
        self._worker: Optional[PipInstallWorker] = None
        self._py312_exe: Optional[str] = (
            detect_python_312() if sys.version_info[:2] != (3, 12) else None
        )
        self._relaunch_on_success = False
        self._setup_ui()
        self.refresh_table()

    def _setup_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setSpacing(10)

        info_label = QLabel(
            f"Môi trường Python đang chạy: <b>{sys.executable}</b> "
            f"(Python {sys.version.split()[0]})"
        )
        info_label.setWordWrap(True)
        layout.addWidget(info_label)

        # Package status table
        table_group = QGroupBox("Trạng thái các thư viện trong requirements.txt")
        table_layout = QVBoxLayout(table_group)

        self.table = QTableWidget(0, 4)
        self.table.setHorizontalHeaderLabels(["Thư viện", "Gói pip", "Mục đích", "Trạng thái"])
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        self.table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        self.table.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeMode.Stretch)
        self.table.horizontalHeader().setSectionResizeMode(3, QHeaderView.ResizeMode.ResizeToContents)
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.table.setSelectionMode(QTableWidget.SelectionMode.NoSelection)
        self.table.verticalHeader().setVisible(False)
        self.table.setMinimumHeight(205)
        table_layout.addWidget(self.table)
        layout.addWidget(table_group)

        # Primary install action buttons
        btn_row = QHBoxLayout()
        self.btn_install_all = QPushButton("⬇ Cài TẤT CẢ thư viện thiếu")
        self.btn_install_all.setObjectName("PrimaryButton")
        self.btn_install_all.setMinimumHeight(36)
        self.btn_install_all.clicked.connect(self.install_all_missing)

        self.btn_install_mp = QPushButton("Cài MediaPipe")
        self.btn_install_mp.setMinimumHeight(36)
        self.btn_install_mp.clicked.connect(lambda: self._start_install(["mediapipe"]))

        self.btn_install_yolo = QPushButton("Cài YOLOv8-Pose")
        self.btn_install_yolo.setMinimumHeight(36)
        self.btn_install_yolo.clicked.connect(lambda: self._start_install(["ultralytics"]))

        self.btn_refresh = QPushButton("🔄 Kiểm tra lại")
        self.btn_refresh.setMinimumHeight(36)
        self.btn_refresh.clicked.connect(self.refresh_table)

        self.btn_cancel = QPushButton("Hủy cài")
        self.btn_cancel.setObjectName("DangerButton")
        self.btn_cancel.setMinimumHeight(36)
        self.btn_cancel.setEnabled(False)
        self.btn_cancel.clicked.connect(self._cancel_install)

        btn_row.addWidget(self.btn_install_all, 2)
        btn_row.addWidget(self.btn_install_mp, 1)
        btn_row.addWidget(self.btn_install_yolo, 1)
        btn_row.addWidget(self.btn_refresh, 1)
        btn_row.addWidget(self.btn_cancel, 1)
        layout.addLayout(btn_row)

        # Isolated .venv + Python 3.12 safe buttons
        env_row = QHBoxLayout()
        self.btn_venv_install = QPushButton("🛠 Tạo .venv riêng & Cài hết (Tránh lỗi khóa file)")
        self.btn_venv_install.setObjectName("SuccessButton")
        self.btn_venv_install.setMinimumHeight(34)
        self.btn_venv_install.clicked.connect(self._create_venv_and_install)
        env_row.addWidget(self.btn_venv_install, 1)

        if self._py312_exe:
            self.btn_install_py312 = QPushButton("🐍 Cài đủ gói vào Python 3.12 & Mở lại App")
            self.btn_install_py312.setMinimumHeight(34)
            self.btn_install_py312.clicked.connect(self._install_for_py312_and_relaunch)
            env_row.addWidget(self.btn_install_py312, 1)
        else:
            self.btn_install_py312 = None

        layout.addLayout(env_row)

        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.status_label = QLabel("Sẵn sàng kiểm tra.")
        self.status_label.setObjectName("MutedLabel")
        self.status_label.setWordWrap(True)
        layout.addWidget(self.progress_bar)
        layout.addWidget(self.status_label)

        log_group = QGroupBox("Chi tiết cài đặt (pip log)")
        log_layout = QVBoxLayout(log_group)
        self.log_box = QPlainTextEdit()
        self.log_box.setReadOnly(True)
        log_layout.addWidget(self.log_box)
        layout.addWidget(log_group, 1)

        bottom_row = QHBoxLayout()
        btn_copy_log = QPushButton("📋 Copy log")
        btn_copy_log.clicked.connect(self._copy_log)
        bottom_row.addWidget(btn_copy_log)
        bottom_row.addStretch()
        self.btn_close = QPushButton("Đóng")
        self.btn_close.clicked.connect(self.close)
        bottom_row.addWidget(self.btn_close)
        layout.addLayout(bottom_row)

    def refresh_table(self) -> None:
        statuses = inspect_dependencies()
        self.table.setRowCount(len(statuses))
        missing_count = 0

        for row, st in enumerate(statuses):
            self.table.setItem(row, 0, QTableWidgetItem(st.spec.display_name))
            self.table.setItem(row, 1, QTableWidgetItem(st.spec.pip_name))
            self.table.setItem(row, 2, QTableWidgetItem(st.spec.purpose))

            if st.installed:
                status_item = QTableWidgetItem(f"✔ Đã cài ({st.version})")
                status_item.setForeground(QColor("#5CE09A"))
            else:
                missing_count += 1
                status_item = QTableWidgetItem("⚠ Chưa cài")
                status_item.setForeground(QColor("#F6B951"))
            self.table.setItem(row, 3, status_item)

        if missing_count == 0:
            self.status_label.setText("✔ Tất cả thư viện đã được cài đặt đầy đủ!")
            self.btn_install_all.setEnabled(False)
        else:
            self.status_label.setText(f"Phát hiện {missing_count} thư viện chưa được cài đặt.")
            self.btn_install_all.setEnabled(self._worker is None or not self._worker.isRunning())

    def install_all_missing(self) -> None:
        missing = [spec.pip_name for spec in get_missing_packages()]
        if not missing:
            self.refresh_table()
            return
        self._relaunch_on_success = False
        self._start_install(missing)

    def _create_venv_and_install(self) -> None:
        app_root = Path(__file__).resolve().parents[2]
        venv_dir = app_root / ".venv"
        base_py = self._py312_exe or sys.executable
        self._relaunch_on_success = True
        pkgs = [spec.pip_name for spec in PACKAGE_SPECS]
        self._start_install(
            pkgs,
            create_venv_dir=venv_dir,
            venv_base_python=base_py,
        )

    def _install_for_py312_and_relaunch(self) -> None:
        if not self._py312_exe:
            return
        self._relaunch_on_success = True
        pkgs = [spec.pip_name for spec in PACKAGE_SPECS]
        self._start_install(pkgs, python_exe=self._py312_exe)

    def _start_install(
        self,
        packages: List[str],
        python_exe: Optional[str] = None,
        create_venv_dir: Optional[Path] = None,
        venv_base_python: Optional[str] = None,
    ) -> None:
        if self._worker is not None and self._worker.isRunning():
            return

        self.log_box.clear()
        self.progress_bar.setValue(0)
        self._set_installing_ui(True)

        self._worker = PipInstallWorker(
            packages=packages,
            python_executable=python_exe,
            create_venv_dir=create_venv_dir,
            venv_base_python=venv_base_python,
            parent=self,
        )
        self._worker.log_line.connect(self._append_log)
        self._worker.package_progress.connect(self._on_pkg_progress)
        self._worker.finished_install.connect(self._on_finished_install)
        self._worker.start()

    def _cancel_install(self) -> None:
        if self._worker is not None and self._worker.isRunning():
            self._worker.request_cancel()
            self._append_log("[INFO] Đang hủy cài đặt...")

    def _set_installing_ui(self, installing: bool) -> None:
        self.btn_install_all.setEnabled(not installing)
        self.btn_install_mp.setEnabled(not installing)
        self.btn_install_yolo.setEnabled(not installing)
        self.btn_refresh.setEnabled(not installing)
        self.btn_venv_install.setEnabled(not installing)
        if self.btn_install_py312 is not None:
            self.btn_install_py312.setEnabled(not installing)
        self.btn_cancel.setEnabled(installing)
        self.btn_close.setEnabled(not installing)

    def _on_pkg_progress(self, idx: int, total: int, pkg_name: str) -> None:
        pct = int(round((idx / max(1, total)) * 100))
        self.progress_bar.setValue(pct)
        self.status_label.setText(f"Đang cài: {pkg_name} ({idx}/{total})...")

    def _on_finished_install(self, ok: bool, summary: str, target_py: str) -> None:
        self._set_installing_ui(False)
        self.status_label.setText(summary)
        self._append_log(f"\n=== {summary} ===")
        self.refresh_table()
        self.dependencies_updated.emit()

        if self._relaunch_on_success and ok and Path(target_py).is_file():
            self._relaunch_on_success = False
            app_root = Path(__file__).resolve().parents[2]
            bat_path = write_run_bat(target_py, app_root)
            reply = QMessageBox.question(
                self,
                "Cài xong môi trường mới",
                f"Đã cài đủ thư viện vào:\n{target_py}\n"
                f"(Đã tạo sẵn {bat_path.name} để chạy nhanh cho các lần sau)\n\n"
                "Bạn có muốn khởi động lại app ngay bằng môi trường này không?",
            )
            if reply == QMessageBox.StandardButton.Yes:
                subprocess.Popen([target_py, str(app_root / "main.py")])
                QGuiApplication.quit()

    def _copy_log(self) -> None:
        cb = QGuiApplication.clipboard()
        if cb is not None:
            cb.setText(self.log_box.toPlainText())
            self.status_label.setText("Đã copy toàn bộ log cài đặt vào clipboard.")

    def _append_log(self, line: str) -> None:
        self.log_box.appendPlainText(line)
        cursor = self.log_box.textCursor()
        cursor.movePosition(QTextCursor.MoveOperation.End)
        self.log_box.setTextCursor(cursor)

    def closeEvent(self, event) -> None:  # noqa: N802
        if self._worker is not None and self._worker.isRunning():
            event.ignore()
            return
        super().closeEvent(event)
