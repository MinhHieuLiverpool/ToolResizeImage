"""Main Application Window hosting Batch Processing & Config Studio tabs."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QPushButton,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from app.core.dependency_manager import get_missing_packages
from app.ui.batch_tab import BatchProcessingTab
from app.ui.config_tab import ConfigStudioTab
from app.ui.dependency_dialog import DependencyInstallerDialog


class MainWindow(QMainWindow):
    """Top-level desktop window for ToolResizeImage."""

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("AI Pose Filter, Smart Crop & Batch Resize")
        self.resize(1240, 840)
        self.setMinimumSize(1020, 700)

        central = QWidget()
        layout = QVBoxLayout(central)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(6)

        # Top header bar with 1-click Dependency Installer
        header_row = QHBoxLayout()
        header_row.setContentsMargins(4, 2, 4, 2)
        title_lbl = QLabel("AI Pose Filter • Smart Crop • Batch Resize")
        title_lbl.setStyleSheet("font-size: 15px; font-weight: 700; color: #FFFFFF;")
        header_row.addWidget(title_lbl)
        header_row.addStretch()

        self.dep_status_label = QLabel()
        header_row.addWidget(self.dep_status_label)

        self.btn_install_deps = QPushButton("⬇ Cài thư viện thiếu")
        self.btn_install_deps.setObjectName("PrimaryButton")
        self.btn_install_deps.clicked.connect(lambda: self.open_dependency_installer(auto_install=False))
        header_row.addWidget(self.btn_install_deps)
        layout.addLayout(header_row)

        self.tabs = QTabWidget()
        self.batch_tab = BatchProcessingTab(
            install_deps_callback=self.open_dependency_installer,
            parent=self,
        )
        self.config_tab = ConfigStudioTab(
            backend_provider=self.batch_tab.get_current_backend_params,
            install_deps_callback=self.open_dependency_installer,
            parent=self,
        )

        self.tabs.addTab(self.batch_tab, "⚡ Xử lý hàng loạt (Lọc & Smart Crop)")
        self.tabs.addTab(self.config_tab, "🧩 Config & Ảnh mẫu (Pose Profile)")

        self.config_tab.config_saved.connect(
            lambda p: self.batch_tab.refresh_config_list(select_path=p)
        )
        self.config_tab.apply_config_requested.connect(self._on_apply_config)

        layout.addWidget(self.tabs)
        self.setCentralWidget(central)
        self.refresh_dependency_banner()

    def refresh_dependency_banner(self) -> None:
        missing = get_missing_packages()
        if not missing:
            self.dep_status_label.setText("✔ Đủ thư viện AI")
            self.dep_status_label.setObjectName("StatusBadgeOk")
            self.btn_install_deps.setText("📦 Kiểm tra thư viện")
            self.btn_install_deps.setObjectName("")
        else:
            names = ", ".join(m.pip_name for m in missing)
            self.dep_status_label.setText(f"⚠ Thiếu: {names}")
            self.dep_status_label.setObjectName("StatusBadgeWarn")
            self.btn_install_deps.setText("⬇ Cài tất cả thư viện thiếu")
            self.btn_install_deps.setObjectName("PrimaryButton")

        for w in (self.dep_status_label, self.btn_install_deps):
            w.style().unpolish(w)
            w.style().polish(w)

    def open_dependency_installer(self, auto_install: bool = False) -> None:
        dlg = DependencyInstallerDialog(self)
        dlg.dependencies_updated.connect(self._on_dependencies_updated)
        if auto_install:
            dlg.install_all_missing()
        dlg.exec()
        self._on_dependencies_updated()

    def _on_dependencies_updated(self) -> None:
        self.refresh_dependency_banner()
        self.batch_tab.refresh_backend_status()

    def _on_apply_config(self, config_path: str) -> None:
        self.batch_tab.select_custom_config(config_path)
        self.tabs.setCurrentWidget(self.batch_tab)


def load_qss_stylesheet() -> str:
    qss_path = Path(__file__).resolve().parent / "styles.qss"
    if qss_path.is_file():
        return qss_path.read_text(encoding="utf-8")
    return ""
