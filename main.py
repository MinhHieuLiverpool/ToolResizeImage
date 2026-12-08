"""Desktop application entry point."""

from __future__ import annotations

import sys
from pathlib import Path

from PySide6.QtWidgets import QApplication

from app.ui.main_window import MainWindow, load_qss_stylesheet


def main() -> int:
    # Ensure relative paths like configs/ and models/ resolve from app root
    app_root = Path(__file__).resolve().parent
    os_chdir = __import__("os").chdir
    os_chdir(app_root)

    app = QApplication(sys.argv)
    app.setApplicationName("ToolResizeImage")
    app.setStyle("Fusion")

    qss = load_qss_stylesheet()
    if qss:
        app.setStyleSheet(qss)

    window = MainWindow()
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
