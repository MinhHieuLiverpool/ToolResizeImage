"""Inspect and install missing Python dependencies from within the desktop app."""

from __future__ import annotations

import importlib
import importlib.metadata as importlib_metadata
import importlib.util
import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

from PySide6.QtCore import QThread, Signal


@dataclass(frozen=True)
class PackageSpec:
    pip_name: str
    import_name: str
    display_name: str
    purpose: str
    is_optional_ai: bool = False
    dist_aliases: Tuple[str, ...] = ()


PACKAGE_SPECS: Tuple[PackageSpec, ...] = (
    PackageSpec("PySide6", "PySide6", "PySide6", "Giao diện Desktop Qt", False),
    PackageSpec("Pillow", "PIL", "Pillow", "Đọc/crop/resize ảnh chất lượng cao", False),
    PackageSpec("numpy", "numpy", "NumPy", "Tính toán ma trận & vector pose", False),
    PackageSpec(
        "opencv-python-headless",
        "cv2",
        "OpenCV",
        "Xử lý khung hình ảnh & ONNX DNN",
        False,
        dist_aliases=("opencv-python-headless", "opencv-python", "opencv-contrib-python"),
    ),
    PackageSpec("mediapipe", "mediapipe", "MediaPipe Pose", "AI nhận diện dáng (CPU nhanh)", True),
    PackageSpec("ultralytics", "ultralytics", "YOLOv8-Pose", "AI nhận diện dáng (YOLO)", True),
)


@dataclass
class PackageStatus:
    spec: PackageSpec
    installed: bool
    version: str = ""


def _get_pkg_version_safe(spec: PackageSpec) -> str:
    """Read installed package version via dist-info metadata WITHOUT importing DLLs/.pyd."""
    names = spec.dist_aliases if spec.dist_aliases else (spec.pip_name,)
    for dist_name in names:
        try:
            return importlib_metadata.version(dist_name)
        except importlib_metadata.PackageNotFoundError:
            continue
        except Exception:
            continue
    return "đã cài"


def inspect_dependencies() -> List[PackageStatus]:
    """Check installation status of all required and AI pose packages without locking DLLs."""
    importlib.invalidate_caches()
    statuses: List[PackageStatus] = []
    for spec in PACKAGE_SPECS:
        found = importlib.util.find_spec(spec.import_name) is not None
        ver = _get_pkg_version_safe(spec) if found else ""
        statuses.append(PackageStatus(spec=spec, installed=found, version=ver))
    return statuses


def get_missing_packages() -> List[PackageSpec]:
    """Return list of packages currently missing in the active Python environment."""
    return [st.spec for st in inspect_dependencies() if not st.installed]


def detect_python_312() -> Optional[str]:
    """Locate a local Python 3.12 executable on Windows if running on another version."""
    if sys.version_info[:2] == (3, 12):
        return sys.executable

    candidates: List[Path] = []
    local_app = os.environ.get("LOCALAPPDATA", "")
    if local_app:
        candidates.append(Path(local_app) / "Programs" / "Python" / "Python312" / "python.exe")
    candidates.extend([
        Path(r"C:\Python312\python.exe"),
        Path(r"C:\Program Files\Python312\python.exe"),
    ])
    for cand in candidates:
        if cand.is_file():
            return str(cand)
    return None


def write_run_bat(python_exe: str, app_root: Path) -> Path:
    """Create a convenient run_app.bat launcher using the configured Python interpreter."""
    bat_path = app_root / "run_app.bat"
    content = (
        "@echo off\r\n"
        f'cd /d "{app_root}"\r\n'
        f'"{python_exe}" "{app_root / "main.py"}"\r\n'
        "if errorlevel 1 pause\r\n"
    )
    bat_path.write_text(content, encoding="utf-8")
    return bat_path


class PipInstallWorker(QThread):
    """Background QThread running pip install (and optional .venv creation) with live logs."""

    log_line = Signal(str)
    package_progress = Signal(int, int, str)  # (current_idx, total, pkg_name)
    finished_install = Signal(bool, str, str) # (all_succeeded, summary_msg, target_python_exe)

    def __init__(
        self,
        packages: List[str],
        python_executable: Optional[str] = None,
        create_venv_dir: Optional[Path] = None,
        venv_base_python: Optional[str] = None,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.packages = list(packages)
        self.python_executable = python_executable or sys.executable
        self.create_venv_dir = create_venv_dir
        self.venv_base_python = venv_base_python or sys.executable
        self._cancel_requested = False
        self._current_proc: Optional[subprocess.Popen] = None

    def request_cancel(self) -> None:
        self._cancel_requested = True
        if self._current_proc is not None and self._current_proc.poll() is None:
            try:
                self._current_proc.terminate()
            except Exception:
                pass

    def _run_subprocess(self, cmd: List[str]) -> Tuple[int, List[str]]:
        creationflags = 0
        if os.name == "nt" and hasattr(subprocess, "CREATE_NO_WINDOW"):
            creationflags = subprocess.CREATE_NO_WINDOW

        recent_lines: List[str] = []
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
            creationflags=creationflags,
        )
        self._current_proc = proc
        try:
            if proc.stdout is not None:
                for raw_line in proc.stdout:
                    line = raw_line.rstrip()
                    if line:
                        self.log_line.emit(line)
                        recent_lines.append(line)
                        if len(recent_lines) > 15:
                            recent_lines.pop(0)
                    if self._cancel_requested:
                        proc.terminate()
                        break
            ret = proc.wait()
        finally:
            self._current_proc = None
        return ret, recent_lines

    def run(self) -> None:
        target_py = self.python_executable

        # Optional: Create clean .venv first
        if self.create_venv_dir is not None:
            venv_dir = Path(self.create_venv_dir)
            venv_py = venv_dir / "Scripts" / "python.exe"
            if not venv_py.is_file():
                self.log_line.emit(
                    f">>> Tạo môi trường ảo .venv từ: {self.venv_base_python}"
                )
                try:
                    ret, lines = self._run_subprocess(
                        [self.venv_base_python, "-m", "venv", str(venv_dir)]
                    )
                except Exception as exc:
                    self.finished_install.emit(False, f"Không tạo được .venv: {exc}", target_py)
                    return
                if ret != 0 or not venv_py.is_file():
                    err_txt = lines[-1] if lines else f"mã lỗi {ret}"
                    self.finished_install.emit(False, f"Tạo .venv thất bại: {err_txt}", target_py)
                    return
            target_py = str(venv_py)
            self.log_line.emit(f"[OK] Sẵn sàng môi trường .venv: {target_py}")

        if not self.packages:
            self.finished_install.emit(True, "Tất cả thư viện đã được cài đặt sẵn.", target_py)
            return

        total = len(self.packages)
        succeeded: List[str] = []
        failed: List[Tuple[str, str]] = []

        self.log_line.emit(f"Python mục tiêu: {target_py}")

        for idx, pkg in enumerate(self.packages, start=1):
            if self._cancel_requested:
                self.finished_install.emit(False, "Đã hủy quá trình cài đặt.", target_py)
                return

            self.package_progress.emit(idx - 1, total, pkg)
            cmd = [target_py, "-m", "pip", "install", "--prefer-binary", pkg]
            self.log_line.emit(f"\n>>> Đang cài ({idx}/{total}): {' '.join(cmd)}")

            try:
                ret, recent_lines = self._run_subprocess(cmd)
            except Exception as exc:
                err_msg = f"Không chạy được pip: {exc}"
                self.log_line.emit(f"[LỖI] {err_msg}")
                failed.append((pkg, err_msg))
                continue

            if ret == 0:
                self.log_line.emit(f"[OK] Cài đặt thành công: {pkg}")
                succeeded.append(pkg)
            else:
                error_excerpt = next(
                    (
                        ln
                        for ln in reversed(recent_lines)
                        if "ERROR:" in ln
                        or "WinError" in ln
                        or "Access is denied" in ln
                        or "Could not" in ln
                        or "No matching" in ln
                    ),
                    recent_lines[-1] if recent_lines else f"mã lỗi {ret}",
                )
                self.log_line.emit(f"[LỖI] Cài '{pkg}' thất bại (mã {ret}): {error_excerpt}")
                failed.append((pkg, error_excerpt))

        self.package_progress.emit(total, total, "Hoàn tất")
        importlib.invalidate_caches()

        if not failed:
            self.finished_install.emit(
                True,
                f"Đã cài đặt thành công {len(succeeded)} thư viện: {', '.join(succeeded)}.",
                target_py,
            )
        else:
            fail_names = ", ".join(p for p, _ in failed)
            first_reason = failed[0][1]
            hint = ""
            if "WinError 5" in first_reason or "Access is denied" in first_reason:
                hint = (
                    "\nGợi ý: File đang bị tiến trình Python khác khóa hoặc thiếu quyền ghi. "
                    "Hãy bấm '🛠 Tạo .venv riêng & Cài hết' để cài sạch mà không đụng file đang khóa."
                )
            self.finished_install.emit(
                False,
                f"Cài xong {len(succeeded)}/{total}. Thất bại: {fail_names}.\n"
                f"Nguyên nhân chính: {first_reason}{hint}",
                target_py,
            )
