"""Reusable PySide6 UI widgets: StatCard and PosePreviewWidget."""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QImage, QPainter, QPen, QPixmap
from PySide6.QtWidgets import QFrame, QLabel, QVBoxLayout, QWidget

from app.core.image_processor import load_image_exif_rgb
from app.core.models import COCO_SKELETON_EDGES, PoseDetection


class StatCard(QFrame):
    """Compact dashboard counter card."""

    def __init__(self, title: str, initial_value: str = "0", accent: str = "#4F8BFF", parent=None) -> None:
        super().__init__(parent)
        self.setObjectName("StatCard")
        self.setMinimumWidth(96)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 8, 10, 8)
        layout.setSpacing(2)

        self.title_label = QLabel(title)
        self.title_label.setObjectName("StatTitle")
        self.title_label.setAlignment(Qt.AlignmentFlag.AlignCenter)

        self.value_label = QLabel(initial_value)
        self.value_label.setObjectName("StatValue")
        self.value_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.value_label.setStyleSheet(f"color: {accent};")

        layout.addWidget(self.title_label)
        layout.addWidget(self.value_label)

    def set_value(self, value: str | int) -> None:
        self.value_label.setText(str(value))


class PosePreviewWidget(QWidget):
    """Canvas displaying an image with optional COCO-17 skeleton & smart-crop overlay."""

    def __init__(self, placeholder: str = "Chưa có ảnh xem trước", parent=None) -> None:
        super().__init__(parent)
        self._placeholder = placeholder
        self._pixmap: Optional[QPixmap] = None
        self._detection: Optional[PoseDetection] = None
        self._crop_box: Optional[Tuple[int, int, int, int]] = None
        self._overlay_caption: str = ""
        self.setMinimumSize(240, 260)

    def clear(self, message: str = "") -> None:
        self._pixmap = None
        self._detection = None
        self._crop_box = None
        self._overlay_caption = ""
        if message:
            self._placeholder = message
        self.update()

    def set_preview(
        self,
        image_path: str | Path,
        detection: Optional[PoseDetection] = None,
        crop_box: Optional[Tuple[int, int, int, int]] = None,
        caption: str = "",
    ) -> None:
        try:
            _, rgb_arr = load_image_exif_rgb(image_path)
            h, w, ch = rgb_arr.shape
            bytes_per_line = ch * w
            qimg = QImage(
                rgb_arr.data,
                w,
                h,
                bytes_per_line,
                QImage.Format.Format_RGB888,
            ).copy()
            self._pixmap = QPixmap.fromImage(qimg)
        except Exception:
            self._pixmap = None

        self._detection = detection
        self._crop_box = crop_box
        self._overlay_caption = caption
        self.update()

    def paintEvent(self, event) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.fillRect(self.rect(), QColor("#0E121B"))

        border_pen = QPen(QColor("#28324A"))
        border_pen.setWidth(1)
        painter.setPen(border_pen)
        painter.drawRoundedRect(self.rect().adjusted(0, 0, -1, -1), 6, 6)

        if self._pixmap is None or self._pixmap.isNull():
            painter.setPen(QColor("#75839E"))
            painter.drawText(
                self.rect(),
                Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap,
                self._placeholder,
            )
            return

        avail = self.rect().adjusted(8, 8, -8, -8)
        scaled = self._pixmap.scaled(
            avail.size(),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        draw_x = avail.x() + (avail.width() - scaled.width()) // 2
        draw_y = avail.y() + (avail.height() - scaled.height()) // 2
        painter.drawPixmap(draw_x, draw_y, scaled)

        orig_w = max(1, self._pixmap.width())
        orig_h = max(1, self._pixmap.height())
        sx = scaled.width() / float(orig_w)
        sy = scaled.height() / float(orig_h)

        # Draw Smart Crop rectangle if present
        if self._crop_box is not None:
            cx1, cy1, cx2, cy2 = self._crop_box
            crop_pen = QPen(QColor("#4F8BFF"))
            crop_pen.setWidth(2)
            crop_pen.setStyle(Qt.PenStyle.DashLine)
            painter.setPen(crop_pen)
            painter.drawRect(
                int(draw_x + cx1 * sx),
                int(draw_y + cy1 * sy),
                int((cx2 - cx1) * sx),
                int((cy2 - cy1) * sy),
            )

        # Draw COCO-17 skeleton if present
        if self._detection is not None:
            kps = self._detection.keypoints
            edge_pen = QPen(QColor("#2CE59B"))
            edge_pen.setWidth(2)
            painter.setPen(edge_pen)
            for i, j in COCO_SKELETON_EDGES:
                if i < len(kps) and j < len(kps):
                    if kps[i].confidence >= 0.25 and kps[j].confidence >= 0.25:
                        painter.drawLine(
                            int(draw_x + kps[i].x * sx),
                            int(draw_y + kps[i].y * sy),
                            int(draw_x + kps[j].x * sx),
                            int(draw_y + kps[j].y * sy),
                        )

            painter.setBrush(QColor("#FFB84D"))
            painter.setPen(QPen(QColor("#131722"), 1))
            for kp in kps:
                if kp.confidence >= 0.25:
                    px = int(draw_x + kp.x * sx)
                    py = int(draw_y + kp.y * sy)
                    painter.drawEllipse(px - 3, py - 3, 6, 6)

        if self._overlay_caption:
            banner_rect = self.rect().adjusted(8, self.height() - 32, -8, -8)
            painter.fillRect(banner_rect, QColor(15, 19, 30, 200))
            painter.setPen(QColor("#E6ECF5"))
            painter.drawText(
                banner_rect.adjusted(8, 0, -8, 0),
                Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
                self._overlay_caption,
            )
