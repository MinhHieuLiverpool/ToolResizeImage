"""Unit tests for Smart Crop, LANCZOS resize, recursive scanning, and unique paths."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from PIL import Image

from app.core.image_processor import (
    compute_smart_crop_box,
    reserve_unique_dest_path,
    scan_images_recursive,
    smart_crop_and_resize,
)
from app.core.models import FramingMode, Keypoint, PoseDetection


def _sample_detection(w: int = 2400, h: int = 1600) -> PoseDetection:
    kps = [Keypoint(0.0, 0.0, 0.0) for _ in range(17)]
    kps[0] = Keypoint(1600, 260, 0.99)   # nose
    kps[1] = Keypoint(1620, 240, 0.95)   # left_eye
    kps[2] = Keypoint(1580, 240, 0.95)   # right_eye
    kps[5] = Keypoint(1680, 380, 0.98)   # left_shoulder
    kps[6] = Keypoint(1520, 380, 0.98)   # right_shoulder
    kps[11] = Keypoint(1650, 760, 0.98)  # left_hip
    kps[12] = Keypoint(1550, 760, 0.98)  # right_hip
    kps[15] = Keypoint(1650, 1420, 0.95) # left_ankle
    kps[16] = Keypoint(1550, 1420, 0.95) # right_ankle
    return PoseDetection(
        keypoints=kps,
        bbox=(1480, 180, 1740, 1460),
        confidence=0.95,
        image_width=w,
        image_height=h,
        backend_name="unit_test",
    )


class TestImageProcessor(unittest.TestCase):
    def test_smart_crop_preserves_aspect_ratio_and_headroom(self) -> None:
        det = _sample_detection(w=2400, h=1600)
        x1, y1, x2, y2 = compute_smart_crop_box(
            det,
            target_width=1200,
            target_height=1600,
            headroom_ratio=0.10,
        )
        self.assertGreaterEqual(x1, 0)
        self.assertGreaterEqual(y1, 0)
        self.assertLessEqual(x2, 2400)
        self.assertLessEqual(y2, 1600)
        # Head top (~130-180) must be inside crop box with breathing room
        self.assertLess(y1, 150)
        # Target aspect ratio ~ 0.75 (3:4)
        ratio = (x2 - x1) / float(y2 - y1)
        self.assertAlmostEqual(ratio, 0.75, places=2)

        src_img = Image.new("RGB", (2400, 1600), (120, 140, 180))
        resized, _ = smart_crop_and_resize(src_img, det, 1200, 1600, headroom_ratio=0.10)
        self.assertEqual(resized.size, (1200, 1600))

    def test_smart_crop_half_body_matches_sample_framing(self) -> None:
        # Full-body detection (shoulders at 380, hips at 760 -> torso_h=380, ankles at 1420)
        # Cropped to half-body sample framing (target_bottom_torso=1.08 -> bottom ~ 380 + 410 = 790)
        det = _sample_detection(w=2400, h=1600)
        x1, y1, x2, y2 = compute_smart_crop_box(
            det,
            target_width=1000,
            target_height=1000,
            headroom_ratio=0.08,
            framing_mode=FramingMode.HALF_BODY.value,
            target_top_torso=0.85,
            target_bottom_torso=1.08,
        )
        # Must NOT extend down to ankles (1420); must cut near waist (~790-820)
        self.assertLess(y2, 920)
        self.assertGreater(y2, 740)
        ratio = (x2 - x1) / float(y2 - y1)
        self.assertAlmostEqual(ratio, 1.0, places=2)

    def test_recursive_scan_and_unique_dest(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            sub = root / "nested" / "sub"
            sub.mkdir(parents=True)
            (root / "a.jpg").write_bytes(b"1")
            (sub / "b.webp").write_bytes(b"2")
            (sub / "ignore.txt").write_text("nope", encoding="utf-8")

            found = scan_images_recursive(root)
            names = [p.name for p in found]
            self.assertEqual(names, ["a.jpg", "b.webp"])

            out_dir = root / "out"
            reserved = set()
            p1 = reserve_unique_dest_path(out_dir, "a.jpg", reserved)
            p2 = reserve_unique_dest_path(out_dir, "a.jpg", reserved)
            self.assertEqual(p1.name, "a.jpg")
            self.assertEqual(p2.name, "a_1.jpg")


if __name__ == "__main__":
    unittest.main()
