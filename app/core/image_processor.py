"""Image loading, recursive folder scanning, Smart Crop, and LANCZOS resizing."""

from __future__ import annotations

import os
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
from PIL import Image, ImageOps

from app.core.models import FramingMode, Keypoint, PoseDetection, SUPPORTED_IMAGE_EXTENSIONS
from app.core.pose_features import L_EYE, L_HIP, L_SH, NOSE, R_EYE, R_HIP, R_SH


def scan_images_recursive(input_dir: str | Path) -> List[Path]:
    """Recursively scan input_dir for supported image files sorted deterministically."""
    root = Path(input_dir)
    if not root.is_dir():
        return []
    found: List[Path] = []
    for dirpath, _, filenames in os.walk(root):
        for fname in filenames:
            ext = os.path.splitext(fname)[1].lower()
            if ext in SUPPORTED_IMAGE_EXTENSIONS:
                found.append(Path(dirpath) / fname)
    found.sort()
    return found


def load_image_exif_rgb(image_path: str | Path) -> Tuple[Image.Image, np.ndarray]:
    """Load image with EXIF orientation applied and return (PIL RGB Image, RGB uint8 ndarray)."""
    with Image.open(image_path) as img:
        transposed = ImageOps.exif_transpose(img)
        if transposed.mode not in ("RGB", "RGBA"):
            rgb_img = transposed.convert("RGB")
        else:
            rgb_img = transposed.copy()

    if rgb_img.mode == "RGBA":
        # Composite onto white background for pose detection RGB array
        bg = Image.new("RGB", rgb_img.size, (255, 255, 255))
        bg.paste(rgb_img, mask=rgb_img.split()[3])
        rgb_for_ai = bg
    else:
        rgb_for_ai = rgb_img

    rgb_array = np.asarray(rgb_for_ai, dtype=np.uint8)
    return rgb_img, rgb_array


def estimate_person_bounds(
    det: PoseDetection,
    min_kp_conf: float = 0.25,
) -> Tuple[float, float, float, float]:
    """Refine person bounding box (x1, y1, x2, y2) ensuring full head top is included."""
    w = float(max(1, det.image_width))
    h = float(max(1, det.image_height))
    bx1, by1, bx2, by2 = det.bbox

    valid_kps: List[Keypoint] = [kp for kp in det.keypoints if kp.confidence >= min_kp_conf]
    if valid_kps:
        kx1 = min(kp.x for kp in valid_kps)
        ky1 = min(kp.y for kp in valid_kps)
        kx2 = max(kp.x for kp in valid_kps)
        ky2 = max(kp.y for kp in valid_kps)
        px1 = min(bx1, kx1)
        px2 = max(bx2, kx2)
        py2 = max(by2, ky2)
    else:
        px1, px2, py2 = bx1, bx2, by2
        ky1 = by1

    # Estimate head crown height above eyes/nose so hair & head are never cut off
    kps = det.keypoints
    nose = kps[NOSE]
    l_sh, r_sh = kps[L_SH], kps[R_SH]
    sh_ys = [k.y for k in (l_sh, r_sh) if k.confidence >= min_kp_conf]
    sh_y = sum(sh_ys) / len(sh_ys) if sh_ys else None

    head_top_est = min(by1, ky1)
    if nose.confidence >= min_kp_conf:
        if sh_y is not None and sh_y > nose.y:
            neck_len = sh_y - nose.y
        else:
            neck_len = max(12.0, (py2 - nose.y) * 0.14)
        eye_ys = [k.y for k in (kps[L_EYE], kps[R_EYE]) if k.confidence >= min_kp_conf]
        if eye_ys:
            eye_y = min(eye_ys)
            head_top_est = min(head_top_est, eye_y - neck_len * 0.95)
        else:
            head_top_est = min(head_top_est, nose.y - neck_len * 1.15)

    py1 = max(0.0, min(by1, head_top_est))
    px1 = max(0.0, px1)
    px2 = min(w, px2)
    py2 = min(h, py2)
    if px2 <= px1:
        px1, px2 = 0.0, w
    if py2 <= py1:
        py1, py2 = 0.0, h
    return (px1, py1, px2, py2)


def compute_smart_crop_box(
    det: PoseDetection,
    target_width: int,
    target_height: int,
    headroom_ratio: float = 0.10,
    side_pad_ratio: float = 0.14,
    bottom_pad_ratio: float = 0.05,
    framing_mode: str = FramingMode.AUTO.value,
    target_top_torso: Optional[float] = None,
    target_bottom_torso: Optional[float] = None,
) -> Tuple[int, int, int, int]:
    """Compute integer crop box (x1, y1, x2, y2) with target aspect ratio and safe headroom."""
    img_w = float(max(1, det.image_width))
    img_h = float(max(1, det.image_height))
    target_ratio = float(max(1, target_width)) / float(max(1, target_height))

    px1, py1, px2, py2 = estimate_person_bounds(det)

    # Determine whether to crop to half-body / 3-quarter / full-body
    eff_bottom_torso: Optional[float] = None
    if framing_mode == FramingMode.HALF_BODY.value:
        eff_bottom_torso = target_bottom_torso if (target_bottom_torso and target_bottom_torso <= 1.75) else 1.15
    elif framing_mode == FramingMode.THREE_QUARTER.value:
        eff_bottom_torso = target_bottom_torso if (target_bottom_torso and 1.75 < target_bottom_torso <= 2.65) else 2.05
    elif framing_mode == FramingMode.AUTO.value and target_bottom_torso is not None and target_bottom_torso <= 2.55:
        eff_bottom_torso = target_bottom_torso

    if eff_bottom_torso is not None:
        kps = det.keypoints
        sh_pts = [k for k in (kps[L_SH], kps[R_SH]) if k.confidence >= 0.25]
        hip_pts = [k for k in (kps[L_HIP], kps[R_HIP]) if k.confidence >= 0.25]
        if sh_pts:
            sh_y = sum(k.y for k in sh_pts) / len(sh_pts)
            if hip_pts:
                hip_y = sum(k.y for k in hip_pts) / len(hip_pts)
                torso_h = max(15.0, hip_y - sh_y)
            else:
                sh_w = abs(kps[L_SH].x - kps[R_SH].x) if len(sh_pts) == 2 else (px2 - px1) * 0.6
                torso_h = max(20.0, sh_w * 1.45)

            py2 = min(img_h, max(py1 + torso_h * 0.85, sh_y + eff_bottom_torso * torso_h))
            if target_top_torso is not None and eff_bottom_torso <= 1.75:
                sample_top = sh_y - target_top_torso * torso_h
                py1 = max(0.0, min(py1, sample_top))
            upper_kps = [k for k in kps[:13] if k.confidence >= 0.25]
            if upper_kps:
                px1 = max(0.0, min(k.x for k in upper_kps))
                px2 = min(img_w, max(k.x for k in upper_kps))
                side_pad_ratio = max(side_pad_ratio, 0.26)
            bottom_pad_ratio = 0.01

    person_w = max(1.0, px2 - px1)
    person_h = max(1.0, py2 - py1)
    person_cx = (px1 + px2) * 0.5

    # Padded box around the person with generous headroom above head crown
    bx1 = px1 - side_pad_ratio * person_w
    bx2 = px2 + side_pad_ratio * person_w
    by1 = py1 - max(0.0, headroom_ratio) * person_h
    by2 = py2 + max(0.0, bottom_pad_ratio) * person_h

    req_w = max(1.0, bx2 - bx1)
    req_h = max(1.0, by2 - by1)

    crop_h = max(req_h, req_w / target_ratio)
    crop_w = crop_h * target_ratio

    # Clamp crop size to maximum rectangle of target_ratio fitting inside image
    max_crop_h = min(img_h, img_w / target_ratio)
    max_crop_w = max_crop_h * target_ratio
    if crop_h > max_crop_h:
        crop_h = max_crop_h
        crop_w = max_crop_w

    # Horizontal centering on person center
    cx1 = person_cx - crop_w * 0.5
    cx1 = max(0.0, min(img_w - crop_w, cx1))

    # Vertical positioning: protect top of head + headroom first
    desired_top = max(0.0, by1)
    if crop_h >= req_h:
        extra_v = crop_h - req_h
        # Keep ~35% of spare vertical padding above headroom, 65% below feet
        cy1 = by1 - extra_v * 0.35
    else:
        # Image crop is tighter than padded person box: anchor near head top so head isn't clipped
        cy1 = desired_top

    cy1 = max(0.0, min(img_h - crop_h, cy1))

    x1 = int(round(cx1))
    y1 = int(round(cy1))
    x2 = int(round(cx1 + crop_w))
    y2 = int(round(cy1 + crop_h))

    x1 = max(0, min(det.image_width - 1, x1))
    y1 = max(0, min(det.image_height - 1, y1))
    x2 = max(x1 + 1, min(det.image_width, x2))
    y2 = max(y1 + 1, min(det.image_height, y2))
    return (x1, y1, x2, y2)


def smart_crop_and_resize(
    pil_img: Image.Image,
    det: PoseDetection,
    target_width: int,
    target_height: int,
    headroom_ratio: float = 0.10,
    framing_mode: str = FramingMode.AUTO.value,
    target_top_torso: Optional[float] = None,
    target_bottom_torso: Optional[float] = None,
) -> Tuple[Image.Image, Tuple[int, int, int, int]]:
    """Smart crop around detected person and resize using high-quality LANCZOS."""
    crop_box = compute_smart_crop_box(
        det=det,
        target_width=target_width,
        target_height=target_height,
        headroom_ratio=headroom_ratio,
        framing_mode=framing_mode,
        target_top_torso=target_top_torso,
        target_bottom_torso=target_bottom_torso,
    )
    cropped = pil_img.crop(crop_box)
    resized = cropped.resize(
        (max(1, int(target_width)), max(1, int(target_height))),
        Image.Resampling.LANCZOS,
    )
    return resized, crop_box


def save_image_output(
    pil_img: Image.Image,
    dest_path: Path,
    jpeg_quality: int = 95,
) -> None:
    """Save PIL Image preserving format cleanly."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    ext = dest_path.suffix.lower()
    if ext in (".jpg", ".jpeg"):
        img_to_save = pil_img.convert("RGB") if pil_img.mode != "RGB" else pil_img
        img_to_save.save(
            dest_path,
            format="JPEG",
            quality=max(50, min(100, int(jpeg_quality))),
            subsampling=0,
            optimize=True,
        )
    elif ext == ".webp":
        img_to_save = pil_img.convert("RGB") if pil_img.mode not in ("RGB", "RGBA") else pil_img
        img_to_save.save(
            dest_path,
            format="WEBP",
            quality=max(50, min(100, int(jpeg_quality))),
            method=6,
        )
    elif ext == ".png":
        pil_img.save(dest_path, format="PNG", optimize=True)
    else:
        pil_img.save(dest_path)


def reserve_unique_dest_path(dest_dir: Path, filename: str, reserved: Optional[set] = None) -> Path:
    """Return a non-colliding destination file path inside dest_dir."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    stem = Path(filename).stem
    suffix = Path(filename).suffix
    candidate = dest_dir / filename
    counter = 1
    while candidate.exists() or (reserved is not None and str(candidate) in reserved):
        candidate = dest_dir / f"{stem}_{counter}{suffix}"
        counter += 1
    if reserved is not None:
        reserved.add(str(candidate))
    return candidate
