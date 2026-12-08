"""Canonical COCO-17 pose feature extraction, standing filter, and yaw estimation."""

from __future__ import annotations

import math
from typing import List, Optional, Tuple

import numpy as np

from app.core.models import (
    ARM_POSE_LABELS,
    ArmPoseAnalysis,
    ArmPoseType,
    FramingMode,
    Keypoint,
    PoseDetection,
    PoseMetrics,
    StandingEvaluation,
)

# COCO-17 indices
NOSE = 0
L_EYE, R_EYE = 1, 2
L_EAR, R_EAR = 3, 4
L_SH, R_SH = 5, 6
L_ELB, R_ELB = 7, 8
L_WRI, R_WRI = 9, 10
L_HIP, R_HIP = 11, 12
L_KNEE, R_KNEE = 13, 14
L_ANK, R_ANK = 15, 16


def _valid(kp: Keypoint, min_conf: float) -> bool:
    return kp.confidence >= min_conf


def _midpoint(
    k1: Keypoint,
    k2: Keypoint,
    min_conf: float,
) -> Optional[Tuple[float, float]]:
    v1 = _valid(k1, min_conf)
    v2 = _valid(k2, min_conf)
    if v1 and v2:
        return ((k1.x + k2.x) * 0.5, (k1.y + k2.y) * 0.5)
    if v1:
        return (k1.x, k1.y)
    if v2:
        return (k2.x, k2.y)
    return None


def _angle_3pts(
    a: Tuple[float, float],
    b: Tuple[float, float],
    c: Tuple[float, float],
) -> float:
    """Return interior angle ABC (in degrees, [0, 180])."""
    ux, uy = a[0] - b[0], a[1] - b[1]
    vx, vy = c[0] - b[0], c[1] - b[1]
    mag_u = math.hypot(ux, uy)
    mag_v = math.hypot(vx, vy)
    if mag_u < 1e-6 or mag_v < 1e-6:
        return 180.0
    cos_val = (ux * vx + uy * vy) / (mag_u * mag_v)
    cos_val = max(-1.0, min(1.0, cos_val))
    return math.degrees(math.acos(cos_val))


def _vertical_tilt_deg(top: Tuple[float, float], bottom: Tuple[float, float]) -> float:
    """Angle in degrees from downward vertical vector (0, 1)."""
    dx = abs(bottom[0] - top[0])
    dy = bottom[1] - top[1]
    if dy <= 1e-6:
        return 90.0 + math.degrees(math.atan2(abs(dy), max(1e-6, dx)))
    return math.degrees(math.atan2(dx, dy))


def evaluate_standing(
    det: PoseDetection,
    min_kp_conf: float = 0.25,
    min_knee_angle: float = 142.0,
    max_torso_tilt: float = 28.0,
    min_body_height_ratio: float = 0.22,
    allow_occluded_ankles: bool = False,
    allow_half_body: bool = False,
) -> StandingEvaluation:
    """Verify whether the detected person is standing upright (full or optional half-body)."""
    kps = det.keypoints
    w = max(1, det.image_width)
    h = max(1, det.image_height)

    sh_mid = _midpoint(kps[L_SH], kps[R_SH], min_kp_conf)
    hip_mid = _midpoint(kps[L_HIP], kps[R_HIP], min_kp_conf)
    knee_mid = _midpoint(kps[L_KNEE], kps[R_KNEE], min_kp_conf)
    ank_mid = _midpoint(kps[L_ANK], kps[R_ANK], min_kp_conf)

    if sh_mid is None:
        return StandingEvaluation(False, "Không thấy vai (ảnh quá sát hoặc không đủ thân người)")
    if hip_mid is None:
        return StandingEvaluation(False, "Không thấy hông (ảnh chân dung cận mặt hoặc quá sát)")

    if hip_mid[1] > h * 1.03:
        return StandingEvaluation(False, "Hông nằm ngoài khung hình (ảnh cận trên)")

    head_y = sh_mid[1]
    for idx in (NOSE, L_EYE, R_EYE):
        if _valid(kps[idx], min_kp_conf):
            head_y = min(head_y, kps[idx].y)

    torso_h = hip_mid[1] - sh_mid[1]
    if torso_h <= h * 0.05:
        return StandingEvaluation(False, "Trục vai-hông không thẳng đứng (có thể đang nằm)")

    torso_tilt = _vertical_tilt_deg(sh_mid, hip_mid)
    if torso_tilt > max_torso_tilt:
        return StandingEvaluation(
            False,
            f"Thân trên nghiêng quá mức ({torso_tilt:.1f}° > {max_torso_tilt:.1f}°)",
            torso_tilt_deg=torso_tilt,
        )

    # Half-body mode: knees may be outside frame; accept if upright torso + hips visible
    knees_in_frame = knee_mid is not None and knee_mid[1] <= h * 1.02
    if not knees_in_frame:
        if not allow_half_body:
            return StandingEvaluation(False, "Không thấy đầu gối (không phải ảnh dáng đứng đầy đủ)")
        visible_body_h = hip_mid[1] - head_y
        body_height_ratio = visible_body_h / float(h)
        if body_height_ratio < min_body_height_ratio:
            return StandingEvaluation(
                False,
                f"Chiều cao nửa thân quá nhỏ ({body_height_ratio:.2f} < {min_body_height_ratio:.2f})",
                torso_tilt_deg=torso_tilt,
                body_height_ratio=body_height_ratio,
                is_half_body_frame=True,
            )
        return StandingEvaluation(
            True,
            "Đạt chuẩn dáng đứng (nửa thân)",
            torso_tilt_deg=torso_tilt,
            body_axis_tilt_deg=torso_tilt,
            body_height_ratio=body_height_ratio,
            is_half_body_frame=True,
        )

    ankles_in_frame = ank_mid is not None and ank_mid[1] <= h * 1.03
    if not ankles_in_frame and not allow_occluded_ankles and not allow_half_body:
        return StandingEvaluation(False, "Không thấy mắt cá chân (bị cắt chân hoặc ảnh nửa người)")

    bottom_pt = ank_mid if ankles_in_frame else knee_mid
    visible_body_h = bottom_pt[1] - head_y
    body_height_ratio = visible_body_h / float(h)
    if body_height_ratio < min_body_height_ratio:
        return StandingEvaluation(
            False,
            f"Chiều cao người quá nhỏ ({body_height_ratio:.2f} < {min_body_height_ratio:.2f})",
            body_height_ratio=body_height_ratio,
        )

    # Check vertical downward ordering: shoulder -> hip -> knee (-> ankle)
    thigh_h = knee_mid[1] - hip_mid[1]
    if thigh_h <= 0:
        return StandingEvaluation(
            False,
            "Đầu gối cao hơn hông (đang ngồi/gập người)",
            body_height_ratio=body_height_ratio,
        )
    if ankles_in_frame and ank_mid is not None and ank_mid[1] <= knee_mid[1]:
        return StandingEvaluation(
            False,
            "Mắt cá cao hơn đầu gối (không ở tư thế đứng)",
            body_height_ratio=body_height_ratio,
        )

    # Thigh vertical elongation check (catches seated poses where thighs are horizontal)
    thigh_vertical_ratio = thigh_h / max(1e-5, torso_h)
    if thigh_vertical_ratio < 0.40:
        return StandingEvaluation(
            False,
            f"Đùi nằm ngang / co chân (tỉ lệ đùi/thân={thigh_vertical_ratio:.2f} < 0.40)",
            body_height_ratio=body_height_ratio,
            thigh_vertical_ratio=thigh_vertical_ratio,
        )

    body_axis_tilt = _vertical_tilt_deg(sh_mid, bottom_pt)
    if body_axis_tilt > max_torso_tilt + 5.0:
        return StandingEvaluation(
            False,
            f"Trục cơ thể nghiêng quá mức ({body_axis_tilt:.1f}°)",
            torso_tilt_deg=torso_tilt,
            body_axis_tilt_deg=body_axis_tilt,
            body_height_ratio=body_height_ratio,
            thigh_vertical_ratio=thigh_vertical_ratio,
        )

    # Hip interior angle (shoulder_mid -> hip_mid -> knee_mid)
    hip_angle = _angle_3pts(sh_mid, hip_mid, knee_mid)
    if hip_angle < 135.0:
        return StandingEvaluation(
            False,
            f"Góc gập hông nhỏ ({hip_angle:.1f}° < 135°, nghi ngờ ngồi/cúi)",
            torso_tilt_deg=torso_tilt,
            body_axis_tilt_deg=body_axis_tilt,
            hip_angle_deg=hip_angle,
            body_height_ratio=body_height_ratio,
            thigh_vertical_ratio=thigh_vertical_ratio,
        )

    # Knee angles (left & right legs)
    left_knee_angle: Optional[float] = None
    right_knee_angle: Optional[float] = None
    if _valid(kps[L_HIP], min_kp_conf) and _valid(kps[L_KNEE], min_kp_conf) and _valid(kps[L_ANK], min_kp_conf):
        left_knee_angle = _angle_3pts(
            (kps[L_HIP].x, kps[L_HIP].y),
            (kps[L_KNEE].x, kps[L_KNEE].y),
            (kps[L_ANK].x, kps[L_ANK].y),
        )
    if _valid(kps[R_HIP], min_kp_conf) and _valid(kps[R_KNEE], min_kp_conf) and _valid(kps[R_ANK], min_kp_conf):
        right_knee_angle = _angle_3pts(
            (kps[R_HIP].x, kps[R_HIP].y),
            (kps[R_KNEE].x, kps[R_KNEE].y),
            (kps[R_ANK].x, kps[R_ANK].y),
        )

    valid_knees = [a for a in (left_knee_angle, right_knee_angle) if a is not None]
    if valid_knees:
        max_knee = max(valid_knees)
        min_knee = min(valid_knees)
        if max_knee < min_knee_angle:
            return StandingEvaluation(
                False,
                f"Khớp gối gập ({max_knee:.1f}° < {min_knee_angle:.1f}°)",
                torso_tilt_deg=torso_tilt,
                body_axis_tilt_deg=body_axis_tilt,
                left_knee_angle_deg=left_knee_angle,
                right_knee_angle_deg=right_knee_angle,
                hip_angle_deg=hip_angle,
                body_height_ratio=body_height_ratio,
                thigh_vertical_ratio=thigh_vertical_ratio,
            )
        if len(valid_knees) == 2 and min_knee < max(110.0, min_knee_angle - 25.0):
            return StandingEvaluation(
                False,
                f"Một chân gập quá sâu ({min_knee:.1f}°)",
                torso_tilt_deg=torso_tilt,
                body_axis_tilt_deg=body_axis_tilt,
                left_knee_angle_deg=left_knee_angle,
                right_knee_angle_deg=right_knee_angle,
                hip_angle_deg=hip_angle,
                body_height_ratio=body_height_ratio,
                thigh_vertical_ratio=thigh_vertical_ratio,
            )

    return StandingEvaluation(
        True,
        "Đạt chuẩn dáng đứng" if ankles_in_frame else "Đạt chuẩn dáng đứng (3/4 thân)",
        torso_tilt_deg=torso_tilt,
        body_axis_tilt_deg=body_axis_tilt,
        left_knee_angle_deg=left_knee_angle,
        right_knee_angle_deg=right_knee_angle,
        hip_angle_deg=hip_angle,
        body_height_ratio=body_height_ratio,
        thigh_vertical_ratio=thigh_vertical_ratio,
        is_half_body_frame=not ankles_in_frame,
    )


def compute_body_yaw_and_frontness(
    det: PoseDetection,
    min_kp_conf: float = 0.25,
) -> Tuple[float, float]:
    """Return (body_yaw_score in [-1, 1], shoulder_width_ratio = sh_width / torso_h)."""
    kps = det.keypoints
    l_sh, r_sh = kps[L_SH], kps[R_SH]
    nose = kps[NOSE]
    sh_mid = _midpoint(l_sh, r_sh, min_kp_conf)
    hip_mid = _midpoint(kps[L_HIP], kps[R_HIP], min_kp_conf)

    torso_h = (
        abs(hip_mid[1] - sh_mid[1])
        if (sh_mid is not None and hip_mid is not None)
        else float(det.image_height) * 0.25
    )
    torso_h = max(12.0, torso_h)

    both_sh = _valid(l_sh, min_kp_conf) and _valid(r_sh, min_kp_conf)
    sh_width = abs(l_sh.x - r_sh.x) if both_sh else torso_h * 0.40
    sh_width_ratio = sh_width / torso_h

    body_signals: List[Tuple[float, float]] = []

    # 1. 3D shoulder depth yaw (MediaPipe z: negative = closer to camera)
    if both_sh and (abs(l_sh.z) > 1e-6 or abs(r_sh.z) > 1e-6):
        dz = l_sh.z - r_sh.z
        dx_norm = max(0.03, sh_width / float(max(1, det.image_width)))
        yaw_3d = math.sin(math.atan2(dz, dx_norm))
        body_signals.append((max(-1.0, min(1.0, yaw_3d)), 0.55))

    # 2. Nose horizontal offset relative to shoulder midpoint scaled by torso height
    if _valid(nose, min_kp_conf) and sh_mid is not None:
        nose_sh_off = (nose.x - sh_mid[0]) / (torso_h * 0.36)
        body_signals.append((max(-1.0, min(1.0, nose_sh_off)), 0.35))

    # 3. Shoulder-to-hip horizontal twist
    if sh_mid is not None and hip_mid is not None:
        twist = (sh_mid[0] - hip_mid[0]) / (torso_h * 0.35)
        body_signals.append((max(-1.0, min(1.0, twist)), 0.15))

    if body_signals:
        tw = sum(w for _, w in body_signals)
        body_yaw = sum(v * w for v, w in body_signals) / max(1e-6, tw)
    else:
        body_yaw = 0.0

    # If shoulders are noticeably narrowed (< 0.54 * torso_h), amplify turn magnitude
    # so angled-body + camera-looking-head poses do not sneak into 'center'
    if sh_width_ratio < 0.54:
        turn_mag = min(1.0, max(abs(body_yaw), (0.56 - sh_width_ratio) * 1.9))
        sign = 1.0 if body_yaw >= 0.0 else -1.0
        if abs(body_yaw) < 0.04:
            # Fallback direction from ear/eye/elbow offset
            l_ear, r_ear = kps[L_EAR], kps[R_EAR]
            if _valid(l_ear, min_kp_conf) and not _valid(r_ear, min_kp_conf):
                sign = -1.0 if l_ear.x > nose.x else 1.0
            elif _valid(r_ear, min_kp_conf) and not _valid(l_ear, min_kp_conf):
                sign = -1.0 if r_ear.x > nose.x else 1.0
        body_yaw = sign * turn_mag

    return float(max(-1.0, min(1.0, body_yaw))), float(sh_width_ratio)


def compute_yaw_score(det: PoseDetection, min_kp_conf: float = 0.25) -> float:
    """Compute signed yaw score in [-1.0, +1.0] combining head yaw and body/shoulder yaw."""
    kps = det.keypoints
    nose = kps[NOSE]
    l_sh, r_sh = kps[L_SH], kps[R_SH]
    l_eye, r_eye = kps[L_EYE], kps[R_EYE]
    l_ear, r_ear = kps[L_EAR], kps[R_EAR]

    sh_mid = _midpoint(l_sh, r_sh, min_kp_conf)
    hip_mid = _midpoint(kps[L_HIP], kps[R_HIP], min_kp_conf)

    torso_h = (
        abs(hip_mid[1] - sh_mid[1])
        if (sh_mid is not None and hip_mid is not None)
        else float(det.image_height) * 0.25
    )
    torso_h = max(10.0, torso_h)

    sh_width = (
        abs(l_sh.x - r_sh.x)
        if (_valid(l_sh, min_kp_conf) and _valid(r_sh, min_kp_conf))
        else torso_h * 0.45
    )
    yaw_scale = max(sh_width, torso_h * 0.42)

    signals: List[Tuple[float, float]] = []

    if _valid(nose, min_kp_conf) and sh_mid is not None:
        nose_sh_offset = (nose.x - sh_mid[0]) / (yaw_scale * 0.52)
        signals.append((max(-1.0, min(1.0, nose_sh_offset)), 0.45))

    ear_l_ok = _valid(l_ear, min_kp_conf)
    ear_r_ok = _valid(r_ear, min_kp_conf)
    if _valid(nose, min_kp_conf):
        if ear_l_ok and ear_r_ok:
            ear_mid_x = (l_ear.x + r_ear.x) * 0.5
            ear_span = max(abs(l_ear.x - r_ear.x), torso_h * 0.18)
            ear_offset = (nose.x - ear_mid_x) / (ear_span * 0.55)
            signals.append((max(-1.0, min(1.0, ear_offset)), 0.30))
        elif ear_l_ok and not ear_r_ok:
            dx = nose.x - l_ear.x
            mag = min(1.0, abs(dx) / (torso_h * 0.18))
            signals.append((math.copysign(max(0.45, mag), dx), 0.38))
        elif ear_r_ok and not ear_l_ok:
            dx = nose.x - r_ear.x
            mag = min(1.0, abs(dx) / (torso_h * 0.18))
            signals.append((math.copysign(max(0.45, mag), dx), 0.38))

    eye_l_ok = _valid(l_eye, min_kp_conf)
    eye_r_ok = _valid(r_eye, min_kp_conf)
    if _valid(nose, min_kp_conf):
        if eye_l_ok and eye_r_ok:
            eye_mid_x = (l_eye.x + r_eye.x) * 0.5
            eye_span = max(abs(l_eye.x - r_eye.x), torso_h * 0.12)
            eye_offset = (nose.x - eye_mid_x) / (eye_span * 0.65)
            signals.append((max(-1.0, min(1.0, eye_offset)), 0.20))
        elif eye_l_ok and not eye_r_ok:
            dx = nose.x - l_eye.x
            signals.append((math.copysign(0.65, dx), 0.25))
        elif eye_r_ok and not eye_l_ok:
            dx = nose.x - r_eye.x
            signals.append((math.copysign(0.65, dx), 0.25))

    head_yaw = (
        sum(val * w for val, w in signals) / max(1e-6, sum(w for _, w in signals))
        if signals
        else 0.0
    )

    body_yaw, sh_width_ratio = compute_body_yaw_and_frontness(det, min_kp_conf=min_kp_conf)
    # Blend head yaw and body/shoulder yaw, giving body turn strong authority when torso is angled
    if sh_width_ratio < 0.54 or abs(body_yaw) > abs(head_yaw):
        combined = 0.35 * head_yaw + 0.65 * body_yaw
    else:
        combined = 0.55 * head_yaw + 0.45 * body_yaw
    return float(max(-1.0, min(1.0, combined)))


def detect_arm_pose(det: PoseDetection, min_kp_conf: float = 0.25) -> ArmPoseAnalysis:
    """Classify upper-body arm posture (crossed arms, hands on hips, raised, relaxed)."""
    kps = det.keypoints
    l_sh, r_sh = kps[L_SH], kps[R_SH]
    l_elb, r_elb = kps[L_ELB], kps[R_ELB]
    l_wri, r_wri = kps[L_WRI], kps[R_WRI]
    l_hip, r_hip = kps[L_HIP], kps[R_HIP]

    sh_mid = _midpoint(l_sh, r_sh, min_kp_conf)
    hip_mid = _midpoint(l_hip, r_hip, min_kp_conf)
    if sh_mid is None:
        return ArmPoseAnalysis(
            ArmPoseType.UNKNOWN.value,
            ARM_POSE_LABELS[ArmPoseType.UNKNOWN.value],
            confidence=0.0,
        )

    torso_h = (
        max(20.0, abs(hip_mid[1] - sh_mid[1]))
        if hip_mid is not None
        else max(20.0, float(det.image_height) * 0.28)
    )
    sh_w = (
        max(15.0, abs(l_sh.x - r_sh.x))
        if (_valid(l_sh, min_kp_conf) and _valid(r_sh, min_kp_conf))
        else torso_h * 0.45
    )

    l_elb_ang: Optional[float] = None
    r_elb_ang: Optional[float] = None
    if _valid(l_sh, min_kp_conf) and _valid(l_elb, min_kp_conf) and _valid(l_wri, min_kp_conf):
        l_elb_ang = _angle_3pts((l_sh.x, l_sh.y), (l_elb.x, l_elb.y), (l_wri.x, l_wri.y))
    if _valid(r_sh, min_kp_conf) and _valid(r_elb, min_kp_conf) and _valid(r_wri, min_kp_conf):
        r_elb_ang = _angle_3pts((r_sh.x, r_sh.y), (r_elb.x, r_elb.y), (r_wri.x, r_wri.y))

    both_wrists = _valid(l_wri, min_kp_conf) and _valid(r_wri, min_kp_conf)
    both_elbows = _valid(l_elb, min_kp_conf) and _valid(r_elb, min_kp_conf)

    # 1. Crossed arms (Khoanh tay)
    wrists_crossed = False
    if both_wrists and both_elbows:
        elb_sign = l_elb.x - r_elb.x
        wri_sign = l_wri.x - r_wri.x
        wrists_crossed = (elb_sign * wri_sign) <= 0.0
        d_lw_re = math.hypot(l_wri.x - r_elb.x, l_wri.y - r_elb.y) / max(15.0, sh_w)
        d_rw_le = math.hypot(r_wri.x - l_elb.x, r_wri.y - l_elb.y) / max(15.0, sh_w)
        wri_in_chest = (
            (sh_mid[1] + 0.05 * torso_h <= l_wri.y <= sh_mid[1] + 1.05 * torso_h)
            and (sh_mid[1] + 0.05 * torso_h <= r_wri.y <= sh_mid[1] + 1.05 * torso_h)
        )
        bent_ok = (
            (l_elb_ang is not None and l_elb_ang <= 135.0)
            and (r_elb_ang is not None and r_elb_ang <= 135.0)
        )
        close_to_opp_arm = (d_lw_re <= 0.85 and d_rw_le <= 0.85) or min(d_lw_re, d_rw_le) <= 0.55
        near_midline = (
            abs(l_wri.x - sh_mid[0]) <= 0.45 * sh_w
            and abs(r_wri.x - sh_mid[0]) <= 0.45 * sh_w
        )
        if wri_in_chest and bent_ok and (wrists_crossed or close_to_opp_arm or near_midline):
            return ArmPoseAnalysis(
                ArmPoseType.CROSSED_ARMS.value,
                ARM_POSE_LABELS[ArmPoseType.CROSSED_ARMS.value],
                confidence=0.92 if wrists_crossed else 0.80,
                left_elbow_angle_deg=l_elb_ang,
                right_elbow_angle_deg=r_elb_ang,
                wrists_crossed=wrists_crossed,
            )

    # 2. Raised arms (Giơ tay)
    raised_l = _valid(l_wri, min_kp_conf) and l_wri.y < sh_mid[1] - 0.05 * torso_h
    raised_r = _valid(r_wri, min_kp_conf) and r_wri.y < sh_mid[1] - 0.05 * torso_h
    if raised_l or raised_r:
        return ArmPoseAnalysis(
            ArmPoseType.RAISED_ARMS.value,
            ARM_POSE_LABELS[ArmPoseType.RAISED_ARMS.value],
            confidence=0.88,
            left_elbow_angle_deg=l_elb_ang,
            right_elbow_angle_deg=r_elb_ang,
            wrists_crossed=wrists_crossed,
        )

    # 3. Hands on hips (Chống hông)
    if hip_mid is not None:
        on_hip_l = (
            _valid(l_wri, min_kp_conf)
            and _valid(l_hip, min_kp_conf)
            and _valid(l_elb, min_kp_conf)
            and math.hypot(l_wri.x - l_hip.x, l_wri.y - l_hip.y) < 0.45 * torso_h
            and (l_elb_ang is not None and 60.0 <= l_elb_ang <= 145.0)
            and abs(l_elb.x - sh_mid[0]) > abs(l_wri.x - sh_mid[0]) + 0.08 * sh_w
        )
        on_hip_r = (
            _valid(r_wri, min_kp_conf)
            and _valid(r_hip, min_kp_conf)
            and _valid(r_elb, min_kp_conf)
            and math.hypot(r_wri.x - r_hip.x, r_wri.y - r_hip.y) < 0.45 * torso_h
            and (r_elb_ang is not None and 60.0 <= r_elb_ang <= 145.0)
            and abs(r_elb.x - sh_mid[0]) > abs(r_wri.x - sh_mid[0]) + 0.08 * sh_w
        )
        if on_hip_l or on_hip_r:
            return ArmPoseAnalysis(
                ArmPoseType.HANDS_ON_HIPS.value,
                ARM_POSE_LABELS[ArmPoseType.HANDS_ON_HIPS.value],
                confidence=0.85 if (on_hip_l and on_hip_r) else 0.72,
                left_elbow_angle_deg=l_elb_ang,
                right_elbow_angle_deg=r_elb_ang,
                wrists_crossed=wrists_crossed,
            )

    # 4. Bent in front vs Relaxed arms down
    bent_count = sum(1 for a in (l_elb_ang, r_elb_ang) if a is not None and a < 135.0)
    straight_count = sum(1 for a in (l_elb_ang, r_elb_ang) if a is not None and a >= 140.0)
    if bent_count >= 1 and straight_count == 0:
        return ArmPoseAnalysis(
            ArmPoseType.BENT_IN_FRONT.value,
            ARM_POSE_LABELS[ArmPoseType.BENT_IN_FRONT.value],
            confidence=0.70,
            left_elbow_angle_deg=l_elb_ang,
            right_elbow_angle_deg=r_elb_ang,
            wrists_crossed=wrists_crossed,
        )
    if straight_count >= 1:
        return ArmPoseAnalysis(
            ArmPoseType.ARMS_DOWN.value,
            ARM_POSE_LABELS[ArmPoseType.ARMS_DOWN.value],
            confidence=0.82,
            left_elbow_angle_deg=l_elb_ang,
            right_elbow_angle_deg=r_elb_ang,
            wrists_crossed=wrists_crossed,
        )

    return ArmPoseAnalysis(
        ArmPoseType.UNKNOWN.value,
        ARM_POSE_LABELS[ArmPoseType.UNKNOWN.value],
        confidence=0.0,
        left_elbow_angle_deg=l_elb_ang,
        right_elbow_angle_deg=r_elb_ang,
        wrists_crossed=wrists_crossed,
    )


def compute_framing_metrics(
    det: PoseDetection,
    min_kp_conf: float = 0.25,
) -> Tuple[Optional[float], Optional[float], str]:
    """Measure sample/image framing (top_torso above shoulders, bottom_torso below shoulders, style)."""
    kps = det.keypoints
    h = float(max(1, det.image_height))
    sh_mid = _midpoint(kps[L_SH], kps[R_SH], min_kp_conf)
    hip_mid = _midpoint(kps[L_HIP], kps[R_HIP], min_kp_conf)
    knee_mid = _midpoint(kps[L_KNEE], kps[R_KNEE], min_kp_conf)
    ank_mid = _midpoint(kps[L_ANK], kps[R_ANK], min_kp_conf)

    if sh_mid is None or hip_mid is None:
        return (None, None, FramingMode.HALF_BODY.value)

    torso_h = max(15.0, abs(hip_mid[1] - sh_mid[1]))
    top_torso = max(0.65, min(1.35, sh_mid[1] / torso_h))
    ank_ok = ank_mid is not None and ank_mid[1] <= h * 1.02
    knee_ok = knee_mid is not None and knee_mid[1] <= h * 1.02

    if ank_ok:
        bottom_torso = max(2.4, (min(h, det.bbox[3]) - sh_mid[1]) / torso_h)
        return (top_torso, min(3.8, bottom_torso), FramingMode.FULL_BODY.value)
    if knee_ok:
        bottom_torso = max(1.65, (min(h, det.bbox[3]) - sh_mid[1]) / torso_h)
        return (top_torso, min(2.6, bottom_torso), FramingMode.THREE_QUARTER.value)

    bottom_torso = max(0.95, (min(h, max(det.bbox[3], hip_mid[1])) - sh_mid[1]) / torso_h)
    return (top_torso, min(1.70, bottom_torso), FramingMode.HALF_BODY.value)


def extract_pose_metrics(
    det: PoseDetection,
    min_kp_conf: float = 0.25,
    min_knee_angle: float = 142.0,
    max_torso_tilt: float = 28.0,
    min_body_height_ratio: float = 0.22,
    allow_occluded_ankles: bool = False,
    allow_half_body: bool = False,
) -> PoseMetrics:
    """Compute standing evaluation, arm posture, yaw score, framing, and 48D feature vector."""
    standing = evaluate_standing(
        det,
        min_kp_conf=min_kp_conf,
        min_knee_angle=min_knee_angle,
        max_torso_tilt=max_torso_tilt,
        min_body_height_ratio=min_body_height_ratio,
        allow_occluded_ankles=allow_occluded_ankles,
        allow_half_body=allow_half_body,
    )
    yaw_score = compute_yaw_score(det, min_kp_conf=min_kp_conf)
    body_yaw_score, sh_width_ratio_raw = compute_body_yaw_and_frontness(
        det, min_kp_conf=min_kp_conf
    )
    arm_pose = detect_arm_pose(det, min_kp_conf=min_kp_conf)
    framing_top_torso, framing_bottom_torso, framing_style = compute_framing_metrics(
        det, min_kp_conf=min_kp_conf
    )

    kps = det.keypoints
    sh_mid = _midpoint(kps[L_SH], kps[R_SH], min_kp_conf)
    hip_mid = _midpoint(kps[L_HIP], kps[R_HIP], min_kp_conf)
    ank_mid = _midpoint(kps[L_ANK], kps[R_ANK], min_kp_conf)

    # Origin at hip midpoint (fallback to shoulder midpoint or bbox center)
    if hip_mid is not None:
        ox, oy = hip_mid
    elif sh_mid is not None:
        ox, oy = sh_mid
    else:
        ox = (det.bbox[0] + det.bbox[2]) * 0.5
        oy = (det.bbox[1] + det.bbox[3]) * 0.5

    # Scale by torso height (fallback to bbox height * 0.35)
    if sh_mid is not None and hip_mid is not None:
        scale = max(10.0, math.hypot(hip_mid[0] - sh_mid[0], hip_mid[1] - sh_mid[1]))
    elif sh_mid is not None and ank_mid is not None:
        scale = max(10.0, math.hypot(ank_mid[0] - sh_mid[0], ank_mid[1] - sh_mid[1]) * 0.35)
    else:
        scale = max(10.0, (det.bbox[3] - det.bbox[1]) * 0.35)

    norm_kps: List[Tuple[float, float, float]] = []
    coord_features: List[float] = []
    for kp in kps:
        if _valid(kp, min_kp_conf):
            nx = max(-3.0, min(3.0, (kp.x - ox) / scale))
            ny = max(-3.0, min(3.0, (kp.y - oy) / scale))
            norm_kps.append((nx, ny, kp.confidence))
            coord_features.extend([nx, ny])
        else:
            norm_kps.append((0.0, 0.0, 0.0))
            coord_features.extend([0.0, 0.0])

    # 8 base geometric & angular features
    l_knee = (standing.left_knee_angle_deg or 175.0) / 180.0
    r_knee = (standing.right_knee_angle_deg or 175.0) / 180.0
    l_elbow = arm_pose.left_elbow_angle_deg if arm_pose.left_elbow_angle_deg is not None else 170.0
    r_elbow = arm_pose.right_elbow_angle_deg if arm_pose.right_elbow_angle_deg is not None else 170.0

    sh_width_ratio = 0.45
    if _valid(kps[L_SH], min_kp_conf) and _valid(kps[R_SH], min_kp_conf):
        sh_width_ratio = min(1.5, abs(kps[L_SH].x - kps[R_SH].x) / scale)

    hip_angle_norm = (standing.hip_angle_deg or 175.0) / 180.0
    signed_tilt = 0.0
    if sh_mid is not None and hip_mid is not None:
        signed_tilt = max(-1.0, min(1.0, (hip_mid[0] - sh_mid[0]) / scale))

    geom_features = [
        yaw_score,
        signed_tilt,
        l_knee,
        r_knee,
        l_elbow / 180.0,
        r_elbow / 180.0,
        sh_width_ratio,
        hip_angle_norm,
    ]

    # 6 arm-posture features to separate crossed arms vs hands on hips vs relaxed arms
    sh_px = max(10.0, sh_width_ratio * scale)
    lw_re_dist = 1.2
    rw_le_dist = 1.2
    if _valid(kps[L_WRI], min_kp_conf) and _valid(kps[R_ELB], min_kp_conf):
        lw_re_dist = min(2.0, math.hypot(kps[L_WRI].x - kps[R_ELB].x, kps[L_WRI].y - kps[R_ELB].y) / sh_px)
    if _valid(kps[R_WRI], min_kp_conf) and _valid(kps[L_ELB], min_kp_conf):
        rw_le_dist = min(2.0, math.hypot(kps[R_WRI].x - kps[L_ELB].x, kps[R_WRI].y - kps[L_ELB].y) / sh_px)

    lw_hip_dist = 1.0
    rw_hip_dist = 1.0
    if _valid(kps[L_WRI], min_kp_conf) and _valid(kps[L_HIP], min_kp_conf):
        lw_hip_dist = min(2.0, math.hypot(kps[L_WRI].x - kps[L_HIP].x, kps[L_WRI].y - kps[L_HIP].y) / scale)
    if _valid(kps[R_WRI], min_kp_conf) and _valid(kps[R_HIP], min_kp_conf):
        rw_hip_dist = min(2.0, math.hypot(kps[R_WRI].x - kps[R_HIP].x, kps[R_WRI].y - kps[R_HIP].y) / scale)

    arm_code_map = {
        ArmPoseType.CROSSED_ARMS.value: 1.0,
        ArmPoseType.HANDS_ON_HIPS.value: 0.6,
        ArmPoseType.RAISED_ARMS.value: -1.0,
        ArmPoseType.BENT_IN_FRONT.value: 0.3,
        ArmPoseType.ARMS_DOWN.value: -0.5,
        ArmPoseType.UNKNOWN.value: 0.0,
    }
    arm_features = [
        1.0 if arm_pose.wrists_crossed else 0.0,
        lw_re_dist,
        rw_le_dist,
        lw_hip_dist,
        rw_hip_dist,
        arm_code_map.get(arm_pose.arm_pose, 0.0),
    ]

    full_vec = coord_features + geom_features + arm_features
    arr = np.array(full_vec, dtype=np.float32)
    norm = float(np.linalg.norm(arr))
    if norm > 1e-6:
        arr = arr / norm

    return PoseMetrics(
        yaw_score=yaw_score,
        standing=standing,
        arm_pose=arm_pose,
        feature_vector=[float(x) for x in arr.tolist()],
        keypoints_normalized=norm_kps,
        body_yaw_score=body_yaw_score,
        shoulder_width_ratio=sh_width_ratio_raw,
        framing_top_torso=framing_top_torso,
        framing_bottom_torso=framing_bottom_torso,
        framing_style=framing_style,
    )
