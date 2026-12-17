"""Procedural Shadow-Fight-style stickman skeleton and keyframe pose interpolation.

Zero pygame imports: given fighter state, returns 2D world coordinates for all
skeleton joints by interpolating between martial-arts keyframe pose dictionaries.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Mapping

from arena import (
    ACTION_BLAST,
    ACTION_HEAVY,
    ACTION_LIGHT,
    ACTION_SWEEP,
    ACTION_ULTIMATE,
    DASH_FRAMES,
    FighterState,
    GETUP_FRAMES,
    KNOCKDOWN_FRAMES,
    MOVE_SPECS,
)

# Segment lengths (sum matches ~92 px fighter height)
TORSO_LEN = 26.0
NECK_LEN = 7.0
HEAD_OFFSET = 9.0
HEAD_RADIUS = 9.5
SHOULDER_SPREAD = 4.5
UPPER_ARM_LEN = 18.0
FOREARM_LEN = 17.0
THIGH_LEN = 21.0
SHIN_LEN = 21.0


@dataclass(frozen=True)
class SkeletonPose:
    """2D joint positions for drawing a stickman silhouette."""

    anim_name: str
    head: tuple[float, float]
    head_radius: float
    neck: tuple[float, float]
    chest: tuple[float, float]
    hips: tuple[float, float]
    l_shoulder: tuple[float, float]
    r_shoulder: tuple[float, float]
    l_elbow: tuple[float, float]
    r_elbow: tuple[float, float]
    l_hand: tuple[float, float]
    r_hand: tuple[float, float]
    l_knee: tuple[float, float]
    r_knee: tuple[float, float]
    l_foot: tuple[float, float]
    r_foot: tuple[float, float]


# Pose dict keys:
# hip_h: height of hips above feet y
# hip_dx: horizontal offset of hips in facing direction
# torso_lean: degrees from straight up (+ forward, - back)
# head_tilt: extra degrees on head
# f_uarm, f_farm: front arm (toward opp) upper/forearm angles (0=down, +90=forward, 180=up)
# b_uarm, b_farm: back arm angles
# f_thigh, f_shin: front leg angles
# b_thigh, b_shin: back leg angles
PoseDict = dict[str, float]

POSES: dict[str, PoseDict] = {
    "idle_a": {
        "hip_h": 41.0, "hip_dx": 0.0, "torso_lean": 10.0, "head_tilt": 2.0,
        "f_uarm": 42.0, "f_farm": 122.0, "b_uarm": 20.0, "b_farm": 105.0,
        "f_thigh": 22.0, "f_shin": 4.0, "b_thigh": -24.0, "b_shin": -16.0,
    },
    "idle_b": {
        "hip_h": 39.0, "hip_dx": 1.0, "torso_lean": 13.0, "head_tilt": 4.0,
        "f_uarm": 46.0, "f_farm": 126.0, "b_uarm": 24.0, "b_farm": 110.0,
        "f_thigh": 25.0, "f_shin": 5.0, "b_thigh": -26.0, "b_shin": -18.0,
    },
    "walk_a": {
        "hip_h": 40.0, "hip_dx": 2.0, "torso_lean": 16.0, "head_tilt": 0.0,
        "f_uarm": 35.0, "f_farm": 115.0, "b_uarm": -12.0, "b_farm": 85.0,
        "f_thigh": 34.0, "f_shin": 12.0, "b_thigh": -32.0, "b_shin": -22.0,
    },
    "walk_b": {
        "hip_h": 42.0, "hip_dx": 2.0, "torso_lean": 12.0, "head_tilt": 0.0,
        "f_uarm": -8.0, "f_farm": 92.0, "b_uarm": 38.0, "b_farm": 118.0,
        "f_thigh": -24.0, "f_shin": -12.0, "b_thigh": 32.0, "b_shin": 16.0,
    },
    "crouch": {
        "hip_h": 24.0, "hip_dx": -2.0, "torso_lean": 22.0, "head_tilt": -5.0,
        "f_uarm": 55.0, "f_farm": 148.0, "b_uarm": 38.0, "b_farm": 136.0,
        "f_thigh": 64.0, "f_shin": -8.0, "b_thigh": -52.0, "b_shin": -8.0,
    },
    "jump_rise": {
        "hip_h": 34.0, "hip_dx": 2.0, "torso_lean": 15.0, "head_tilt": -4.0,
        "f_uarm": 65.0, "f_farm": 145.0, "b_uarm": -45.0, "b_farm": 30.0,
        "f_thigh": 74.0, "f_shin": -18.0, "b_thigh": 28.0, "b_shin": -55.0,
    },
    "jump_fall": {
        "hip_h": 38.0, "hip_dx": 0.0, "torso_lean": 18.0, "head_tilt": 5.0,
        "f_uarm": 48.0, "f_farm": 128.0, "b_uarm": -25.0, "b_farm": 75.0,
        "f_thigh": 38.0, "f_shin": -10.0, "b_thigh": -18.0, "b_shin": -32.0,
    },
    "jab_windup": {
        "hip_h": 40.0, "hip_dx": -4.0, "torso_lean": 4.0, "head_tilt": 2.0,
        "f_uarm": 10.0, "f_farm": 105.0, "b_uarm": -30.0, "b_farm": 65.0,
        "f_thigh": 24.0, "f_shin": 4.0, "b_thigh": -26.0, "b_shin": -18.0,
    },
    "jab_hit": {
        "hip_h": 40.0, "hip_dx": 8.0, "torso_lean": 24.0, "head_tilt": -4.0,
        "f_uarm": 92.0, "f_farm": 90.0, "b_uarm": -22.0, "b_farm": 88.0,
        "f_thigh": 32.0, "f_shin": 6.0, "b_thigh": -34.0, "b_shin": -26.0,
    },
    "kick_windup": {
        "hip_h": 41.0, "hip_dx": -6.0, "torso_lean": -12.0, "head_tilt": 8.0,
        "f_uarm": 35.0, "f_farm": 115.0, "b_uarm": -40.0, "b_farm": 55.0,
        "f_thigh": 82.0, "f_shin": -15.0, "b_thigh": -8.0, "b_shin": -4.0,
    },
    "kick_hit": {
        "hip_h": 42.0, "hip_dx": 6.0, "torso_lean": -24.0, "head_tilt": 16.0,
        "f_uarm": -28.0, "f_farm": 75.0, "b_uarm": 35.0, "b_farm": 118.0,
        "f_thigh": 108.0, "f_shin": 102.0, "b_thigh": -10.0, "b_shin": -6.0,
    },
    "sweep_windup": {
        "hip_h": 26.0, "hip_dx": -4.0, "torso_lean": 18.0, "head_tilt": 0.0,
        "f_uarm": 20.0, "f_farm": 90.0, "b_uarm": -35.0, "b_farm": -20.0,
        "f_thigh": 45.0, "f_shin": -35.0, "b_thigh": -45.0, "b_shin": -10.0,
    },
    "sweep_hit": {
        "hip_h": 16.0, "hip_dx": 6.0, "torso_lean": -28.0, "head_tilt": 16.0,
        "f_uarm": 32.0, "f_farm": 105.0, "b_uarm": -42.0, "b_farm": -30.0,
        "f_thigh": 86.0, "f_shin": 82.0, "b_thigh": -45.0, "b_shin": -75.0,
    },
    "block": {
        "hip_h": 39.0, "hip_dx": -3.0, "torso_lean": 6.0, "head_tilt": 6.0,
        "f_uarm": 58.0, "f_farm": 152.0, "b_uarm": 42.0, "b_farm": 144.0,
        "f_thigh": 24.0, "f_shin": 2.0, "b_thigh": -26.0, "b_shin": -14.0,
    },
    "dash": {
        "hip_h": 36.0, "hip_dx": 10.0, "torso_lean": 38.0, "head_tilt": -10.0,
        "f_uarm": -48.0, "f_farm": -10.0, "b_uarm": -62.0, "b_farm": -25.0,
        "f_thigh": 46.0, "f_shin": 12.0, "b_thigh": -48.0, "b_shin": -40.0,
    },
    "hit": {
        "hip_h": 39.0, "hip_dx": -6.0, "torso_lean": -24.0, "head_tilt": -22.0,
        "f_uarm": 15.0, "f_farm": 85.0, "b_uarm": -45.0, "b_farm": 30.0,
        "f_thigh": 18.0, "f_shin": -8.0, "b_thigh": -28.0, "b_shin": -22.0,
    },
    "knockdown": {
        "hip_h": 9.0, "hip_dx": -14.0, "torso_lean": -84.0, "head_tilt": -10.0,
        "f_uarm": -65.0, "f_farm": -25.0, "b_uarm": -95.0, "b_farm": -70.0,
        "f_thigh": 72.0, "f_shin": 65.0, "b_thigh": 88.0, "b_shin": 84.0,
    },
    "getup": {
        "hip_h": 24.0, "hip_dx": -4.0, "torso_lean": 28.0, "head_tilt": -8.0,
        "f_uarm": 35.0, "f_farm": 20.0, "b_uarm": -28.0, "b_farm": 15.0,
        "f_thigh": 56.0, "f_shin": 0.0, "b_thigh": -40.0, "b_shin": -32.0,
    },
    "blast_cast": {
        "hip_h": 39.0, "hip_dx": 4.0, "torso_lean": 22.0, "head_tilt": -4.0,
        "f_uarm": 90.0, "f_farm": 92.0, "b_uarm": 84.0, "b_farm": 88.0,
        "f_thigh": 28.0, "f_shin": 6.0, "b_thigh": -30.0, "b_shin": -20.0,
    },
    "ult_windup": {
        "hip_h": 26.0, "hip_dx": -4.0, "torso_lean": 28.0, "head_tilt": -6.0,
        "f_uarm": -35.0, "f_farm": 50.0, "b_uarm": -55.0, "b_farm": 25.0,
        "f_thigh": 58.0, "f_shin": -15.0, "b_thigh": -45.0, "b_shin": -20.0,
    },
    "ult_spin": {
        "hip_h": 54.0, "hip_dx": 6.0, "torso_lean": -22.0, "head_tilt": 14.0,
        "f_uarm": 135.0, "f_farm": 150.0, "b_uarm": -110.0, "b_farm": -70.0,
        "f_thigh": 106.0, "f_shin": 102.0, "b_thigh": 42.0, "b_shin": -38.0,
    },
    "win": {
        "hip_h": 42.0, "hip_dx": 0.0, "torso_lean": -4.0, "head_tilt": 4.0,
        "f_uarm": 148.0, "f_farm": 168.0, "b_uarm": -22.0, "b_farm": 70.0,
        "f_thigh": 16.0, "f_shin": 4.0, "b_thigh": -18.0, "b_shin": -10.0,
    },
}


def _lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * max(0.0, min(1.0, t))


def _lerp_pose(p1: Mapping[str, float], p2: Mapping[str, float], t: float) -> PoseDict:
    return {k: _lerp(p1[k], p2[k], t) for k in p1}


def _select_pose(
    f: FighterState,
    frame_count: int,
    is_ko: bool,
    is_winner: bool,
) -> tuple[str, PoseDict]:
    """Choose animation name and interpolated PoseDict for the fighter's current state."""
    if is_ko or f.hp <= 0:
        return "ko", POSES["knockdown"]

    if is_winner:
        t = 0.5 + 0.5 * math.sin(frame_count * 0.12)
        return "win", _lerp_pose(POSES["idle_a"], POSES["win"], 0.8 + 0.2 * t)

    if f.knockdown_frames > 0:
        prog = 1.0 - (f.knockdown_frames / float(KNOCKDOWN_FRAMES))
        t = min(1.0, prog * 3.0)
        return "knockdown", _lerp_pose(POSES["hit"], POSES["knockdown"], t)

    if f.getup_frames > 0:
        prog = 1.0 - (f.getup_frames / float(GETUP_FRAMES))
        if prog < 0.5:
            return "getup", _lerp_pose(POSES["knockdown"], POSES["getup"], prog * 2.0)
        return "getup", _lerp_pose(POSES["getup"], POSES["idle_a"], (prog - 0.5) * 2.0)

    if f.hitstun_frames > 0:
        return "hit", POSES["hit"]

    if f.dash_frames > 0:
        prog = 1.0 - (f.dash_frames / float(DASH_FRAMES))
        if prog < 0.3:
            return "dash", _lerp_pose(POSES["idle_a"], POSES["dash"], prog / 0.3)
        return "dash", POSES["dash"]

    if f.attacking and f.attack_type in MOVE_SPECS:
        spec = MOVE_SPECS[f.attack_type]
        startup = f.current_startup()
        active_end = startup + spec.active
        total = f.current_total_frames()
        af = f.attack_frame

        if f.attack_type == ACTION_LIGHT:
            if af <= startup:
                return "light_punch", _lerp_pose(POSES["idle_a"], POSES["jab_windup"], af / max(1, startup))
            if af <= active_end:
                return "light_punch", _lerp_pose(POSES["jab_windup"], POSES["jab_hit"], (af - startup) / max(1, spec.active))
            return "light_punch", _lerp_pose(POSES["jab_hit"], POSES["idle_a"], (af - active_end) / max(1, total - active_end))

        if f.attack_type == ACTION_HEAVY:
            if af <= startup:
                return "heavy_kick", _lerp_pose(POSES["idle_a"], POSES["kick_windup"], af / max(1, startup))
            if af <= active_end:
                return "heavy_kick", _lerp_pose(POSES["kick_windup"], POSES["kick_hit"], (af - startup) / max(1, spec.active))
            return "heavy_kick", _lerp_pose(POSES["kick_hit"], POSES["idle_a"], (af - active_end) / max(1, total - active_end))

        if f.attack_type == ACTION_SWEEP:
            if af <= startup:
                return "sweep", _lerp_pose(POSES["crouch"], POSES["sweep_windup"], af / max(1, startup))
            if af <= active_end:
                return "sweep", _lerp_pose(POSES["sweep_windup"], POSES["sweep_hit"], (af - startup) / max(1, spec.active))
            return "sweep", _lerp_pose(POSES["sweep_hit"], POSES["crouch"], (af - active_end) / max(1, total - active_end))

        if f.attack_type == ACTION_BLAST:
            if af <= startup:
                return "blast", _lerp_pose(POSES["idle_a"], POSES["blast_cast"], af / max(1, startup))
            if af <= active_end + 3:
                return "blast", POSES["blast_cast"]
            return "blast", _lerp_pose(POSES["blast_cast"], POSES["idle_a"], (af - (active_end + 3)) / max(1, total - (active_end + 3)))

        if f.attack_type == ACTION_ULTIMATE:
            if af <= startup:
                return "ultimate", _lerp_pose(POSES["idle_a"], POSES["ult_windup"], af / max(1, startup))
            if af <= active_end:
                spin_pose = dict(POSES["ult_spin"])
                spin_wave = math.sin((af - startup) * 1.4) * 28.0
                spin_pose["f_thigh"] += spin_wave * 0.4
                spin_pose["b_uarm"] -= spin_wave
                return "ultimate", spin_pose
            return "ultimate", _lerp_pose(POSES["ult_spin"], POSES["idle_a"], (af - active_end) / max(1, total - active_end))

    if f.blocking:
        if f.crouching:
            return "crouch", POSES["crouch"]
        return "block", POSES["block"]

    if not f.on_ground:
        if f.vy < 0:
            return "jump_rise", POSES["jump_rise"]
        return "jump_fall", POSES["jump_fall"]

    if f.move_intent != 0:
        cycle = 0.5 + 0.5 * math.sin(frame_count * 0.36)
        moving_forward = (f.move_intent == f.facing)
        if moving_forward:
            return "walk_forward", _lerp_pose(POSES["walk_a"], POSES["walk_b"], cycle)
        return "walk_back", _lerp_pose(POSES["walk_b"], POSES["walk_a"], cycle)

    breath = 0.5 + 0.5 * math.sin(frame_count * 0.12)
    return "idle", _lerp_pose(POSES["idle_a"], POSES["idle_b"], breath)


def _limb_end(start: tuple[float, float], length: float, angle_deg: float, facing: int) -> tuple[float, float]:
    """Compute endpoint where 0 deg is straight down, +90 forward, 180 up."""
    rad = math.radians(angle_deg)
    return (
        start[0] + length * math.sin(rad) * facing,
        start[1] + length * math.cos(rad),
    )


def compute_skeleton(
    f: FighterState,
    frame_count: int = 0,
    is_ko: bool = False,
    is_winner: bool = False,
) -> SkeletonPose:
    """Return all joint world coordinates for a FighterState at frame_count."""
    anim_name, pose = _select_pose(f, frame_count, is_ko, is_winner)
    facing = 1 if f.facing >= 0 else -1

    hips = (f.x + pose["hip_dx"] * facing, f.y - pose["hip_h"])

    lean_rad = math.radians(pose["torso_lean"])
    chest = (
        hips[0] + TORSO_LEN * math.sin(lean_rad) * facing,
        hips[1] - TORSO_LEN * math.cos(lean_rad),
    )
    neck = (
        chest[0] + NECK_LEN * math.sin(lean_rad) * facing,
        chest[1] - NECK_LEN * math.cos(lean_rad),
    )
    head_rad = math.radians(pose["torso_lean"] + pose["head_tilt"])
    head = (
        neck[0] + HEAD_OFFSET * math.sin(head_rad) * facing,
        neck[1] - HEAD_OFFSET * math.cos(head_rad),
    )

    l_shoulder = (chest[0] + SHOULDER_SPREAD * facing, chest[1] + 2.0)
    r_shoulder = (chest[0] - SHOULDER_SPREAD * facing, chest[1] + 2.0)

    l_elbow = _limb_end(l_shoulder, UPPER_ARM_LEN, pose["f_uarm"], facing)
    l_hand = _limb_end(l_elbow, FOREARM_LEN, pose["f_farm"], facing)

    r_elbow = _limb_end(r_shoulder, UPPER_ARM_LEN, pose["b_uarm"], facing)
    r_hand = _limb_end(r_elbow, FOREARM_LEN, pose["b_farm"], facing)

    l_knee = _limb_end(hips, THIGH_LEN, pose["f_thigh"], facing)
    l_foot = _limb_end(l_knee, SHIN_LEN, pose["f_shin"], facing)

    r_knee = _limb_end(hips, THIGH_LEN, pose["b_thigh"], facing)
    r_foot = _limb_end(r_knee, SHIN_LEN, pose["b_shin"], facing)

    return SkeletonPose(
        anim_name=anim_name,
        head=head,
        head_radius=HEAD_RADIUS,
        neck=neck,
        chest=chest,
        hips=hips,
        l_shoulder=l_shoulder,
        r_shoulder=r_shoulder,
        l_elbow=l_elbow,
        r_elbow=r_elbow,
        l_hand=l_hand,
        r_hand=r_hand,
        l_knee=l_knee,
        r_knee=r_knee,
        l_foot=l_foot,
        r_foot=r_foot,
    )
