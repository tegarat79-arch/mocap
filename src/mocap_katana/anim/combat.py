"""Combat set: Sekiro-style guards, deflects, hit reactions and attacks.

These are the clips the game feel actually depends on, so each one is built
from explicit, tunable numbers rather than eyeballed poses:

  * **camera-facing guard** (`chudan`), ready idle, weapon drawn
  * **deflect (perfect parry)** - Sekiro's signature: a short, *tight* spark of
    motion (3-4 frames), the blade barely moves, the character recoils at the
    wrist and the body stays planted.  Followed by a small settle.
  * **block / guard-hit** - the blade absorbs the blow, the character *slides*
    10-18 cm backwards, arms compress, then recover.
  * **defence from above (jōdan-uke)** and **side deflections (left/right)**
    matching the guard classes the mocap layer extracts from the long video.
  * **attacks**: kesa-giri (diagonal cut), kirioroshi (vertical cut), and a
    fast counter (`nukiuchi`) that starts from the sheathed pose.

Timing is real: 60 fps authoring, 2-4 frame impact windows, 6-10 frame
recoveries - the frame counts below are the design, not a side effect.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Tuple

import numpy as np

from .. import dims
from ..gfx import quat_from_axis_angle, quat_from_vectors, quat_mul, quat_to_matrix
from . import locomotion as L
from . import poselib as P
from . import sworddraw as SD

FPS = 60.0


# ---------------------------------------------------------------------------
# sword pose helpers
def _sword(tsuba, axis, edge_up=None, sheathed: float = 0.0) -> SD.SwordState:
    axis = np.asarray(axis, float)
    axis = axis / (np.linalg.norm(axis) + 1e-12)
    eu = np.asarray(edge_up if edge_up is not None else [0.0, -1.0, 0.0], float)
    eu = eu - axis * float(eu @ axis)
    if np.linalg.norm(eu) < 1e-6:
        eu = np.cross(axis, [0.0, 0.0, 1.0])
    eu = eu / (np.linalg.norm(eu) + 1e-12)
    return SD.SwordState(tsuba=np.asarray(tsuba, float), axis=axis, edge_up=eu,
                         sheathed=sheathed)


def _guard_chudan(pose: P.WorldPose) -> SD.SwordState:
    chest = pose.joints["Spine2"]
    return _sword(chest + np.array([0.02, -0.075, 0.30]),
                  [0.03, 0.16, 1.0], edge_up=[0.0, -1.0, 0.12])


def _guard_jodan(pose: P.WorldPose) -> SD.SwordState:
    head = pose.joints["Head"]
    return _sword(head + np.array([0.06, 0.16, 0.06]),
                  [-0.12, 0.94, 0.32], edge_up=[0.0, 0.0, -1.0])


def _guard_gedan(pose: P.WorldPose) -> SD.SwordState:
    hips = pose.joints["Hips"]
    return _sword(hips + np.array([0.03, 0.20, 0.26]),
                  [0.05, -0.72, 0.69], edge_up=[0.0, -1.0, -0.7])


def _deflect_above(pose: P.WorldPose, side: float = 0.0) -> SD.SwordState:
    """Blade across above the head, tip thrown to the blocking side."""
    head = pose.joints["Head"]
    ax = np.array([side * 0.85, 0.42, 0.32])
    return _sword(head + np.array([side * 0.02, 0.19, 0.10]), ax,
                  edge_up=[0.0, 0.0, -1.0])


def _deflect_side(pose: P.WorldPose, side: float) -> SD.SwordState:
    """Lateral block: hilt low on one side, blade diagonal across the body."""
    chest = pose.joints["Spine2"]
    tsuba = chest + np.array([side * 0.20, -0.03, 0.22])
    ax = np.array([-side * 0.75, 0.55, 0.36])
    return _sword(tsuba, ax, edge_up=[0.0, 0.0, -1.0])


def _attack_end(pose: P.WorldPose, kind: str) -> SD.SwordState:
    chest = pose.joints["Spine2"]
    if kind == "kesa":            # diagonal cut ending low-left
        return _sword(chest + np.array([-0.16, -0.22, 0.32]),
                      [-0.45, -0.80, 0.40], edge_up=[0.0, 0.0, 1.0])
    if kind == "kirioroshi":      # vertical cut ending centred, tip low
        return _sword(chest + np.array([0.0, -0.20, 0.33]),
                      [0.0, -0.55, 0.84], edge_up=[0.0, 0.0, 1.0])
    return _guard_chudan(pose)


def _attack_wind(pose: P.WorldPose, kind: str) -> SD.SwordState:
    if kind == "kesa":
        return _sword(pose.joints["Head"] + np.array([0.14, 0.16, -0.02]),
                      [0.55, 0.75, -0.35], edge_up=[0.0, 0.0, -1.0])
    return _guard_jodan(pose)


# ---------------------------------------------------------------------------
def _blend_pose(a: P.WorldPose, b: P.WorldPose, t: float) -> P.WorldPose:
    return a.lerp(b, t)


def _body_from_sword(pose: P.WorldPose, sword: SD.SwordState,
                     slide: np.ndarray | None = None,
                     torso_twist: float = 0.0) -> P.WorldPose:
    """Solve the arms onto the hilt and optionally slide the whole body."""
    if slide is not None:
        pose = pose.copy()
        for k in list(pose.joints):
            pose.joints[k] = pose.joints[k] + slide
    if abs(torso_twist) > 1e-6:
        pose = pose.copy()
        hips = pose.joints["Hips"]
        c, s = math.cos(torso_twist), math.sin(torso_twist)
        for k in ("Spine", "Spine1", "Spine2", "Neck", "Head", "HeadTop_End",
                  "LeftShoulder", "RightShoulder", "LeftArm", "RightArm"):
            if k in pose.joints:
                v = pose.joints[k] - hips
                pose.joints[k] = hips + np.array([v[0] * c - v[2] * s, v[1],
                                                  v[0] * s + v[2] * c])
    rg, lg = (sword.grip_point(dims.GRIP_RIGHT_FRAC),
              sword.grip_point(dims.GRIP_LEFT_FRAC))
    SD._apply_arms(pose, rg, lg, pole_right=(0.55, -0.45, -0.55),
                   pole_left=(-0.5, -0.5, -0.6))
    return pose


def _feet_from_hips(pose: P.WorldPose, foot_targets: Dict[str, np.ndarray],
                    poles: Dict[str, np.ndarray] | None = None) -> P.WorldPose:
    """Re-plant the feet with IK after the body moved/slid."""
    for side in ("Left", "Right"):
        hipj = pose.joints["Hips"] + np.array([0.095 if side == "Left" else -0.095,
                                               -0.035, 0.0])
        knee, ankle = P.two_bone_ik(
            hipj, foot_targets[side],
            P.bone_length(f"{side}UpLeg"), P.bone_length(f"{side}Leg"),
            (poles or {}).get(side, np.array([0.25 if side == "Left" else -0.25,
                                              0.0, 1.0])))
        pose.joints[f"{side}UpLeg"] = hipj
        pose.joints[f"{side}Leg"] = knee
        pose.joints[f"{side}Foot"] = ankle
        pose.joints[f"{side}ToeBase"] = ankle + np.array([0.005, -0.055, 0.150])
    return pose


# ---------------------------------------------------------------------------
# clip builders: (poses, swords, sayas)
ClipData = Tuple[List[P.WorldPose], List[SD.SwordState], List[SD.SayaState]]


def _pack(poses, swords) -> ClipData:
    sayas = []
    for p in poses:
        hip_left = p.joints["Hips"] + np.array([0.095, -0.035, 0.0])
        sayas.append(SD.saya_on_hip(hip_left, np.array([0.0, 0.0, 1.0])))
    return poses, swords, sayas


def guard_idle(n_frames: int = 120, guard: str = "chudan") -> ClipData:
    poses, swords = [], []
    for i in range(n_frames):
        t = i / n_frames
        breath = math.sin(2 * math.pi * t) * 0.005
        sway = math.sin(2 * math.pi * t * 0.5) * 0.003
        pose = L._base_pose(hip_offset=(sway, breath, 0.0))
        if guard == "chudan":
            sw = _guard_chudan(pose)
        elif guard == "jodan":
            sw = _guard_jodan(pose)
        elif guard == "gedan":
            sw = _guard_gedan(pose)
        else:
            sw = _guard_chudan(pose)
        sw = _sword(sw.tsuba + np.array([sway, breath, 0.0]), sw.axis, sw.edge_up)
        pose = _body_from_sword(pose, sw)
        poses.append(pose)
        swords.append(sw)
    return _pack(poses, swords)


def deflect(n_frames: int = 30, kind: str = "above", side: float = 0.0) -> ClipData:
    """Perfect deflect: 2-frame snap, tight spark, no body travel.

    Frame plan (60 fps):
        0-4    in guard, tiny pre-tension (wrists rotate 4 deg)
        4-7    SNAP to the deflection angle (impact at 7)
        7-11   hold the contact (this is the parry window; no recovery yet)
        11-20  recover to the guard with a small overshoot
        20-30  settle
    """
    poses, swords = [], []
    for i in range(n_frames):
        pose = L._base_pose()
        g = _guard_chudan(pose)
        if kind == "above":
            target = _deflect_above(pose, side)
        elif kind == "left":
            target = _deflect_side(pose, +1.0)
        elif kind == "right":
            target = _deflect_side(pose, -1.0)
        else:
            target = _deflect_above(pose, side)
        if i <= 4:
            t = i / 4.0
            sw = SD._lerp_state(g, SD._lerp_state(g, target, 0.10), t)
            hip_off = (0.0, -0.004 * t, 0.0)
        elif i <= 7:
            t = (i - 4) / 3.0
            sw = SD._lerp_state(SD._lerp_state(g, target, 0.10), target,
                                1 - (1 - t) ** 3)
            hip_off = (0.0, -0.008 - 0.010 * t, -0.006 * t)
        elif i <= 11:
            sw = target
            hip_off = (0.0, -0.018, -0.006)
        else:
            t = min(1.0, (i - 11) / 9.0)
            e = L.smooth(t)
            sw = SD._lerp_state(target, g, e)
            # a small counter-shake right after the impact
            if 11 < i < 20:
                sw = _sword(sw.tsuba + np.array([0.0, 0.004 * math.sin((i - 11) * 2.0), 0.0]),
                            sw.axis, sw.edge_up)
            hip_off = (0.0, -0.018 * (1 - e), -0.006 * (1 - e))
        pose = L._base_pose(hip_offset=hip_off, chest_pitch=math.radians(4.5 + 2 * min(1, i / 8)))
        pose = _body_from_sword(pose, sw)
        poses.append(pose)
        swords.append(sw)
    return _pack(poses, swords)


def block(n_frames: int = 40, kind: str = "above", side: float = 0.0) -> ClipData:
    """Block (not a perfect parry): the guard absorbs, the body slides back."""
    poses, swords = [], []
    for i in range(n_frames):
        pose = L._base_pose()
        g = _guard_chudan(pose)
        target = (_deflect_above(pose, side) if kind == "above"
                  else _deflect_side(pose, +1.0 if kind == "left" else -1.0))
        if i <= 5:
            t = i / 5.0
            sw = SD._lerp_state(g, target, 0.25 * t)
            slide = np.array([0.0, 0.0, -0.02 * t])
        elif i <= 9:
            t = (i - 5) / 4.0
            sw = SD._lerp_state(SD._lerp_state(g, target, 0.25), target, L.smooth(t))
            slide = np.array([0.0, -0.015 * t, -0.02 - 0.12 * t])
        elif i <= 15:
            sw = target
            slide = np.array([0.0, -0.015, -0.14])
        else:
            t = min(1.0, (i - 15) / 18.0)
            e = L.smooth(t)
            sw = SD._lerp_state(target, g, e)
            slide = np.array([0.0, -0.015 * (1 - e), -0.14 * (1 - e)])
        pose = L._base_pose(hip_offset=(slide[0], -0.02 + slide[1], slide[2]),
                            chest_pitch=math.radians(4.5 + 5 * min(1, i / 10)))
        pose = _body_from_sword(pose, sw)
        poses.append(pose)
        swords.append(sw)
    return _pack(poses, swords)


def attack(n_frames: int = 46, kind: str = "kesa") -> ClipData:
    """Cut: wind-up -> accelerating cut -> impact -> follow-through -> recover.

    Timing (kesa-giri):  0-10 windup, 10-16 the cut (6 frames!), 16-22 impact
    hold, 22-34 follow-through, 34-46 back to guard.
    """
    poses, swords = [], []
    for i in range(n_frames):
        base = L._base_pose()
        guard = _guard_chudan(base)
        wind = _attack_wind(base, kind)
        end = _attack_end(base, kind)
        if i <= 10:
            t = L.smooth(i / 10.0)
            sw = SD._arc_state(guard, wind, t, curve_lift=0.02)
            twist = math.radians(-12) * t
            hop = (0.0, 0.005 * t, 0.0)
        elif i <= 16:
            t = (i - 10) / 6.0
            # the cut accelerates: ease-in cubic, so frames 10-13 are the strike
            e = t ** 2.4
            sw = SD._arc_state(wind, end, e, curve_lift=0.05)
            twist = math.radians(-12 + 22 * e)
            hop = (0.0, 0.005 - 0.02 * e, 0.05 * e)
        elif i <= 22:
            sw = end
            twist = math.radians(10)
            hop = (0.0, -0.015, 0.05)
        elif i <= 34:
            t = L.smooth((i - 22) / 12.0)
            sw = SD._arc_state(end, guard, t * 0.85, curve_lift=0.02)
            twist = math.radians(10 * (1 - t))
            hop = (0.0, -0.015 + 0.015 * t, 0.05 * (1 - t))
        else:
            sw = guard
            twist = 0.0
            hop = (0.0, 0.0, 0.0)
        pose = L._base_pose(hip_offset=hop,
                            chest_pitch=math.radians(4.5 + 10 * min(1.0, i / 16)))
        pose = _body_from_sword(pose, sw, torso_twist=twist)
        poses.append(pose)
        swords.append(sw)
    return _pack(poses, swords)


def draw_slash(n_frames: int = 42) -> ClipData:
    """Nukiuchi: draw and cut in one motion (the classic iai counter).

    0-6 coil, 6-14 draw + cut (blade leaves the saya already accelerating),
    14-20 impact, 20-42 settle to guard.
    """
    poses, swords, sayas = [], [], []
    for i in range(n_frames):
        pose = L._base_pose()
        hip_left = pose.joints["Hips"] + np.array([0.095, -0.035, 0.0])
        saya = SD.saya_on_hip(hip_left, np.array([0.0, 0.0, 1.0]))
        sheathed = SD._sheathed_state(saya)
        slide_out = _sword(saya.koiguchi + (-saya.axis) * dims.NAGASA * 0.9,
                           saya.axis, np.cross(saya.axis, [0.0, 1.0, 0.0]))
        end = _attack_end(pose, "kesa")
        if i <= 6:
            t = L.smooth(i / 6.0)
            sw = SD._lerp_state(sheathed, SD._lerp_state(sheathed, slide_out, 0.05), t)
        elif i <= 14:
            t = (i - 6) / 8.0
            e = t ** 2.0
            sw = SD._arc_state(slide_out, end, e, curve_lift=0.06)
        elif i <= 20:
            sw = end
        elif i <= 32:
            t = L.smooth((i - 20) / 12.0)
            sw = SD._arc_state(end, _guard_chudan(pose), t, curve_lift=0.02)
        else:
            sw = _guard_chudan(pose)
        pose = _body_from_sword(pose, sw, torso_twist=math.radians(-10 + 20 * min(1, i / 14)))
        poses.append(pose)
        swords.append(sw)
        sayas.append(saya)
    return poses, swords, sayas


def hit_reaction(n_frames: int = 36, side: float = 1.0) -> ClipData:
    """Taking a hit: the body folds, a foot steps back to catch the weight.

    Frame plan (60 fps, 0.6 s):
        0-3    contact: chest caves, head snaps back, hips shove backwards
        3-8    the back foot slides out and plants (weight catch)
        8-16   the fold bottoms out; the blade sags out of the guard line
        16-28  push back up, front foot returns
        28-36  settle into chudan
    """
    poses, swords = [], []
    back = "Right" if side >= 0 else "Left"       # the foot that catches
    for i in range(n_frames):
        if i <= 3:
            t = L.smooth(i / 3.0)
            fold, step = 0.030 * t, 0.0
            twist = math.radians(5 * side * t)
        elif i <= 8:
            t = L.smooth((i - 3) / 5.0)
            fold, step = 0.030 + 0.070 * t, 0.20 * t
            twist = math.radians(5 * side + 13 * side * t)
        elif i <= 16:
            t = L.smooth((i - 8) / 8.0)
            fold, step = 0.100 - 0.030 * t, 0.20 + 0.03 * t
            twist = math.radians(18 * side)
        else:
            t = L.smooth((i - 16) / (n_frames - 16))
            fold = 0.070 * (1 - t)
            step = 0.23 * (1 - t)
            twist = math.radians(18 * side * (1 - t))
        # hips shove backwards, and down as the knee absorbs the impact
        pose = L._base_pose(
            hip_offset=(0.02 * side * fold * 12, -fold, -0.34 * fold * 4),
            chest_pitch=math.radians(4.5 + 150 * fold))
        sgn = 1.0 if back == "Right" else -1.0
        feet = {"Left": np.array([0.145, 0.075, 0.030]),
                "Right": np.array([-0.145, 0.075, -0.014])}
        feet[back] = feet[back] + np.array([0.0, 0.0, -step * 1.5])
        pose = _feet_from_hips(pose, feet)
        sw = _guard_chudan(pose)
        # the blade gets driven off-line by the blow, then comes back
        sw = _sword(sw.tsuba + np.array([0.05 * side * fold * 6, -fold * 0.35, -0.02]),
                    sw.axis, sw.edge_up)
        pose = _body_from_sword(pose, sw, torso_twist=twist)
        poses.append(pose)
        swords.append(sw)
    return _pack(poses, swords)


def dodge_backstep(n_frames: int = 30) -> ClipData:
    """Sekiro dodge: a short, sharp backward hop, feet never cross.

    Frame plan (0.5 s):
        0-5    anticipation: hips sink, weight loads onto the front foot
        5-13   the hop: both feet leave the floor, hips travel back 0.38 m
        13-18  landing: back foot first, then the front foot
        18-30  rebalance into chudan
    """
    poses, swords = [], []
    for i in range(n_frames):
        if i <= 5:
            t = L.smooth(i / 5.0)
            back, lift, sink = 0.015 * t, 0.0, 0.030 * t
        elif i <= 13:
            t = (i - 5) / 8.0
            back = 0.015 + 0.365 * L.smooth(t)
            lift = 0.135 * math.sin(math.pi * min(1.0, t * 1.15)) ** 0.7
            sink = 0.030 * (1 - t) + 0.045 * t
        elif i <= 18:
            t = L.smooth((i - 13) / 5.0)
            back = 0.380
            lift = 0.045 * (1 - t)
            sink = 0.045 - 0.015 * t
        else:
            t = L.smooth((i - 18) / (n_frames - 18))
            back, lift, sink = 0.380, 0.0, 0.030 * (1 - t)
        pose = L._base_pose(hip_offset=(0.0, -sink + lift * 0.55, -back),
                            chest_pitch=math.radians(4.5 + 12 * (lift / 0.135)))
        # feet ride with the body during the air phase, then plant in order
        air = lift / 0.135 if lift > 1e-6 else 0.0
        if i <= 13:
            slide = -back
            float_l = 0.070 * air
        else:
            slide = -0.380
            float_l = 0.0
        feet = {"Left": np.array([0.145, 0.075 + float_l, 0.030 + slide]),
                "Right": np.array([-0.145, 0.075, -0.014 + slide * (1.0 if i > 10 else 0.35)])}
        pose = _feet_from_hips(pose, feet)
        sw = _guard_chudan(pose)
        pose = _body_from_sword(pose, sw)
        poses.append(pose)
        swords.append(sw)
    return _pack(poses, swords)


CLIPS: Dict[str, dict] = {
    "guard_chudan": dict(fn=lambda n=120: guard_idle(n, "chudan"), frames=120, loop=True),
    "guard_jodan": dict(fn=lambda n=90: guard_idle(n, "jodan"), frames=90, loop=True),
    "guard_gedan": dict(fn=lambda n=90: guard_idle(n, "gedan"), frames=90, loop=True),
    "deflect_above": dict(fn=lambda n=30: deflect(n, "above"), frames=30),
    "deflect_left": dict(fn=lambda n=30: deflect(n, "left", +1.0), frames=30),
    "deflect_right": dict(fn=lambda n=30: deflect(n, "right", -1.0), frames=30),
    "block_above": dict(fn=lambda n=40: block(n, "above"), frames=40),
    "block_left": dict(fn=lambda n=40: block(n, "left"), frames=40),
    "block_right": dict(fn=lambda n=40: block(n, "right"), frames=40),
    "attack_kesa": dict(fn=lambda n=46: attack(n, "kesa"), frames=46),
    "attack_kirioroshi": dict(fn=lambda n=46: attack(n, "kirioroshi"), frames=46),
    "draw_slash": dict(fn=draw_slash, frames=42),
    "hit_reaction": dict(fn=lambda n=36: hit_reaction(n, +1.0), frames=36),
    "hit_reaction_back": dict(fn=lambda n=36: hit_reaction(n, -1.0), frames=36),
    "dodge_backstep": dict(fn=dodge_backstep, frames=30),
}


def build_all() -> Dict[str, ClipData]:
    return {name: spec["fn"](spec["frames"]) for name, spec in CLIPS.items()}
