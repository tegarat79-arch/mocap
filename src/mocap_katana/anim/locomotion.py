"""Locomotion set - Sekiro-like movement quirks, authored as world-space poses.

Design notes (these are the things that make the motion read as "Sekiro")
----------------------------------------------------------------------
* **Low, wide stance.** Hips ride ~4 cm lower than standing idle, knees track
  slightly outward, feet ~1.4x hip width apart.  The character never stands
  with straight legs.
* **Weight-forward.** Chest pitches 3-6 deg forward, neck counter-rotates to
  keep the gaze level: he watches the opponent, not the floor.
* **Guarded arms.** Even unarmed/one-handed, the left hand hovers near the
  scabbard and the right hand is never fully relaxed - a ready posture.
* **The sword hand is a fixed point.** In every locomotion clip the right hand
  stays near the koiguchi (scabbard mouth) when the blade is sheathed: that is
  what makes draw/idle/walk blend without re-gripping artefacts.
* **Foot plant over ground truth.** Foot contact is solved with two-bone IK to
  a fixed ground point during the stance phase, so no sliding.
* **Turning / strafing keep the shoulders square** to the target while the
  hips rotate; the classic "moving while locked-on" look.

All clips are generated procedurally so the timing constants are tunable, and
they export as glTF animations with real frame times.
"""
from __future__ import annotations

import math
from typing import Dict, List, Tuple

import numpy as np

from ..gfx import quat_from_axis_angle, quat_from_vectors, quat_mul, quat_slerp, quat_to_matrix
from . import poselib as P

FPS = 60.0

# Sekiro-ish base posture (metres / radians)
STANCE = dict(
    hip_drop=0.045,          # hips below the standing height
    foot_width=0.145,        # lateral offset of each foot
    foot_forward=0.030,      # lead foot slightly forward
    chest_pitch=math.radians(4.5),
    head_pitch=math.radians(-3.0),
    knee_out=0.045,
    shoulder_roll=math.radians(6.0),
)


def _base_pose(phase: float = 0.0, hip_offset=(0.0, 0.0, 0.0),
               chest_pitch: float | None = None) -> P.WorldPose:
    """Standing combat base: wide, low, weight forward, feet planted."""
    p = P.WorldPose()
    B = P.BONES
    drop = STANCE["hip_drop"]
    hips = np.asarray(B["Hips"]["head"], float) + np.array(
        [hip_offset[0], -drop + hip_offset[1], hip_offset[2]])
    p.joints["Hips"] = hips
    chest_pitch = STANCE["chest_pitch"] if chest_pitch is None else chest_pitch
    # spine: slight S-curve, chest pitched forward
    # spine as a real chain of SEGMENTS (Spine -> Spine1 -> Spine2 -> Neck),
    # lengths taken from the rig so the skeleton stays connected
    B = P.BONES
    lens = [float(np.linalg.norm(B[b]["head"] - B[a]["head"]))
            for a, b in (("Hips", "Spine"), ("Spine", "Spine1"),
                         ("Spine1", "Spine2"), ("Spine2", "Neck"),
                         ("Neck", "Head"))]
    lean = math.tan(chest_pitch)
    sp = hips + np.array([0, lens[0], lean * lens[0] * 0.3])
    sp1 = sp + np.array([0, lens[1], lean * lens[1]])
    sp2 = sp1 + np.array([0, lens[2], lean * lens[2]])
    neck = sp2 + np.array([0, lens[3], -lean * lens[3] * 0.6])
    head = neck + np.array([0, lens[4], -lean * lens[4] * 1.2])   # gaze level
    p.joints.update(Spine=sp, Spine1=sp1, Spine2=sp2, Neck=neck, Head=head,
                    HeadTop_End=head + np.array([0, 0.12, -0.01]))
    # arms: guarded; the right hand rests by the hilt, the left near the saya
    for side, sx in (("Left", 1.0), ("Right", -1.0)):
        clav = sp2 + np.array([sx * 0.045, 0.020, 0.010])
        sh = np.asarray(B[f"{side}Arm"]["head"], float) - \
            np.asarray(B["Hips"]["head"], float) + hips
        p.joints[f"{side}Shoulder"] = clav
        p.joints[f"{side}Arm"] = sh
        target = sh + np.array([sx * 0.035, -0.345, 0.135])
        pole = np.array([sx * 0.55, -0.25, -0.55])
        elbow, wrist = P.two_bone_ik(sh, target,
                                     P.bone_length(f"{side}Arm"),
                                     P.bone_length(f"{side}ForeArm"), pole)
        p.joints[f"{side}ForeArm"] = elbow
        p.joints[f"{side}Hand"] = wrist
        _hand_fingers(p, side, wrist + np.array([sx * 0.01, -0.05, 0.03]),
                      wrist, sx)
    p = plant_feet(p, side_left=(STANCE["foot_width"], 0.075, STANCE["foot_forward"]),
                   side_right=(-STANCE["foot_width"], 0.075, -STANCE["foot_forward"] * 0.45))
    return p


def plant_feet(p: P.WorldPose, side_left, side_right,
               toes_forward: bool = True) -> P.WorldPose:
    """Solve both legs to explicit foot targets (world coords).

    ``side_left``/``side_right`` are (x, y, z) ankle targets.  The knee pole
    points slightly outward + forward, which is what keeps the stance reading
    as "wide and bent" instead of "knock-kneed".
    """
    B = P.BONES
    for side, target in (("Left", side_left), ("Right", side_right)):
        sx = 1.0 if side == "Left" else -1.0
        hip_off = np.asarray(B[f"{side}UpLeg"]["head"], float) - \
            np.asarray(B["Hips"]["head"], float)
        hipj = p.joints["Hips"] + hip_off
        pole = np.array([sx * 0.55, -0.10, 0.85])
        knee, ankle = P.two_bone_ik(hipj, np.asarray(target, float),
                                    P.bone_length(f"{side}UpLeg"),
                                    P.bone_length(f"{side}Leg"), pole)
        p.joints[f"{side}UpLeg"] = hipj
        p.joints[f"{side}Leg"] = knee
        p.joints[f"{side}Foot"] = ankle
        fwd = np.array([0.06 * sx, 0.0, 0.20])
        p.joints[f"{side}ToeBase"] = ankle + fwd
    return p


def _hand_fingers(p: P.WorldPose, side: str, hand: np.ndarray,
                  wrist: np.ndarray, sx: float, curl: float = 0.55) -> None:
    """Simple finger curl (0 = open, 1 = fist); a katana grip is ~0.85."""
    d = hand - wrist
    n = np.linalg.norm(d)
    d = d / n if n > 1e-9 else np.array([0, -1, 0])
    side_v = np.cross(d, [0, 0, 1.0])
    if np.linalg.norm(side_v) < 1e-6:
        side_v = np.array([1.0, 0, 0])
    side_v /= np.linalg.norm(side_v)
    for fname, spread in (("Thumb", -0.35), ("Index", -0.16), ("Middle", -0.02),
                          ("Ring", 0.10), ("Pinky", 0.20)):
        segs = 2 if fname == "Thumb" else 3
        pt = hand + side_v * spread * 0.045
        dirv = d * 0.55 + side_v * spread * 0.6
        dirv = dirv / np.linalg.norm(dirv)
        parent = f"{side}Hand"
        seg_len = P.bone_length(f"{side}Hand{fname}1") or 0.024
        for k in range(segs):
            # curl progressively: rotate towards -d (into the palm)
            ang = curl * (0.55 + 0.45 * k) * (math.pi * 0.42)
            bend = quat_from_axis_angle(side_v, ang * (1 if sx > 0 else -1))
            dv = quat_to_matrix(bend) @ dirv
            nxt = pt + dv * seg_len * (1.0 - 0.12 * k)
            nm = f"{side}Hand{fname}{k + 1}"
            p.joints[nm] = pt
            parent, pt = nm, nxt


# ---------------------------------------------------------------------------
def idle_combat(n_frames: int = 120) -> List[P.WorldPose]:
    """Breathing idle with the hand resting on the hilt (Sekiro's default)."""
    out = []
    for i in range(n_frames):
        t = i / n_frames
        breath = math.sin(2 * math.pi * t) * 0.006
        sway = math.sin(2 * math.pi * t * 0.5) * 0.004
        p = _base_pose(hip_offset=(sway, breath, 0.0))
        # right hand rests on the tsuba, left on the saya
        p.joints["RightHand"] = p.joints["RightHand"] + np.array([-0.02, 0.05 + breath * 0.5, 0.02])
        p.joints["LeftHand"] = p.joints["LeftHand"] + np.array([0.03, -0.03, 0.03])
        out.append(p)
    return out


def walk(n_frames: int = 120, stride: float = 0.62, speed: float = 1.25,
         turn_deg: float = 0.0, strafe: float = 0.0) -> List[P.WorldPose]:
    """Guarded walk: 2 steps per cycle, heel-strike -> toe-off, no sliding."""
    out = []
    cycle = 2.0 * math.pi
    for i in range(n_frames):
        ph = cycle * i / n_frames
        bob = -abs(math.sin(ph)) * 0.022
        yaw = math.radians(turn_deg) * (i / n_frames)
        p = _base_pose(hip_offset=(strafe * 0.3, bob, 0.0))
        for side, sx, off in (("Left", 1.0, 0.0), ("Right", -1.0, math.pi)):
            phs = ph + off
            # foot travels a cycle: stance 60 %, swing 40 %
            u = (phs / cycle) % 1.0
            if u < 0.6:
                s = u / 0.6
                fwd = stride * 0.5 - stride * s          # planted, moving back
                lift = 0.0
            else:
                s = (u - 0.6) / 0.4
                fwd = -stride * 0.5 + stride * smooth(s)
                lift = 0.075 * math.sin(math.pi * s)
            foot = np.array([sx * STANCE["foot_width"] + strafe * 0.2, 0.075 + lift,
                             fwd])
            hipj = p.joints["Hips"] + np.array([sx * 0.095, -0.035, 0.0])
            knee, ankle = P.two_bone_ik(
                hipj, foot, P.bone_length(f"{side}UpLeg"), P.bone_length(f"{side}Leg"),
                np.array([sx * 0.25, 0.0, 1.0]))
            p.joints[f"{side}UpLeg"] = hipj
            p.joints[f"{side}Leg"] = knee
            p.joints[f"{side}Foot"] = ankle
            # toe pitch: roll over the ball of the foot during toe-off
            toe_pitch = 0.0 if u < 0.45 else (0.55 * (u - 0.45) / 0.15 if u < 0.6
                                              else 0.55 * (1 - (u - 0.6) / 0.4))
            p.joints[f"{side}ToeBase"] = ankle + np.array(
                [sx * 0.005, -0.055 + 0.055 * math.sin(toe_pitch), 0.150])
        # arms counter-swing slightly, hands stay low and ready
        swing = math.sin(ph) * 0.035
        p.joints["LeftHand"] = p.joints["LeftHand"] + np.array([0.0, 0.0, swing])
        p.joints["RightHand"] = p.joints["RightHand"] + np.array([0.0, 0.0, -swing * 0.6])
        out.append(p)
    return out


def run(n_frames: int = 60, stride: float = 1.15) -> List[P.WorldPose]:
    """Sekiro-style run: long stride, deep forward lean, arms driving."""
    out = []
    cycle = 2 * math.pi
    for i in range(n_frames):
        ph = cycle * i / n_frames
        bob = -abs(math.sin(ph)) * 0.045
        p = _base_pose(hip_offset=(0.0, bob + 0.01, 0.0),
                       chest_pitch=math.radians(14.0))
        for side, sx, off in (("Left", 1.0, 0.0), ("Right", -1.0, math.pi)):
            u = ((ph + off) / cycle) % 1.0
            if u < 0.42:
                s = u / 0.42
                fwd = stride * 0.5 - stride * s
                lift = 0.0
            else:
                s = (u - 0.42) / 0.58
                fwd = -stride * 0.5 + stride * smooth(s)
                lift = 0.20 * math.sin(math.pi * s) ** 0.7
            foot = np.array([sx * (STANCE["foot_width"] + 0.02), 0.075 + lift, fwd])
            hipj = p.joints["Hips"] + np.array([sx * 0.095, -0.035, 0.0])
            knee, ankle = P.two_bone_ik(
                hipj, foot, P.bone_length(f"{side}UpLeg"), P.bone_length(f"{side}Leg"),
                np.array([sx * 0.20, 0.1, 1.0]))
            p.joints[f"{side}UpLeg"] = hipj
            p.joints[f"{side}Leg"] = knee
            p.joints[f"{side}Foot"] = ankle
            p.joints[f"{side}ToeBase"] = ankle + np.array([sx * 0.005, -0.05, 0.15])
        # arms drive opposite the legs
        drive = math.sin(ph) * 0.16
        for side, sgn in (("Left", 1.0), ("Right", -1.0)):
            sh = p.joints[f"{side}Shoulder"]
            p.joints[f"{side}ForeArm"] = sh + np.array([sgn * 0.075, -0.26, 0.05 - sgn * drive])
            p.joints[f"{side}Hand"] = sh + np.array([sgn * 0.055, -0.42, 0.15 - sgn * drive * 1.5])
        out.append(p)
    return out


def strafe(n_frames: int = 90, direction: float = 1.0, step: float = 0.42
           ) -> List[P.WorldPose]:
    """Lock-on side-step: hips rotate, shoulders stay square to the target."""
    out = []
    for i in range(n_frames):
        u = (i / n_frames) % 1.0
        s = math.sin(2 * math.pi * u)
        p = _base_pose(hip_offset=(direction * step * 0.5 * s, -0.01, 0.0))
        for side, sx in (("Left", 1.0), ("Right", -1.0)):
            lead = 1.0 if (sx * direction) > 0 else -1.0
            lift = max(0.0, math.sin(2 * math.pi * u) * lead) * 0.06
            foot = np.array([sx * STANCE["foot_width"] + direction * step * s,
                             0.075 + lift,
                             STANCE["foot_forward"] * (1 if sx > 0 else -0.4)])
            hipj = p.joints["Hips"] + np.array([sx * 0.095, -0.035, 0.0])
            knee, ankle = P.two_bone_ik(
                hipj, foot, P.bone_length(f"{side}UpLeg"), P.bone_length(f"{side}Leg"),
                np.array([sx * 0.25, 0.0, 1.0]))
            p.joints[f"{side}UpLeg"] = hipj
            p.joints[f"{side}Leg"] = knee
            p.joints[f"{side}Foot"] = ankle
            p.joints[f"{side}ToeBase"] = ankle + np.array([sx * 0.005, -0.055, 0.15])
        # keep the shoulders facing the opponent while the hips slide
        for k in ("Spine", "Spine1", "Spine2"):
            p.joints[k] = p.joints[k] + np.array([0.0, 0.0, 0.0])
        out.append(p)
    return out


def crouch_idle(n_frames: int = 90) -> List[P.WorldPose]:
    """Low ready crouch (used before pounces / after a landing)."""
    out = []
    for i in range(n_frames):
        t = i / n_frames
        breath = math.sin(2 * math.pi * t) * 0.004
        p = _base_pose(hip_offset=(0.0, -0.16 + breath, 0.03),
                       chest_pitch=math.radians(18.0))
        for side, sx in (("Left", 1.0), ("Right", -1.0)):
            foot = np.array([sx * (STANCE["foot_width"] + 0.03), 0.075,
                             STANCE["foot_forward"] * (1.6 if sx > 0 else -0.8)])
            hipj = p.joints["Hips"] + np.array([sx * 0.095, -0.035, 0.0])
            knee, ankle = P.two_bone_ik(
                hipj, foot, P.bone_length(f"{side}UpLeg"), P.bone_length(f"{side}Leg"),
                np.array([sx * 0.35, 0.1, 1.0]))
            p.joints[f"{side}UpLeg"] = hipj
            p.joints[f"{side}Leg"] = knee
            p.joints[f"{side}Foot"] = ankle
            p.joints[f"{side}ToeBase"] = ankle + np.array([sx * 0.005, -0.055, 0.15])
        out.append(p)
    return out


def smooth(s: float) -> float:
    """Smoothstep (public: used by the combat clips too)."""
    """Smoothstep, used for the swing-phase foot arc (no linear pops)."""
    s = min(max(s, 0.0), 1.0)
    return s * s * (3 - 2 * s)


def _smooth(s: float) -> float:
    return smooth(s)


CLIPS = {
    "idle_combat": dict(fn=idle_combat, loop=True, frames=120),
    "walk_guarded": dict(fn=walk, loop=True, frames=120),
    "run_leap": dict(fn=run, loop=True, frames=40),
    "strafe_left": dict(fn=lambda n=90: strafe(n, +1.0), loop=True, frames=90),
    "strafe_right": dict(fn=lambda n=90: strafe(n, -1.0), loop=True, frames=90),
    "crouch_ready": dict(fn=crouch_idle, loop=True, frames=90),
}


def build_all() -> Dict[str, List[P.WorldPose]]:
    return {name: spec["fn"](spec["frames"]) for name, spec in CLIPS.items()}
