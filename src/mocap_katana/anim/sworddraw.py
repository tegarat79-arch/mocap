"""Katana draw (battōjutsu) and resheath (noto) - the Sekiro-critical clips.

What makes these clips read correctly
-------------------------------------
1. **The scabbard is a rigid body on the left hip.** The koiguchi (mouth) never
   moves relative to the pelvis; it sits 12 deg nose-down, mouth forward.
2. **The draw is an extraction, not a swing.** The blade leaves the saya along
   the saya's own axis; a curved blade cannot be pulled straight out, so the
   hand traces an arc that follows the sori (this is the *nukiuchi*).
3. **The hand owns the hilt.** Both hands are solved to grip points defined on
   the hilt (`dims.GRIP_RIGHT_FRAC/GRIP_LEFT_FRAC`), and the sword pose is
   derived from the hand transforms - never the other way round.
4. **Noto has the "three point" control**: right hand on the hilt, left thumb +
   index on the mune (spine) guiding the blade back into the mouth; the kissaki
   meets the koiguchi before the blade slides home, so the tip never clips.
5. **Anticipation, accelerate, settle.** Each phase gets real timing: a small
   coil (~4 frames), the fast extraction (~5 frames), an overshoot that settles
   (~6 frames), then a hold.

The output is per-frame world poses for the character *plus* the sword's world
transform and the saya's, so a single exporter can write character + weapon +
scabbard animation into one glTF.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np

from .. import dims
from ..gfx import (quat_from_axis_angle, quat_from_vectors, quat_mul,
                   quat_slerp, quat_to_matrix)
from . import locomotion as L
from . import poselib as P

FPS = 60.0


# ---------------------------------------------------------------------------
@dataclass
class SwordState:
    """World transform of the sword for one frame.

    ``axis``   : unit vector kashira -> kissaki
    ``tsuba``  : world position of the guard plane (origin of the katana mesh)
    ``sheathed``: 0..1 how much blade is still inside the saya
    """

    tsuba: np.ndarray
    axis: np.ndarray
    edge_up: np.ndarray
    sheathed: float = 0.0

    def matrix(self) -> np.ndarray:
        x = self.axis / (np.linalg.norm(self.axis) + 1e-12)
        z = np.cross(x, self.edge_up)
        if np.linalg.norm(z) < 1e-6:
            z = np.cross(x, [0.0, 1.0, 0.0])
        z /= np.linalg.norm(z) + 1e-12
        y = np.cross(z, x)
        M = np.eye(4)
        M[:3, 0] = x
        M[:3, 1] = y
        M[:3, 2] = z
        M[:3, 3] = self.tsuba
        return M

    def grip_point(self, frac: float) -> np.ndarray:
        """A point on the hilt: frac 0 = kashira, 1 = tsuba."""
        return self.tsuba - self.axis * (frac * dims.TSUKA)


@dataclass
class SayaState:
    """Scabbard on the left hip: rotation + koiguchi position."""

    koiguchi: np.ndarray
    axis: np.ndarray          # koiguchi -> kojiri direction
    up: np.ndarray

    def matrix(self) -> np.ndarray:
        x = self.axis / (np.linalg.norm(self.axis) + 1e-12)
        z = np.cross(x, self.up)
        z /= np.linalg.norm(z) + 1e-12
        y = np.cross(z, x)
        M = np.eye(4)
        M[:3, 0] = x
        M[:3, 1] = y
        M[:3, 2] = z
        M[:3, 3] = self.koiguchi
        return M


def saya_on_hip(hip_left: np.ndarray, pelvis_dir: np.ndarray,
                nose_down_deg: float = 12.0) -> SayaState:
    """Rigid scabbard placement: left hip, mouth forward, nose 12 deg down."""
    fwd = pelvis_dir / (np.linalg.norm(pelvis_dir) + 1e-12)
    right = np.cross(fwd, [0.0, 1.0, 0.0])
    right /= np.linalg.norm(right) + 1e-12
    # mouth sits just in front of the left hip
    mouth = hip_left + fwd * 0.055 + right * 0.045 + np.array([0, 0.035, 0])
    # koiguchi -> kojiri points backwards and down, so the kojiri clears the
    # ground behind the left heel; the mouth stays forward of the hip.
    t = math.radians(nose_down_deg)
    axis = -fwd * math.cos(t) - np.array([0.0, math.sin(t), 0.0])
    axis = axis / np.linalg.norm(axis)
    up = np.cross(axis, right)
    up /= np.linalg.norm(up) + 1e-12
    return SayaState(koiguchi=mouth, axis=axis, up=up)


# ---------------------------------------------------------------------------
def _grip_from_sword(state: SwordState) -> Tuple[np.ndarray, np.ndarray]:
    """World positions of the two fists on a given sword pose."""
    return (state.grip_point(dims.GRIP_RIGHT_FRAC),
            state.grip_point(dims.GRIP_LEFT_FRAC))


def _sheathed_state(saya: SayaState, tsuba_off: float = 0.0) -> SwordState:
    """Sword fully inside the saya.

    ``saya.axis`` runs koiguchi -> kojiri, so for a sheathed sword the blade
    runs the same way: kissaki + nagasa along the saya from the tsuba, which
    puts the tsuba just outside the mouth.
    """
    axis = saya.axis                       # kissaki points towards the kojiri
    tsuba = saya.koiguchi - saya.axis * (0.010 + tsuba_off)
    up = np.cross(saya.axis, np.array([0.0, 1.0, 0.0]))
    if np.linalg.norm(up) < 1e-6:
        up = saya.up
    up /= np.linalg.norm(up) + 1e-12
    return SwordState(tsuba=tsuba, axis=axis, edge_up=up, sheathed=1.0)


def _lerp_state(a: SwordState, b: SwordState, t: float) -> SwordState:
    ax = (1 - t) * a.axis + t * b.axis
    ax /= np.linalg.norm(ax) + 1e-12
    eu = (1 - t) * a.edge_up + t * b.edge_up
    eu /= np.linalg.norm(eu) + 1e-12
    return SwordState(tsuba=(1 - t) * a.tsuba + t * b.tsuba, axis=ax, edge_up=eu,
                      sheathed=(1 - t) * a.sheathed + t * b.sheathed)


def _ease_in_out(t: float) -> float:
    return t * t * (3 - 2 * t)


def _arc_state(start: SwordState, end: SwordState, t: float,
               curve_lift: float = 0.10) -> SwordState:
    """Interpolate sword poses along an arc so the blade follows the sori."""
    mid = _lerp_state(start, end, 0.5)
    mid.tsuba = mid.tsuba + np.array([0.0, -curve_lift, 0.05])
    a = _lerp_state(start, mid, t)
    b = _lerp_state(mid, end, t)
    return _lerp_state(a, b, t)


# ---------------------------------------------------------------------------
def _apply_arms(pose: P.WorldPose, right_grip: np.ndarray, left_grip: np.ndarray,
                pole_right=(0.35, -0.3, -0.7), pole_left=(-0.35, -0.3, -0.9)
                ) -> P.WorldPose:
    """Solve both arm chains (2-bone IK) onto the hilt grip points."""
    for side, grip, pole in (("Right", right_grip, pole_right),
                             ("Left", left_grip, pole_left)):
        sh = pose.joints[f"{side}Arm"]
        up_len = np.linalg.norm(P.BONES[f"{side}Arm"]["tail"] - P.BONES[f"{side}Arm"]["head"])
        fore_len = np.linalg.norm(P.BONES[f"{side}ForeArm"]["tail"] - P.BONES[f"{side}ForeArm"]["head"])
        elbow, wrist = P.two_bone_ik(sh, grip, up_len, fore_len, np.asarray(pole, float))
        pose.joints[f"{side}ForeArm"] = elbow
        pose.joints[f"{side}Hand"] = wrist
        # fingers close on the hilt (grip ~0.9)
        L._hand_fingers(pose, side, wrist + (grip - wrist) * 0.6, wrist,
                        1.0 if side == "Left" else -1.0, curl=0.88)
    return pose


def draw_stance_sheathed(hip_left, pelvis_dir) -> Tuple[P.WorldPose, SwordState, SayaState]:
    """Rest pose: sword sheathed, right hand on the hilt (Sekiro ready)."""
    saya = saya_on_hip(hip_left, pelvis_dir)
    sword = _sheathed_state(saya)
    pose = L._base_pose()
    rg, lg = _grip_from_sword(sword)
    _apply_arms(pose, rg, lg + np.array([0.10, -0.08, 0.02]),
                pole_right=(0.5, -0.5, -0.4), pole_left=(-0.6, -0.6, -0.2))
    return pose, sword, saya


# ---------------------------------------------------------------------------
def draw_katana(n_frames: int = 54, fps: float = FPS) -> Tuple[List[P.WorldPose],
                                                              List[SwordState],
                                                              List[SayaState]]:
    """Battōjutsu draw: coil -> extraction along the sori -> forward guard.

    Phases (frames at 60 fps, total 54 = 0.9 s):
        0-10   settle/coil: hips drop, right hand finds the hilt
        10-16  the left hand seizes the saya, right hand breaks the koiguchi
        16-28  the extraction: the blade leaves the saya in one accelerating arc
        28-40  the arc continues into a horizontal chiburi (blood flick)
        40-54  settle into chudan, breathing
    """
    poses, swords, sayas = [], [], []
    for i in range(n_frames):
        u = i / (n_frames - 1)
        phase = i
        hips_off = (0.0, -0.02 - 0.03 * math.sin(min(1.0, phase / 16) * math.pi * 0.5), 0.0)
        chest_pitch = math.radians(4.5 + 6 * min(1.0, phase / 20))
        pose = L._base_pose(hip_offset=hips_off, chest_pitch=chest_pitch)
        hip_left = pose.joints["Hips"] + np.array([0.095, -0.035, 0.0])
        fwd = pose.joints["Spine2"] - pose.joints["Hips"]
        fwd = np.array([0.0, 0.0, 1.0])
        saya = saya_on_hip(hip_left, fwd)
        sheathed = _sheathed_state(saya)

        # target: chudan guard in front of the chest
        guard_tsuba = pose.joints["Spine2"] + np.array([0.02, -0.06, 0.30])
        guard = SwordState(tsuba=guard_tsuba, axis=np.array([0.0, 0.14, 1.0]) / 1.01,
                           edge_up=np.array([0.0, -1.0, 0.1]), sheathed=0.0)
        guard.axis = guard.axis / np.linalg.norm(guard.axis)

        if phase <= 10:
            t = _ease_in_out(phase / 10.0)
            sword = _lerp_state(sheathed, _lerp_state(sheathed, guard, 0.06), t)
        elif phase <= 16:
            t = _ease_in_out((phase - 10) / 6.0)
            pre = _lerp_state(sheathed, guard, 0.10)
            sword = _arc_state(sheathed, pre, t, curve_lift=0.02)
        elif phase <= 28:
            t = _ease_in_out((phase - 16) / 12.0) ** 1.3      # accelerating pull
            pre = _lerp_state(sheathed, guard, 0.10)
            # nukiuchi: the blade slides forward along the saya axis (following
            # the sori) until the kissaki clears the koiguchi, then rotates
            mouth = saya.koiguchi
            slide = SwordState(tsuba=mouth + saya.axis * dims.NAGASA * 0.98,
                               axis=-saya.axis, edge_up=SwordState(
                                   mouth, -saya.axis,
                                   np.cross(saya.axis, [0.0, 1.0, 0.0])).edge_up,
                               sheathed=0.0)
            if t < 0.60:
                sword = _lerp_state(pre, slide, t / 0.60)
            else:
                sword = _arc_state(slide, guard, (t - 0.60) / 0.40, curve_lift=0.06)
        elif phase <= 40:
            t = _ease_in_out((phase - 28) / 12.0)
            chiburi = SwordState(tsuba=guard_tsuba + np.array([0.10, -0.04, 0.06]),
                                 axis=np.array([0.55, -0.35, 0.75]) /
                                 np.linalg.norm([0.55, -0.35, 0.75]),
                                 edge_up=np.array([0.0, -1.0, 0.0]), sheathed=0.0)
            sword = _arc_state(guard, chiburi, t, curve_lift=0.05)
            if phase > 36:                      # settle back towards chudan
                sword = _lerp_state(chiburi, guard, _ease_in_out((phase - 36) / 6.0) * 0.6)
        else:
            breath = math.sin((phase - 40) / 14.0 * math.pi) * 0.006
            sword = SwordState(tsuba=guard_tsuba + np.array([0.0, breath, 0.0]),
                               axis=guard.axis, edge_up=guard.edge_up)

        rg, lg = _grip_from_sword(sword)
        # the left hand holds the saya during the first phase, then joins the hilt
        if phase < 16:
            lg_target = saya.koiguchi + np.array([0.0, 0.02, 0.02])
        elif phase < 28:
            join = (phase - 16) / 12.0
            lg_target = lg * join + (saya.koiguchi + np.array([0.0, 0.02, 0.02])) * (1 - join)
        else:
            lg_target = lg
        _apply_arms(pose, rg, lg_target,
                    pole_right=(0.6, -0.4, -0.5), pole_left=(-0.5, -0.5, -0.6))
        poses.append(pose)
        swords.append(sword)
        sayas.append(saya)
    return poses, swords, sayas


def sheathe_katana(n_frames: int = 72, fps: float = FPS
                   ) -> Tuple[List[P.WorldPose], List[SwordState], List[SayaState]]:
    """Noto: bring the kissaki to the koiguchi, slide home, settle.

    Phases (72 frames = 1.2 s):
        0-18   raise into the noto position, left hand to the saya mouth
        18-42  swing the blade around, tip outside the saya (no clipping)
        42-52  plant the kissaki on the koiguchi (tip-first, along the axis)
        52-64  slide home until the tsuba meets the mouth
        64-72  settle into the ready pose
    """
    poses, swords, sayas = [], [], []
    for i in range(n_frames):
        phase = i
        pose = L._base_pose(hip_offset=(0.0, -0.02, 0.0))
        hip_left = pose.joints["Hips"] + np.array([0.095, -0.035, 0.0])
        saya = saya_on_hip(hip_left, np.array([0.0, 0.0, 1.0]))
        sheathed = _sheathed_state(saya)
        above = SwordState(tsuba=pose.joints["Spine2"] + np.array([0.12, 0.28, 0.16]),
                           axis=np.array([-0.15, 0.90, 0.40]) /
                           np.linalg.norm([-0.15, 0.90, 0.40]),
                           edge_up=np.array([0.0, 0.0, 1.0]), sheathed=0.0)
        # tip-first alignment: the blade must point down into the mouth
        # tip-first: the kissaki sits at the mouth, so the tsuba is a full
        # nagasa away, and the blade points into the saya (== -saya.axis)
        aligned = SwordState(tsuba=saya.koiguchi - saya.axis * (dims.NAGASA + 0.02),
                             axis=-saya.axis,
                             edge_up=np.cross(saya.axis, [0.0, 1.0, 0.0]), sheathed=0.0)
        if phase < 18:
            t = _ease_in_out(phase / 18.0)
            start = SwordState(tsuba=pose.joints["Spine2"] + np.array([0.02, -0.06, 0.30]),
                               axis=np.array([0.0, 0.14, 1.0]) /
                               np.linalg.norm([0.0, 0.14, 1.0]),
                               edge_up=np.array([0.0, -1.0, 0.1]))
            sword = _arc_state(start, above, t, curve_lift=0.04)
        elif phase < 42:
            # PHASE 1 (outside): swing the kissaki around the body, keeping it
            # clear of the saya.  It travels towards the mouth from the front.
            t = _ease_in_out((phase - 18) / 24.0)
            near_mouth = SwordState(
                tsuba=saya.koiguchi - saya.axis * (dims.NAGASA + 0.14),
                axis=-saya.axis,
                edge_up=np.cross(saya.axis, [0.0, 1.0, 0.0]), sheathed=0.0)
            sword = _arc_state(above, near_mouth, t, curve_lift=0.03)
        elif phase < 52:
            # PHASE 2 (the tip enters): tip-first, straight along the saya axis
            t = _ease_in_out((phase - 42) / 10.0)
            near_mouth = SwordState(
                tsuba=saya.koiguchi - saya.axis * (dims.NAGASA + 0.14),
                axis=-saya.axis,
                edge_up=np.cross(saya.axis, [0.0, 1.0, 0.0]), sheathed=0.0)
            tip_in = SwordState(tsuba=saya.koiguchi - saya.axis * (dims.NAGASA - 0.02),
                                axis=-saya.axis, edge_up=near_mouth.edge_up)
            sword = _lerp_state(near_mouth, tip_in, t)
        elif phase < 64:
            # PHASE 3 (slide home): tsuba travels to the mouth
            t = _ease_in_out((phase - 52) / 12.0)
            tip_in = SwordState(tsuba=saya.koiguchi - saya.axis * (dims.NAGASA - 0.02),
                                axis=saya.axis,
                                edge_up=np.cross(saya.axis, [0.0, 1.0, 0.0]))
            sword = _lerp_state(tip_in, sheathed, t)
        else:
            sword = sheathed
        if phase < 52:
            lg_target = saya.koiguchi + np.array([0.02, 0.03, 0.02])
        else:
            lg_target = _grip_from_sword(sword)[1]
        rg, lg = _grip_from_sword(sword)
        _apply_arms(pose, rg, lg_target,
                    pole_right=(0.5, -0.3, -0.6), pole_left=(-0.5, -0.4, -0.5))
        poses.append(pose)
        swords.append(sword)
        sayas.append(saya)
    return poses, swords, sayas


def _joint_head(name: str, pose: P.WorldPose) -> np.ndarray:
    v = pose.joints.get(name)
    if v is not None:
        return v
    return np.asarray(P.BONES[name]["head"], float)


CLIPS = {
    "draw_katana": dict(fn=draw_katana, frames=54),
    "sheathe_katana": dict(fn=sheathe_katana, frames=72),
}
