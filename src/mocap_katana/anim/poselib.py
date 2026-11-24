"""Pose solving in world space, then converted to clean local rotations.

Why world-space first
---------------------
Mocap gives world-space joint positions.  Animation authored by hand is much
easier in world space too: you say "the left knee is here", not "rotate the
thigh 12 degrees".  This module turns a per-frame world pose into
``{bone: (local_translation, local_quaternion)}`` for the exported skeleton,
which is exactly what the glTF/FBX writers need and what Unity/UE retargeting
consumes.

Rest convention: every bone points along its local +Y (Blender/Mixamo style),
the rest pose is the character's A-pose from ``assets/character.py``.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..assets.character import build_skeleton
from ..gfx import (quat_from_vectors, quat_identity, quat_look_up, quat_mul,
                   quat_slerp, quat_to_matrix)

BONES = build_skeleton()


# ---------------------------------------------------------------------------
@dataclass
class WorldPose:
    """Joint targets in metres, Y-up, Z-forward (character faces +Z)."""

    joints: Dict[str, np.ndarray] = field(default_factory=dict)
    # optional explicit bone twists: bone -> angle (rad) around the bone axis
    twist: Dict[str, float] = field(default_factory=dict)

    def set(self, name: str, pos: Sequence[float]) -> "WorldPose":
        self.joints[name] = np.asarray(pos, float)
        return self

    def copy(self) -> "WorldPose":
        return WorldPose({k: v.copy() for k, v in self.joints.items()},
                         dict(self.twist))

    def lerp(self, other: "WorldPose", t: float) -> "WorldPose":
        keys = set(self.joints) | set(other.joints)
        out = WorldPose()
        for k in keys:
            a = self.joints.get(k)
            b = other.joints.get(k)
            if a is None:
                out.joints[k] = b.copy()
            elif b is None:
                out.joints[k] = a.copy()
            else:
                out.joints[k] = a * (1 - t) + b * t
        for k in set(self.twist) | set(other.twist):
            out.twist[k] = (self.twist.get(k, 0.0) * (1 - t)
                            + other.twist.get(k, 0.0) * t)
        return out


def rest_pose() -> WorldPose:
    p = WorldPose()
    for n, b in BONES.items():
        p.joints[n] = np.asarray(b["head"], float).copy()
    # the pose is defined by bone heads + tips, so keep the tips for the
    # leaves (fingers/toes) which is what the solver needs
    return p


PARENTS = {n: BONES[n]["parent"] for n in BONES}
CHILDREN: Dict[str, List[str]] = {}
for n in BONES:
    p = PARENTS[n]
    if p:
        CHILDREN.setdefault(p, []).append(n)


def local_transforms(world: WorldPose, parent_abs_rot: Optional[dict] = None
                     ) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
    """World joint positions -> (local translations, local quaternions)."""
    trans: Dict[str, np.ndarray] = {}
    rots: Dict[str, np.ndarray] = {}
    abs_rot: Dict[str, np.ndarray] = {}
    for n in BONES:                      # insertion order == parents first
        head = world.joints.get(n)
        if head is None:
            continue
        parent = PARENTS[n]
        if parent is None:
            trans[n] = head - np.asarray(BONES[n]["head"], float)
            parent_q = quat_identity()
        else:
            phead = world.joints.get(parent)
            if phead is None:
                phead = np.asarray(BONES[parent]["head"], float)
            # translation expressed in the parent's rotated frame
            pR = quat_to_matrix(abs_rot.get(parent, quat_identity()))
            trans[n] = pR.T @ (head - phead)
            parent_q = abs_rot.get(parent, quat_identity())
        # bone direction: towards the primary child (or the rest tail)
        child = _primary_child(n)
        if child is not None and world.joints.get(child) is not None:
            d = world.joints[child] - head
        else:
            d = np.asarray(BONES[n]["tail"], float) - np.asarray(BONES[n]["head"], float)
        if np.linalg.norm(d) < 1e-9:
            d = np.array([0.0, 1.0, 0.0])
        q_world = quat_from_vectors((0, 1, 0), d)
        tw = world.twist.get(n, 0.0)
        if abs(tw) > 1e-9:
            from ..gfx import quat_from_axis_angle
            q_world = quat_mul(q_world, quat_from_axis_angle((0, 1, 0), tw))
        abs_rot[n] = q_world
        # local = parent^-1 * world
        q_local = quat_mul(_quat_inv(parent_q), q_world)
        rots[n] = q_local
    return trans, rots


def _primary_child(n: str) -> Optional[str]:
    kids = [c for c in CHILDREN.get(n, []) if "Hand" not in c or c.endswith("Hand")]
    if n == "Hips":
        return "Spine"
    if n.endswith("Shoulder"):
        return None
    for c in CHILDREN.get(n, []):
        if not c.endswith("Top_End"):
            return c
    return None


def _mat_to_quat(R: np.ndarray) -> np.ndarray:
    tr = float(np.trace(R))
    if tr > 0:
        s = np.sqrt(tr + 1.0) * 2
        w = 0.25 * s
        x = (R[2, 1] - R[1, 2]) / s
        y = (R[0, 2] - R[2, 0]) / s
        z = (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = np.sqrt(1 + R[0, 0] - R[1, 1] - R[2, 2]) * 2
        w = (R[2, 1] - R[1, 2]) / s; x = 0.25 * s
        y = (R[0, 1] + R[1, 0]) / s; z = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = np.sqrt(1 + R[1, 1] - R[0, 0] - R[2, 2]) * 2
        w = (R[0, 2] - R[2, 0]) / s; x = (R[0, 1] + R[1, 0]) / s
        y = 0.25 * s; z = (R[1, 2] + R[2, 1]) / s
    else:
        s = np.sqrt(1 + R[2, 2] - R[0, 0] - R[1, 1]) * 2
        w = (R[1, 0] - R[0, 1]) / s; x = (R[0, 2] + R[2, 0]) / s
        y = (R[1, 2] + R[2, 1]) / s; z = 0.25 * s
    q = np.array([x, y, z, w], float)
    return q / (np.linalg.norm(q) + 1e-12)


def _quat_inv(q: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(q)
    return np.array([-q[0], -q[1], -q[2], q[3]]) / (n * n + 1e-12)


# ---------------------------------------------------------------------------
# two-bone IK: the workhorse for foot plants and sword hands
def two_bone_ik(root: np.ndarray, target: np.ndarray, l1: float, l2: float,
                pole: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Return (mid_joint, end_joint) placing a 2-bone chain on the target.

    ``pole`` is the direction the middle joint should bend towards.
    """
    root = np.asarray(root, float)
    target = np.asarray(target, float)
    d = target - root
    dist = np.linalg.norm(d)
    if dist < 1e-9:
        d = np.array([0.0, -1.0, 0.0])
        dist = 1e-9
    axis = d / dist
    dist = float(np.clip(dist, abs(l1 - l2) + 1e-5, l1 + l2 - 1e-5))
    cos_a = (l1 * l1 + dist * dist - l2 * l2) / (2 * l1 * dist)
    a = np.arccos(np.clip(cos_a, -1.0, 1.0))
    pole_v = np.asarray(pole, float)
    pole_v = pole_v - axis * float(pole_v @ axis)
    if np.linalg.norm(pole_v) < 1e-6:
        pole_v = np.cross(axis, [0.0, 0.0, 1.0])
        if np.linalg.norm(pole_v) < 1e-6:
            pole_v = np.cross(axis, [1.0, 0.0, 0.0])
    pole_v /= np.linalg.norm(pole_v)
    # bend the joint TOWARDS the pole (positive direction) - a knee must go
    # forwards, an elbow backwards, and the caller says which way with ``pole``
    mid = root + axis * (l1 * np.cos(a)) + pole_v * (l1 * np.sin(a))
    end = root + axis * dist
    return mid, end


def bone_length(name: str) -> float:
    b = BONES[name]
    return float(np.linalg.norm(np.asarray(b["tail"], float) - np.asarray(b["head"], float)))
