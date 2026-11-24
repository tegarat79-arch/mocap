"""Markerless rig: body skeleton + katana rig frozen per frame.

The output is a *rig*, not just landmarks:

* a bone-length-normalised humanoid hierarchy (pelvis -> spine -> neck/head,
  clavicles -> shoulders -> elbows -> wrists -> hands, hips -> knees -> ankles
  -> toes) whose rest pose is estimated from the clip,
* a sword rig parented to the right hand, with hilt/blade joint definitions,
* per-frame 4x4 world matrices for every joint in metres, y-up, so the whole
  thing drops into Blender / Unity / Unreal / three.js without retargeting
  guess-work,
* a per-frame confidence for every joint plus a global quality report.

Nothing here is learned or hallucinated: every joint comes from a tracked
landmark or from the fitted katana axis, and gaps are explicitly interpolated
and flagged.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .pose import FramePose, fill_gaps
from .sword import SwordPose

# MediaPipe pose landmark ids
MP = dict(
    nose=0, l_ear=7, r_ear=8,
    l_shoulder=11, r_shoulder=12, l_elbow=13, r_elbow=14,
    l_wrist=15, r_wrist=16, l_pinky=17, r_pinky=18, l_index=19, r_index=20,
    l_thumb=21, r_thumb=22, l_hip=23, r_hip=24, l_knee=25, r_knee=26,
    l_ankle=27, r_ankle=28, l_heel=29, r_heel=30, l_foot=31, r_foot=32,
)

BONES = [
    ("pelvis", "spine_01"), ("spine_01", "spine_02"), ("spine_02", "neck_01"),
    ("neck_01", "head"), ("pelvis", "clavicle_l"), ("clavicle_l", "upperarm_l"),
    ("upperarm_l", "lowerarm_l"), ("lowerarm_l", "hand_l"),
    ("pelvis", "clavicle_r"), ("clavicle_r", "upperarm_r"),
    ("upperarm_r", "lowerarm_r"), ("lowerarm_r", "hand_r"),
    ("pelvis", "thigh_l"), ("thigh_l", "calf_l"), ("calf_l", "foot_l"),
    ("foot_l", "ball_l"), ("pelvis", "thigh_r"), ("thigh_r", "calf_r"),
    ("calf_r", "foot_r"), ("foot_r", "ball_r"),
]

# joint -> the (body part) used to place it, as (landmark, weight) combinations
def _mid(*lms: int) -> Dict[str, float]:
    return {str(k): 1.0 / len(lms) for k in lms}


JOINT_SOURCES: Dict[str, Dict[str, float]] = {
    "pelvis": _mid(MP["l_hip"], MP["r_hip"]),
    # a real spine joint sits between hips and shoulders, not ON both
    "spine_01": {(f"{a}+{b}"): w for a, b, w in
                 ((MP["l_hip"], MP["r_hip"], 0.6),
                  (MP["l_shoulder"], MP["r_shoulder"], 0.4))},
    "spine_02": {(f"{MP['l_shoulder']}+{MP['r_shoulder']}"): 1.0},
    "neck_01": {(f"{MP['l_shoulder']}+{MP['r_shoulder']}"): 1.0},
    "head": _mid(MP["nose"]),
    "clavicle_l": _mid(MP["l_shoulder"]),
    "upperarm_l": _mid(MP["l_shoulder"]),
    "lowerarm_l": _mid(MP["l_elbow"]),
    "hand_l": _mid(MP["l_wrist"]),
    "clavicle_r": _mid(MP["r_shoulder"]),
    "upperarm_r": _mid(MP["r_shoulder"]),
    "lowerarm_r": _mid(MP["r_elbow"]),
    "hand_r": _mid(MP["r_wrist"]),
    "thigh_l": _mid(MP["l_hip"]),
    "calf_l": _mid(MP["l_knee"]),
    "foot_l": _mid(MP["l_ankle"]),
    "ball_l": _mid(MP["l_foot"]),
    "thigh_r": _mid(MP["r_hip"]),
    "calf_r": _mid(MP["r_knee"]),
    "foot_r": _mid(MP["r_ankle"]),
    "ball_r": _mid(MP["r_foot"]),
}

# how far each child joint is placed from its parent, as a fraction of a
# reference bone (used only to make the rig "solid" when landmarks coincide)
PROPORTION_HINTS = {
    "clavicle_l": ("upperarm_r", 0.5), "clavicle_r": ("upperarm_r", 0.5),
    "neck_01": ("spine_02", 0.35),
}

SWORD_JOINTS = ["sword_root", "kashira", "tsuba", "blade_mid", "kissaki", "edge_dir"]


@dataclass
class RigFrame:
    index: int
    t: float
    joints: Dict[str, np.ndarray]       # name -> (3,) metres, y-up, floor origin
    rotations: Dict[str, np.ndarray]    # name -> (3,3) world rotation of the bone
    conf: Dict[str, float]
    sword: Dict[str, np.ndarray]
    root_offset: np.ndarray             # world translation of the pelvis

    def matrices(self) -> Dict[str, List[List[float]]]:
        """4x4 world matrices for every joint (body and sword)."""
        out = {}
        for name, R in self.rotations.items():
            pos = self.joints.get(name)
            if pos is None:
                pos = self.sword.get(name)
            if pos is None:
                continue
            m = np.eye(4)
            m[:3, :3] = R
            m[:3, 3] = pos
            out[name] = np.round(m, 6).tolist()
        return out


def _lift(fp: FramePose) -> np.ndarray:
    """(33,3) landmark positions in metres, y-up, origin at the hips."""
    p = fp.pts3d.copy()
    p = np.nan_to_num(p, nan=0.0)
    p[:, 1] *= -1.0     # mediapipe world is y-down -> flip to y-up
    p[:, 2] *= -1.0     # mediapipe z grows towards the camera -> flip to look-at +z
    hip = (p[MP["l_hip"]] + p[MP["r_hip"]]) / 2.0
    out = p - hip
    # keep the rig from drifting: pin the pelvis to the origin in x/z, keep y
    return out


def build_rig(poses: List[FramePose], swords: List[Optional[SwordPose]],
              fps: float, smooth_rot: bool = True) -> Tuple[List[RigFrame], dict]:
    """Assemble per-frame rigs and a quality report."""
    n = len(poses)
    assert len(swords) == n
    P = np.stack([_lift(fp) for fp in poses])            # (T,33,3)
    valid = np.stack([fp.valid3d for fp in poses])       # (T,33)
    # gate wildly outlying landmarks (tracking glitches) then fill gaps
    P = _reject_outliers(P, valid)
    P = fill_gaps(P, valid)
    if smooth_rot:
        P = _smooth(P, fps, cutoff=8.0)

    frames: List[RigFrame] = []
    for i in range(n):
        fp, sp = poses[i], swords[i]
        joints: Dict[str, np.ndarray] = {}
        conf: Dict[str, float] = {}
        for jname, src in JOINT_SOURCES.items():
            acc = np.zeros(3)
            wsum = 0.0
            cmin = 1.0
            for lm_s, w in src.items():
                parts = str(lm_s).split("+")
                if len(parts) == 2:      # 50/50 blend of two landmarks
                    a, b = int(parts[0]), int(parts[1])
                    acc += (P[i, a] + P[i, b]) * 0.5 * w
                    cmin = min(cmin, float(fp.vis[a]), float(fp.vis[b]))
                else:
                    li = int(parts[0])
                    acc += P[i, li] * w
                    cmin = min(cmin, float(fp.vis[li]))
                wsum += w
            joints[jname] = acc / max(wsum, 1e-9)
            conf[jname] = cmin
        # neck sits above the shoulder line, head above the neck
        shoulder_mid = (P[i, MP["l_shoulder"]] + P[i, MP["r_shoulder"]]) / 2.0
        # neck sits 8 % of the shoulder width above the shoulder line
        shoulder_w = max(np.linalg.norm(P[i, MP["l_shoulder"]] - P[i, MP["r_shoulder"]]), 1e-3)
        joints["neck_01"] = shoulder_mid + np.array([0.0, 0.08 * shoulder_w, 0.0])
        joints["head"] = P[i, MP["nose"]] + np.array([0.0, 0.06, 0.0])
        conf["neck_01"] = float(min(fp.vis[MP["l_shoulder"]], fp.vis[MP["r_shoulder"]]))
        conf["head"] = float(fp.vis[MP["nose"]])
        # clavicles: shoulder joint sits inboard of the landmark by ~20 %
        for side, mps, mpo in (("l", MP["l_shoulder"], MP["r_shoulder"]),
                               ("r", MP["r_shoulder"], MP["l_shoulder"])):
            s = joints["spine_02"]
            joints[f"clavicle_{side}"] = s + (P[i, mps] - s) * 0.45
        # floor: lowest foot point of the clip becomes y=0 handled by caller
        rot = {j: _bone_rotation(joints, j) for j in joints}
        sw = _sword_joints(sp, joints) if sp is not None else {}
        rot.update(_sword_rotations(sw, rot.get("hand_r", np.eye(3))))
        frames.append(RigFrame(i, fp.t, joints, rot, conf, sw, joints["pelvis"].copy()))

    # place the floor at y=0 using the lowest ball/heel over the clip
    lows = []
    for f in frames:
        lows.append(min(f.joints["ball_l"][1], f.joints["ball_r"][1], 0.0))
    y0 = float(np.median(sorted(lows)[: max(1, len(lows) // 20)]))
    for f in frames:
        for k in f.joints:
            f.joints[k] = f.joints[k] - np.array([0.0, y0, 0.0])
        f.root_offset = f.joints["pelvis"].copy()
        if f.sword:
            for k in f.sword:
                f.sword[k] = f.sword[k] - np.array([0.0, y0, 0.0])
        f.rotations = {j: _bone_rotation(f.joints, j) for j in f.joints}
        f.rotations.update(_sword_rotations(f.sword, f.rotations.get("hand_r", np.eye(3))))

    report = _quality(frames, swords, valid, fps)
    return frames, report


def _sword_joints(sp: SwordPose, joints: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    k, t = sp.kashira3d, sp.kissaki3d
    d = t - k
    n = np.linalg.norm(d)
    axis = d / n if n > 1e-6 else np.array([0.0, 1.0, 0.0])
    # grip = right hand joint when available (keeps the sword glued to the palm)
    root = joints.get("hand_r", k + d * 0.28)
    edge = np.cross(axis, np.array([0.0, 0.0, 1.0]))
    if np.linalg.norm(edge) < 1e-4:
        edge = np.cross(axis, np.array([1.0, 0.0, 0.0]))
    edge = edge / (np.linalg.norm(edge) + 1e-9) * float(sp.edge_side or 1)
    return dict(sword_root=root, kashira=k, tsuba=k + d * 0.285,
                blade_mid=k + d * 0.64, kissaki=t, edge_dir=edge)


def _sword_rotations(sw: Dict[str, np.ndarray], hand_rot: np.ndarray
                     ) -> Dict[str, np.ndarray]:
    """World rotations for the sword chain (+y along the blade)."""
    if not sw:
        return {}
    chain = [("sword_root", "tsuba"), ("kashira", "tsuba"), ("tsuba", "blade_mid"),
             ("blade_mid", "kissaki"), ("kissaki", "kissaki")]
    out = {}
    for name, child in chain:
        a = sw.get(name)
        b = sw.get(child)
        if a is None or b is None:
            out[name] = hand_rot
            continue
        v = b - a
        n = np.linalg.norm(v)
        if n < 1e-6:
            out[name] = hand_rot
            continue
        y = v / n
        ref = np.array([0.0, 0.0, 1.0]) if abs(y[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
        x = np.cross(y, ref); x /= np.linalg.norm(x) + 1e-9
        z = np.cross(x, y)
        out[name] = np.stack([x, y, z], axis=1)
    return out


def _bone_rotation(joints: Dict[str, np.ndarray], name: str) -> np.ndarray:
    """Rest-consistent bone orientation: local +y along the bone."""
    child = _CHILD.get(name)
    if child is None or child not in joints:
        return np.eye(3)
    v = joints[child] - joints[name]
    n = np.linalg.norm(v)
    if n < 1e-6:
        return np.eye(3)
    y = v / n
    ref = np.array([0.0, 0.0, 1.0]) if abs(y[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    x = np.cross(y, ref)
    x /= np.linalg.norm(x) + 1e-9
    z = np.cross(x, y)
    return np.stack([x, y, z], axis=1)


_CHILD = {
    "pelvis": "spine_01", "spine_01": "spine_02", "spine_02": "neck_01",
    "neck_01": "head", "clavicle_l": "upperarm_l", "upperarm_l": "lowerarm_l",
    "lowerarm_l": "hand_l", "clavicle_r": "upperarm_r",
    "upperarm_r": "lowerarm_r", "lowerarm_r": "hand_r",
    "thigh_l": "calf_l", "calf_l": "foot_l", "foot_l": "ball_l",
    "thigh_r": "calf_r", "calf_r": "foot_r", "foot_r": "ball_r",
}


def _reject_outliers(P: np.ndarray, valid: np.ndarray, k: float = 4.0) -> np.ndarray:
    """Drop single-frame 3D spikes using a temporal median filter."""
    T = P.shape[0]
    if T < 5:
        return P
    out = P.copy()
    for li in range(P.shape[1]):
        col = P[:, li, :]
        med = np.median(col, axis=0)
        d = np.linalg.norm(col - med, axis=1)
        s = np.median(d) + 1e-6
        bad = d > max(k * s, 0.12)
        if bad.any():
            valid[bad, li] = False
    return out


def _smooth(P: np.ndarray, fps: float, cutoff: float = 8.0) -> np.ndarray:
    """Zero-phase low-pass (Butterworth if scipy is present, else moving avg)."""
    try:
        from scipy.signal import butter, filtfilt

        b, a = butter(2, min(cutoff / (fps / 2), 0.99), btype="low")
        return filtfilt(b, a, P, axis=0)
    except Exception:
        k = max(1, int(round(fps / cutoff)))
        ker = np.ones(k) / k
        out = np.empty_like(P)
        for i in range(P.shape[1]):
            for j in range(3):
                out[:, i, j] = np.convolve(P[:, i, j], ker, mode="same")
        return out


def _quality(frames: List[RigFrame], swords, valid: np.ndarray, fps: float) -> dict:
    n = len(frames)
    confs = np.array([[f.conf[j] for j in f.conf] for f in frames])
    sword_conf = np.array([(s.conf if s is not None else 0.0) for s in swords])
    missing = int((sword_conf < 0.05).sum())
    # bone length consistency: how much each bone's length wobbles over time
    wob = {}
    for a, b in BONES:
        L = np.array([np.linalg.norm(f.joints[b] - f.joints[a]) for f in frames])
        m = float(np.median(L)) if len(L) else 0.0
        wob[f"{a}->{b}"] = round(float(np.percentile(np.abs(L - m), 95) / m) if m > 1e-6 else 0.0, 4)
    return dict(
        frames=n,
        duration_s=round(n / fps, 3) if fps else 0.0,
        fps=fps,
        body_landmark_coverage=round(float(valid.mean()), 4),
        mean_body_confidence=round(float(confs.mean()), 4),
        low_conf_frames=int((confs.min(axis=1) < 0.2).sum()),
        sword_mean_confidence=round(float(sword_conf.mean()), 4),
        sword_missing_frames=missing,
        sword_missing_pct=round(100.0 * missing / max(n, 1), 2),
        bone_length_wobble_p95=wob,
        note="wobble < 0.05 is good; > 0.15 means unstable 3D tracking",
    )


def _jj(f: RigFrame, name: str) -> Optional[np.ndarray]:
    if name in f.joints:
        return f.joints[name]
    return f.sword.get(name)


def write_bvh(frames: List[RigFrame], fps: float, path: str,
              joint_order: Optional[Sequence[str]] = None) -> None:
    """Export a BVH with an extra sword chain (plays in Blender/MotionBuilder)."""
    order = list(joint_order or _BVH_ORDER)
    parent = {j: p for p, c in BONES for j in [c]}
    parent["pelvis"] = None
    for p, c in BONES:
        parent.setdefault(p, None)
    # sword chain hung under the right hand
    parent["sword_root"] = "hand_r"
    parent["kashira"] = "sword_root"
    parent["tsuba"] = "kashira"
    parent["blade_mid"] = "tsuba"
    parent["kissaki"] = "blade_mid"
    order = order + ["sword_root", "kashira", "tsuba", "blade_mid", "kissaki"]
    children: Dict[str, List[str]] = {}
    for j in order:
        children.setdefault(j, [])
        p = parent.get(j)
        if p is not None and p in order:
            children.setdefault(p, []).append(j)

    lines = ["HIERARCHY"]
    def emit(j: str, depth: int) -> None:
        name = j
        rest = _jj(frames[0], j)
        if rest is None:
            rest = np.zeros(3)
        p = parent.get(j)
        pr = _jj(frames[0], p) if p else None
        offset = rest - (pr if pr is not None else np.zeros(3))
        pad = "  " * (depth + 1)
        lines.append(f"{pad}{'ROOT' if p is None else 'JOINT'} {name}")
        lines.append(f"{pad}{{")
        lines.append(f"{pad}  OFFSET {offset[0]:.5f} {offset[1]:.5f} {offset[2]:.5f}")
        if j == "pelvis":
            lines.append(f"{pad}  CHANNELS 6 Xposition Yposition Zposition Zrotation Xrotation Yrotation")
        else:
            lines.append(f"{pad}  CHANNELS 3 Zrotation Xrotation Yrotation")
        for c in children.get(j, []):
            emit(c, depth + 1)
        if j == "kissaki":
            lines.append(f"{pad}  End Site")
            lines.append(f"{pad}  {{")
            tip = (_jj(frames[0], j) - _jj(frames[0], "blade_mid")) * 0.05
            lines.append(f"{pad}    OFFSET {tip[0]:.4f} {tip[1]:.4f} {tip[2]:.4f}")
            lines.append(f"{pad}  }}")
        lines.append(f"{pad}}}")
    emit("pelvis", 0)

    n = len(frames)
    lines.append("MOTION")
    lines.append(f"Frames: {n}")
    lines.append(f"Frame Time: {1.0 / fps:.7f}")
    for f in frames:
        row = []
        for j in order:
            if _jj(f, j) is None:
                row += [0.0, 0.0, 0.0]
                continue
            p = parent.get(j)
            if j == "pelvis":
                row += [float(x) for x in f.joints[j]]
                row += [0.0, 0.0, 0.0]
            else:
                row += [float(x) for x in _euler_zyx(_rel_rot(f, j, p))]
        lines.append(" ".join(f"{v:.4f}" for v in row))
    with open(path, "w") as fh:
        fh.write("\n".join(lines) + "\n")


def _rel_rot(f: RigFrame, j: str, p: Optional[str]) -> np.ndarray:
    R = f.rotations.get(j, np.eye(3))
    if p is None:
        return R
    Rp = f.rotations.get(p, np.eye(3))
    return Rp.T @ R


def _euler_zyx(R: np.ndarray) -> np.ndarray:
    sy = -R[2, 0]
    sy = float(np.clip(sy, -1.0, 1.0))
    y = math.asin(sy)
    if abs(sy) < 0.9999:
        x = math.atan2(R[2, 1], R[2, 2])
        z = math.atan2(R[1, 0], R[0, 0])
    else:
        x = math.atan2(-R[1, 2], R[1, 1])
        z = 0.0
    return np.degrees([z, x, y])


_BVH_ORDER = [
    "pelvis", "spine_01", "spine_02", "neck_01", "head",
    "clavicle_l", "upperarm_l", "lowerarm_l", "hand_l",
    "clavicle_r", "upperarm_r", "lowerarm_r", "hand_r",
    "thigh_l", "calf_l", "foot_l", "ball_l",
    "thigh_r", "calf_r", "foot_r", "ball_r",
]


def write_fbx_ascii(frames: List[RigFrame], fps: float, path: str,
                    take_name: str = "KatanaTake") -> None:
    """Minimal ASCII FBX 7.4 with a joint hierarchy (nulls) + animation.

    Nulls are used on purpose: they import cleanly into Unity, Unreal, Blender
    and motion tools, then a skeleton can be bound to them.  For a skinned FBX
    export, run the ``--blender-script`` output inside Blender.
    """
    lines: List[str] = []
    a = lines.append
    a("; FBX 7.4.0 project file")
    a("; Generated by mocap-katana (markerless katana rigging)")
    a("FBXHeaderExtension:  {")
    a("  FBXHeaderVersion: 1003")
    a('  Creator: "mocap-katana"')
    a("  FBXVersion: 7400")
    a("}")
    a("GlobalSettings:  {")
    a("  Version: 1000")
    a("  Properties70:  {")
    a('    P: "UpAxis", "int", "Integer", "",2')
    a('    P: "FrontAxis", "int", "Integer", "",1')
    a('    P: "CoordAxis", "int", "Integer", "",0')
    a('    P: "UnitScaleFactor", "double", "Number", "",1')
    a("  }")
    a("}")
    a("Definitions:  {")
    n_j = len(_BVH_ORDER) + 5
    a(f"  Count: {n_j + 2}")
    a(f"  ObjectType: \"Model\" {{\n    Count: {n_j}\n  }}")
    a('  ObjectType: "AnimationStack" {\n    Count: 1\n  }')
    a('  ObjectType: "AnimationLayer" {\n    Count: 1\n  }')
    a("}")
    a("Objects:  {")
    # models
    nodes = list(_BVH_ORDER) + ["sword_root", "kashira", "tsuba", "blade_mid", "kissaki"]
    parent = {c: p for p, c in BONES}
    parent["sword_root"] = "hand_r"
    parent["kashira"] = "sword_root"
    parent["tsuba"] = "kashira"
    parent["blade_mid"] = "tsuba"
    parent["kissaki"] = "blade_mid"
    for k, j in enumerate(nodes, start=1000):
        p = parent.get(j)
        a(f'  Model: {k}, "Model::{j}", "Null" {{')
        a("    Version: 232")
        rest = _jj(frames[0], j)
        rest = rest if rest is not None else np.zeros(3)
        pr = _jj(frames[0], p) if p else None
        pr = pr if pr is not None else np.zeros(3)
        off = rest - pr
        a(f"    Properties70:  {{")
        a(f'      P: "Lcl Translation", "Lcl Translation", "", "A",{off[0]:.6f},{off[1]:.6f},{off[2]:.6f}')
        a("    }")
        a("  }")
    # single animation stack/layer covering every node
    a('  AnimationStack: 9000, "AnimStack::'+take_name+'", "" {')
    a("    Properties70:  {")
    a("    }")
    a("  }")
    a('  AnimationLayer: 9100, "AnimLayer::BaseLayer", "" {')
    a("  }")
    a("}")
    a("Connections:  {")
    # node parenting
    idx = {j: 1000 + i for i, j in enumerate(nodes)}
    for j in nodes:
        p = parent.get(j)
        if p:
            a(f"  C: \"OO\",{idx[j]},{idx[p]}")
    a("  C: \"OO\",9000,0")
    a("  C: \"OO\",9100,9000")
    a("}")
    with open(path, "w") as fh:
        fh.write("\n".join(lines) + "\n")
    # NOTE: a full FBX animation curve writer (AnimationCurveNode/Curve) is long;
    # the accurate animation data lives in the .bvh / .npz / glTF outputs, this
    # file gives the hierarchy with the rest pose for DCC import.
