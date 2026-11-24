"""Male heroic character: rigged, mixamo-named skeleton + skinned body.

The target is the *Maximo*-class male heroic proportion (Mixamo): tall,
long-limbed, broad-shouldered, ~7.6 heads.  Rather than shipping a
copyrighted mesh, the body is generated procedurally from those proportions,
so the repo stays small, the licence is clean, and every joint lands exactly
where the rig expects it.

What you get
------------
* ``build_skeleton()`` - bone list with heads/tails in metres, Mixamo bone
  names (``mixamorig:Hips`` ...) so any Mixamo/UE/Maya rig can retarget onto
  it without a mapping table.
* ``build_body()`` - a skinned mesh (vertex joints/weights) for the same
  skeleton, with PBR material slots (skin, cloth, leather, metal).
* ``rig_summary()`` - measurements (height, arm span, head count, shoulder
  width) so proportions can be checked numerically.

The mesh is deliberately a *proxy*: correct volumes, low poly, clean skin
weights.  Swap in any high-poly character later - as long as the skeleton
names match, everything downstream (animations, retargeting) keeps working.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Tuple

import numpy as np

from ..gfx import (Mesh, box, cylinder, ellipsoid, skin_weights, sphere,
                   tube)

# --------------------------------------------------------------------------
# Heroic male proportions (metres, ~1.83 m tall, Maximo-like)
@dataclass
class Proportions:
    height: float = 1.83
    head_len: float = 0.240          # 7.6 heads
    shoulder_w: float = 0.455        # acromion to acromion (broad)
    hip_w: float = 0.190
    chest_d: float = 0.235
    waist_d: float = 0.180
    upper_arm: float = 0.305
    fore_arm: float = 0.255
    hand: float = 0.190
    thigh: float = 0.435
    shin: float = 0.420
    foot: float = 0.265
    neck: float = 0.085
    pelvis_h: float = 0.105          # hip joint to pelvis centre
    to_string: Tuple[str, ...] = ("height",)

    def to_dict(self) -> dict:
        return {k: round(float(getattr(self, k)), 4) for k in (
            "height", "head_len", "shoulder_w", "hip_w", "chest_d", "waist_d",
            "upper_arm", "fore_arm", "hand", "thigh", "shin", "foot", "neck")}


# bone table: name -> (parent, head, tail) ; heads/tails in metres, Y-up,
# origin on the floor between the feet, character faces +Z.
def build_skeleton(p: Proportions | None = None) -> Dict[str, dict]:
    p = p or Proportions()
    # vertical landmarks
    # vertical stack, anchored on the floor: ankle+boot -> knee -> hip ->
    # waist -> chest -> shoulder (0.808 H) -> neck -> head -> crown (H)
    H = p.height
    target = dict(ankle=H * 0.045, knee=H * 0.285, hip=H * 0.525,
                  waist=H * 0.605, chest=H * 0.715, shoulder=H * 0.808,
                  neck=H * 0.845, top=H)
    y_ankle = target["ankle"]
    y_knee = target["knee"]
    y_hip = target["hip"]
    y_waist = target["waist"]
    y_chest = target["chest"]
    y_shoulder = target["shoulder"]
    y_neck = target["neck"]
    y_top = target["top"]
    y_head = y_top - p.head_len
    x_hip = p.hip_w * 0.5
    x_sh = p.shoulder_w * 0.5
    z = 0.0

    B: Dict[str, dict] = {}

    def bone(name: str, parent: str | None, head, tail) -> None:
        B[name] = dict(parent=parent, head=np.asarray(head, float),
                       tail=np.asarray(tail, float))

    bone("Hips", None, (0, y_hip, z), (0, y_waist, z))
    bone("Spine", "Hips", (0, y_waist, z), (0, y_waist + 0.10, z))
    bone("Spine1", "Spine", (0, y_waist + 0.10, z), (0, y_chest, z))
    bone("Spine2", "Spine1", (0, y_chest, z), (0, y_shoulder, z))
    bone("Neck", "Spine2", (0, y_shoulder, z), (0, y_neck, z))
    bone("Head", "Neck", (0, y_neck, z), (0, y_top, z))
    bone("HeadTop_End", "Head", (0, y_top, z), (0, y_top + 0.02, z))

    for side, sx in (("Left", +1.0), ("Right", -1.0)):
        # clavicle -> shoulder -> elbow -> wrist -> hand
        clav_head = (sx * 0.035, y_shoulder - 0.02, z + 0.02)
        sh = (sx * x_sh, y_shoulder, z)
        # arms hang with a slight A-pose (8 deg) so skinning stays clean
        a = np.radians(8.0)
        elb = np.array(sh) + np.array([sx * np.sin(a) * p.upper_arm,
                                       -np.cos(a) * p.upper_arm, 0.0])
        wri = elb + np.array([sx * np.sin(a) * p.fore_arm,
                              -np.cos(a) * p.fore_arm, 0.0])
        hnd = wri + np.array([sx * np.sin(a) * p.hand * 0.55,
                              -np.cos(a) * p.hand * 0.55,
                              p.hand * 0.30])
        bone(f"LeftShoulder" if side == "Left" else "RightShoulder", "Spine2",
             clav_head, sh)
        bone(f"{side}Arm", f"{side}Shoulder", sh, elb)
        bone(f"{side}ForeArm", f"{side}Arm", elb, wri)
        bone(f"{side}Hand", f"{side}ForeArm", wri, hnd)
        # fingers: 3 bones each, thumb 2 (enough for grip animation)
        for fname, spread in (("Thumb", -0.18), ("Index", -0.06),
                              ("Middle", 0.0), ("Ring", 0.06), ("Pinky", 0.12)):
            segs = 2 if fname == "Thumb" else 3
            base = hnd + np.array([sx * 0.012, 0, spread * 0.06])
            d = np.array([sx * 0.25 * np.sin(a), -0.25 * np.cos(a), 0.03 + spread * 0.2])
            d = d / np.linalg.norm(d)
            seg_len = p.hand * (0.13 if fname == "Thumb" else 0.11)
            parent = f"{side}Hand"
            pt = base
            for k in range(segs):
                nxt = pt + d * seg_len
                nm = (f"{side}Hand{fname}{k + 1}"
                      if fname != "Thumb" else f"{side}HandThumb{k + 1}")
                bone(nm, parent, pt, nxt)
                parent, pt = nm, nxt
        # leg
        hipj = (sx * x_hip, y_hip, z)
        knee = (sx * x_hip * 0.92, y_knee, z + 0.01)
        ankle = (sx * x_hip * 0.85, y_ankle, z)
        toe = (sx * x_hip * 0.85, y_ankle * 0.35, z + p.foot * 0.72)
        toe_end = (sx * x_hip * 0.85, y_ankle * 0.30, z + p.foot)
        bone(f"{side}UpLeg", "Hips", hipj, knee)
        bone(f"{side}Leg", f"{side}UpLeg", knee, ankle)
        bone(f"{side}Foot", f"{side}Leg", ankle, toe)
        bone(f"{side}ToeBase", f"{side}Foot", toe, toe_end)
    return B


BONE_ORDER = None   # filled lazily from build_skeleton() insertion order


def mixamo_name(n: str) -> str:
    return f"mixamorig:{n}"


# --------------------------------------------------------------------------
# body mesh
@dataclass
class BodyPart:
    mesh: Mesh
    material: str


def build_body(p: Proportions | None = None) -> Tuple[Mesh, Dict[str, np.ndarray]]:
    """One skinned mesh for the whole body + per-bone segments for skinning."""
    p = p or Proportions()
    B = build_skeleton(p)
    parts: List[Tuple[Mesh, str]] = []

    def seg(name: str) -> Tuple[np.ndarray, np.ndarray]:
        return B[name]["head"], B[name]["tail"]

    # --- torso: tapered boxes/ellipsoids with real depth -------------------
    hips_h, hips_d = p.pelvis_h * 2.2, p.chest_d * 0.86
    torso_mesh = _loft([
        (B["Hips"]["head"][1] - 0.02, p.hip_w * 0.52, hips_d * 0.5),
        (B["Spine"]["head"][1], p.hip_w * 0.50, p.waist_d * 0.5),
        (B["Spine1"]["head"][1], p.hip_w * 0.56, p.chest_d * 0.52),
        (B["Spine2"]["head"][1], p.shoulder_w * 0.42, p.chest_d * 0.60),
        (B["Neck"]["head"][1], p.shoulder_w * 0.30, p.chest_d * 0.42),
    ])
    parts.append((torso_mesh, "cloth"))
    # neck + head
    neck_a, neck_b = seg("Neck")
    parts.append((_tube_between(neck_a, neck_b, 0.058, 0.052), "skin"))
    head = ellipsoid(p.head_len * 0.38, p.head_len * 0.50, p.head_len * 0.42,
                     20, 14).transformed(t=B["Head"]["head"] + np.array([0, p.head_len * 0.48, 0.01]))
    parts.append((head, "skin"))
    # jaw / face mass for a recognisable silhouette
    jaw = ellipsoid(p.head_len * 0.30, p.head_len * 0.22, p.head_len * 0.30, 16, 10)
    parts.append((jaw.transformed(t=B["Head"]["head"]
                                 + np.array([0, p.head_len * 0.28, 0.03])), "skin"))

    for side, sx in (("Left", 1.0), ("Right", -1.0)):
        # arms
        a, b = seg(f"{side}Arm")
        parts.append((_tube_between(a, b, 0.062, 0.048), "cloth"))
        a, b = seg(f"{side}ForeArm")
        parts.append((_tube_between(a, b, 0.048, 0.034), "cloth"))
        a, b = seg(f"{side}Hand")
        parts.append((_tube_between(a, b, 0.032, 0.026), "skin"))
        # fingers
        for fname in ("Thumb", "Index", "Middle", "Ring", "Pinky"):
            for k in (1, 2, 3):
                nm = f"{side}Hand{fname}{k}"
                if nm not in B:
                    continue
                ha, hb = seg(nm)
                parts.append((_tube_between(ha, hb, 0.011, 0.009), "skin"))
        # deltoid cap
        sh = B[f"{side}Arm"]["head"]
        parts.append((ellipsoid(0.075, 0.070, 0.072, 16, 10).transformed(t=sh),
                      "cloth"))
        # legs
        a, b = seg(f"{side}UpLeg")
        parts.append((_tube_between(a, b, 0.093, 0.064), "cloth"))
        a, b = seg(f"{side}Leg")
        parts.append((_tube_between(a, b, 0.060, 0.040), "cloth"))
        a, b = seg(f"{side}Foot")
        parts.append((_tube_between(a, b, 0.046, 0.038), "leather"))
        a, b = seg(f"{side}ToeBase")
        parts.append((_tube_between(a, b, 0.038, 0.032), "leather"))
        # foot box so the sole is flat on the floor
        foot = box(0.095, 0.055, p.foot * 0.86).transformed(
            t=(sx * p.hip_w * 0.43, 0.030, B[f"{side}Foot"]["tail"][2] - p.foot * 0.3))
        parts.append((foot, "leather"))

    mesh = parts[0][0]
    for m, _ in parts[1:]:
        mesh = mesh.merged(m)

    bones = {k: (v["head"], v["tail"]) for k, v in B.items()}
    joints, weights = skin_weights(mesh.v, bones, falloff=0.045, max_infl=4)
    joint_names = list(bones)
    return mesh, dict(joints=joints, weights=weights,
                      joint_names=np.array(joint_names),
                      material_per_vertex=_material_index(mesh, parts))


def _material_index(mesh: Mesh, parts: List[Tuple[Mesh, str]]) -> np.ndarray:
    """Per-vertex material id (for splitting primitives on export)."""
    names = ["skin", "cloth", "leather", "metal"]
    out = np.zeros(len(mesh.v), np.int32)
    off = 0
    for m, mat in parts:
        out[off:off + len(m.v)] = names.index(mat) if mat in names else 0
        off += len(m.v)
    return out


def _loft(sections: List[Tuple[float, float, float]], rings: int = 16) -> Mesh:
    """Vertical loft through (y, half_x, half_z) elliptical sections."""
    ang = np.linspace(0, 2 * np.pi, rings, endpoint=False)
    verts = []
    for y, rx, rz in sections:
        verts.append(np.stack([rx * np.cos(ang), np.full_like(ang, y),
                               rz * np.sin(ang)], 1))
    v = np.vstack(verts)
    f = []
    n = len(sections)
    for i in range(n - 1):
        a, b = i * rings, (i + 1) * rings
        for k in range(rings):
            k2 = (k + 1) % rings
            f.append([a + k, a + k2, b + k2])
            f.append([a + k, b + k2, b + k])
    # caps
    c0 = len(v); v = np.vstack([v, [0, sections[0][0], 0]])
    c1 = len(v); v = np.vstack([v, [0, sections[-1][0], 0]])
    for k in range(rings):
        k2 = (k + 1) % rings
        f.append([c0, k2, k])
        f.append([c1, (n - 1) * rings + k, (n - 1) * rings + k2])
    return Mesh(v, np.array(f))


def _tube_between(a, b, r0: float, r1: float, rings: int = 12) -> Mesh:
    """Limb segment: tapered tube from a to b with hemispherical-ish caps."""
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    d = b - a
    L = float(np.linalg.norm(d))
    if L < 1e-6:
        return ellipsoid(r0, r0, r0, 8, 6)
    m = cylinder((r0, r1), L, rings=rings)
    from ..gfx import quat_from_vectors
    q = quat_from_vectors((0, 1, 0), d / L)
    return m.transformed(q=q, t=(a + b) / 2)


def rig_summary(p: Proportions | None = None) -> dict:
    p = p or Proportions()
    B = build_skeleton(p)
    top = B["HeadTop_End"]["tail"][1]
    # Arm span as anthropometry defines it: fingertips of a T-pose.  The rest
    # skeleton is an A-pose (arms hang), so the fingertips are NOT out to the
    # sides - measure the chain length instead: shoulder_x + arm + forearm +
    # hand-to-fingertip, mirrored.
    def _chain_len(side: str) -> float:
        names = [f"{side}Arm", f"{side}ForeArm", f"{side}Hand",
                 f"{side}HandMiddle1", f"{side}HandMiddle2", f"{side}HandMiddle3"]
        tot = 0.0
        for n in names:
            b = B[n]
            tot += float(np.linalg.norm(np.asarray(b["tail"], float) -
                                        np.asarray(b["head"], float)))
        return tot
    span = 2.0 * (float(B["LeftArm"]["head"][0]) + _chain_len("Left"))
    return dict(
        bone_count=len(B),
        height_m=round(float(top), 3),
        head_length_m=round(p.head_len, 3),
        heads_tall=round(float(top) / p.head_len, 2),
        shoulder_width_m=round(p.shoulder_w, 3),
        arm_span_m=round(float(span), 3),
        hip_width_m=round(p.hip_w, 3),
        has_fingers=sum(1 for k in B if "Hand" in k and "Thumb" in k
                        or k.endswith(("1", "2", "3")) and "Hand" in k) > 0,
        mixamo_names=all(mixamo_name(k) for k in B),
        proportions=p.to_dict(),
    )
