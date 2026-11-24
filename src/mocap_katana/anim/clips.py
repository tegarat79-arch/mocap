"""Assemble and export the animation library.

    python -m mocap_katana.anim.clips --out assets

Every clip is exported twice:

* **glTF/GLB** - the skinned character + sword + saya in one file, one
  animation per clip, keyed at the real frame rate (60 fps authoring).
* **JSON** - the raw world-space poses, so the clips can be inspected,
  re-timed, blended in engine, or re-exported without regenerating anything.

The sword and scabbard are parented in glTF as follows:

    Armature/Hips  -> (character bones...)
    Armature/Hips  -> Saya            (rigid: mouth + orientation per frame)
    Armature/RightHand -> Katana      (the sword follows the right hand)

but their *animation* is written in world space and converted to local
transforms against their parent, so they stay glued to the hand/hip without
any runtime constraints.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .. import dims
from ..assets import character as ch
from ..assets import katana as kt
from ..gfx import gltf, quat_mul, quat_to_matrix
from . import combat as CB
from . import locomotion as L
from . import poselib as P
from . import sworddraw as SD

FPS = 60.0


# ---------------------------------------------------------------------------
@dataclass
class Clip:
    name: str
    poses: List[P.WorldPose]
    fps: float = FPS
    loop: bool = False
    sword: Optional[List[SD.SwordState]] = None
    saya: Optional[List[SD.SayaState]] = None
    notes: str = ""

    @property
    def frames(self) -> int:
        return len(self.poses)


def _saya_attached(poses: List[P.WorldPose]) -> List[SD.SayaState]:
    """Saya rigidly on the left hip for every frame of a body-only clip."""
    out = []
    for p in poses:
        hip_left = p.joints["Hips"] + np.array([0.095, -0.035, 0.0])
        out.append(SD.saya_on_hip(hip_left, np.array([0.0, 0.0, 1.0])))
    return out


def _sheathed_sword(sayas: List[SD.SayaState]) -> List[SD.SwordState]:
    return [SD._sheathed_state(s) for s in sayas]


# ---------------------------------------------------------------------------
def library() -> List[Clip]:
    clips: List[Clip] = []
    # locomotion (sword sheathed, hand resting on the hilt)
    for name, spec in L.CLIPS.items():
        poses = spec["fn"](spec["frames"])
        sayas = _saya_attached(poses)
        clips.append(Clip(name, poses, loop=spec["loop"], saya=sayas,
                          sword=_sheathed_sword(sayas),
                          notes="Sekiro-style guarded locomotion, sword sheathed"))
    # sword handling
    for name, fn in (("draw_katana", SD.draw_katana),
                     ("sheathe_katana", SD.sheathe_katana)):
        poses, swords, sayas = fn()
        clips.append(Clip(name, poses, sword=swords, saya=sayas,
                          notes="battōjutsu draw" if "draw" in name else "noto (resheath)"))
    # combat: guards, deflects, blocks, attacks, reactions
    for name, spec in CB.CLIPS.items():
        poses, swords, sayas = spec["fn"](spec["frames"])
        clips.append(Clip(name, poses, loop=spec.get("loop", False),
                          sword=swords, saya=sayas,
                          notes="Sekiro-style combat clip"))
    return clips


# ---------------------------------------------------------------------------
def _node_layout(spec: kt.KatanaSpec) -> Tuple[List[gltf.Node], Dict[str, int], Dict[str, int]]:
    """Skeleton nodes + Katana/Saya node indices, Mixamo naming."""
    B = ch.build_skeleton()
    order = list(B)
    idx = {n: i + 1 for i, n in enumerate(order)}
    nodes: List[gltf.Node] = [gltf.Node("Armature", children=[idx[order[0]]])]
    for n in order:
        head = np.asarray(B[n]["head"], float)
        parent = B[n]["parent"]
        local = head - (np.asarray(B[parent]["head"], float) if parent else 0.0)
        nodes.append(gltf.Node(ch.mixamo_name(n),
                               translation=tuple(float(x) for x in local),
                               children=[idx[c] for c in order if B[c]["parent"] == n],
                               extras={"rig_bone": n}))
    # katana under the right hand, saya under the hips
    katana_idx = len(nodes)
    nodes.append(gltf.Node("Katana", mesh=1))
    nodes[idx["RightHand"]].children.append(katana_idx)
    saya_idx = len(nodes)
    nodes.append(gltf.Node("Saya", mesh=2))
    nodes[idx["Hips"]].children.append(saya_idx)
    return nodes, idx, {"katana": katana_idx, "saya": saya_idx}


def _world_of(nodes: List[gltf.Node], idx: Dict[str, int], bone: str) -> np.ndarray:
    """Accumulated rest translation of a bone chain (used for parenting maths)."""
    B = ch.build_skeleton()
    chain = []
    cur = bone
    while cur is not None:
        chain.append(cur)
        cur = B[cur]["parent"]
    T = np.zeros(3)
    for c in chain:
        T = T + np.asarray(B[c]["head"], float) - (
            np.asarray(B[B[c]["parent"]]["head"], float) if B[c]["parent"] else 0.0)
    return T


def _local_trs(parent_world_T: np.ndarray, parent_world_q: np.ndarray,
               world_T: np.ndarray, world_q: np.ndarray
               ) -> Tuple[np.ndarray, np.ndarray]:
    """world TRS -> local TRS relative to the parent's world TRS."""
    from .poselib import _quat_inv
    R = quat_to_matrix(parent_world_q)
    local_T = R.T @ (world_T - parent_world_T)
    local_q = quat_mul(_quat_inv(parent_world_q), world_q)
    return local_T, local_q


def clip_to_channels(clip: Clip, nodes, idx, special) -> Dict[int, Dict[str, Tuple[np.ndarray, np.ndarray]]]:
    """Convert a clip's world poses into per-node glTF TRS channels."""
    times = np.arange(clip.frames) / clip.fps
    chan: Dict[int, Dict[str, Tuple[np.ndarray, np.ndarray]]] = {}

    # --- character --------------------------------------------------------
    trans_all: Dict[str, List[np.ndarray]] = {n: [] for n in P.BONES}
    rot_all: Dict[str, List[np.ndarray]] = {n: [] for n in P.BONES}
    for p in clip.poses:
        tr, ro = P.local_transforms(p)
        for n in P.BONES:
            trans_all[n].append(tr.get(n, np.zeros(3)))
            rot_all[n].append(ro.get(n, np.array([0, 0, 0, 1.0])))
    for n in P.BONES:
        i = idx[n]
        chan[i] = {"translation": (times, np.asarray(trans_all[n], np.float32)),
                   "rotation": (times, np.asarray(rot_all[n], np.float32))}

    # --- sword: world transform -> local under the right hand -------------
    if clip.sword:
        hand_world_T, hand_world_q = _bone_world(clip, "RightHand")
        Ts, Qs = [], []
        for k, sw in enumerate(clip.sword):
            M = sw.matrix()
            q = _mat_to_quat(M[:3, :3])
            Ts.append(M[:3, 3])
            Qs.append(q)
        Ts = np.asarray(Ts)
        Qs = np.asarray(Qs)
        loc_T, loc_q = [], []
        for k in range(len(Ts)):
            t, q = _local_trs(hand_world_T[k], hand_world_q[k], Ts[k], Qs[k])
            loc_T.append(t)
            loc_q.append(q)
        chan[special["katana"]] = {"translation": (times, np.asarray(loc_T, np.float32)),
                                   "rotation": (times, np.asarray(loc_q, np.float32))}
    # --- saya: world transform -> local under the hips --------------------
    if clip.saya:
        hip_world_T, hip_world_q = _bone_world(clip, "Hips")
        Ts, Qs = [], []
        for k, sa in enumerate(clip.saya):
            M = sa.matrix()
            Ts.append(M[:3, 3])
            Qs.append(_mat_to_quat(M[:3, :3]))
        loc_T, loc_q = [], []
        for k in range(len(Ts)):
            t, q = _local_trs(hip_world_T[k], hip_world_q[k], np.asarray(Ts[k]),
                              np.asarray(Qs[k]))
            loc_T.append(t)
            loc_q.append(q)
        chan[special["saya"]] = {"translation": (times, np.asarray(loc_T, np.float32)),
                                 "rotation": (times, np.asarray(loc_q, np.float32))}
    return chan


def _bone_world(clip: Clip, bone: str) -> Tuple[np.ndarray, np.ndarray]:
    """World position + rotation of a bone for every frame (from the solver)."""
    Ts, Qs = [], []
    for p in clip.poses:
        tr, ro = P.local_transforms(p)
        # forward kinematics just for this chain
        chain = []
        cur = bone
        while cur is not None:
            chain.append(cur)
            cur = P.PARENTS[cur]
        T = np.asarray(P.BONES[chain[-1]]["head"], float) + tr.get(chain[-1], np.zeros(3))
        q = ro.get(chain[-1], np.array([0, 0, 0, 1.0]))
        for c in reversed(chain[:-1]):
            R = quat_to_matrix(q)
            T = T + R @ tr.get(c, np.zeros(3))
            q = quat_mul(q, ro.get(c, np.array([0, 0, 0, 1.0])))
        Ts.append(T)
        Qs.append(q)
    return np.asarray(Ts), np.asarray(Qs)


def _mat_to_quat(R: np.ndarray) -> np.ndarray:
    from .poselib import _mat_to_quat as f
    return f(R)


# ---------------------------------------------------------------------------
def build_library_glb(out_path: str, spec: kt.KatanaSpec | None = None) -> dict:
    spec = spec or kt.KatanaSpec()
    clips = library()
    nodes, idx, special = _node_layout(spec)

    # --- meshes: character (skinned) + katana + saya ----------------------
    body_mesh, sk = ch.build_body()
    joints, weights = sk["joints"], sk["weights"]
    per_mat = sk["material_per_vertex"]
    char_mats = [
        gltf.Material("skin_male", (0.62, 0.45, 0.36, 1.0), 0.0, 0.62),
        gltf.Material("cloth_gambeson", (0.13, 0.13, 0.15, 1.0), 0.0, 0.85),
        gltf.Material("leather_boots", (0.09, 0.07, 0.06, 1.0), 0.0, 0.75),
        gltf.Material("metal_buckles", (0.35, 0.34, 0.33, 1.0), 0.9, 0.45),
    ]
    char_prims = []
    for mi in range(len(char_mats)):
        sel = np.nonzero(per_mat == mi)[0]
        if len(sel) == 0:
            continue
        remap = -np.ones(len(body_mesh.v), np.int64)
        remap[sel] = np.arange(len(sel))
        faces = body_mesh.f[np.all(np.isin(body_mesh.f, sel), axis=1)]
        if len(faces) == 0:
            continue
        char_prims.append(gltf.Primitive(
            positions=np.asarray(body_mesh.v[sel], np.float32),
            triangles=remap[faces].astype(np.uint32),
            normals=np.asarray(body_mesh.n[sel], np.float32),
            uvs=np.asarray(body_mesh.uv[sel], np.float32),
            material=mi, joints=joints[sel].astype(np.uint16),
            weights=weights[sel].astype(np.float32)))

    kparts = kt.build_katana(spec)
    k_names = ["blade", "habaki", "tsuba", "tsuka"]
    k_prims = [gltf.Primitive(
        positions=np.asarray(kparts[n].v, np.float32),
        triangles=np.asarray(kparts[n].f, np.uint32),
        normals=np.asarray(kparts[n].n, np.float32),
        uvs=np.asarray(kparts[n].uv, np.float32), material=4 + i)
        for i, n in enumerate(k_names)]
    sparts = kt.build_saya(spec)
    s_prims = [gltf.Primitive(
        positions=np.asarray(sparts[n].v, np.float32),
        triangles=np.asarray(sparts[n].f, np.uint32),
        normals=np.asarray(sparts[n].n, np.float32),
        uvs=np.asarray(sparts[n].uv, np.float32), material=mi)
        for mi, n in enumerate(("saya", "sageo"))]

    mats = char_mats + [gltf.Material(**m) for m in kt.materials()]

    # a body node that actually carries the skinned mesh
    body_node_idx = len(nodes)
    nodes.append(gltf.Node("Body", mesh=0, skin=0))
    nodes[0].children.append(body_node_idx)

    ibm = _ibm()
    anims = []
    for clip in clips:
        chan = clip_to_channels(clip, nodes, idx, special)
        anims.append(gltf.Animation(clip.name, chan))

    gltf.write_glb_with_ibm(out_path, nodes, meshes=[char_prims, k_prims, s_prims],
                            materials=mats,
                            skins=[{"name": "heroic_male_skin",
                                    "joints": [idx[n] for n in P.BONES]}],
                            ibm=ibm, scene_name="sekiro_heroic_male",
                            animations=anims)
    info = gltf.validate_glb(out_path)
    info["clips"] = {c.name: dict(frames=c.frames, seconds=round(c.frames / c.fps, 3),
                                 loop=c.loop) for c in clips}
    return info


def _ibm() -> np.ndarray:
    from ..assets.build import _inverse_bind_matrices
    B = ch.build_skeleton()
    return _inverse_bind_matrices(B, list(B))


# ---------------------------------------------------------------------------
def write_clip_json(out_dir: str, clips: Sequence[Clip]) -> None:
    os.makedirs(out_dir, exist_ok=True)
    index = []
    for c in clips:
        data = dict(name=c.name, fps=c.fps, frames=c.frames, loop=c.loop,
                    notes=c.notes, bones=list(P.BONES),
                    poses=[{k: [round(float(x), 5) for x in v]
                            for k, v in p.joints.items()} for p in c.poses])
        if c.sword:
            data["sword"] = [dict(tsuba=[round(float(x), 5) for x in s.tsuba],
                                  axis=[round(float(x), 5) for x in s.axis],
                                  edge_up=[round(float(x), 5) for x in s.edge_up],
                                  sheathed=round(float(s.sheathed), 3))
                             for s in c.sword]
        if c.saya:
            data["saya"] = [dict(koiguchi=[round(float(x), 5) for x in s.koiguchi],
                                 axis=[round(float(x), 5) for x in s.axis])
                            for s in c.saya]
        path = os.path.join(out_dir, f"{c.name}.json")
        with open(path, "w") as fh:
            json.dump(data, fh)
        index.append(dict(name=c.name, frames=c.frames,
                          seconds=round(c.frames / c.fps, 3), loop=c.loop,
                          file=os.path.basename(path), notes=c.notes))
    with open(os.path.join(out_dir, "index.json"), "w") as fh:
        json.dump(index, fh, indent=2)


def build_library_fbx(out_path: str, clips: Sequence[Clip] | None = None) -> str:
    """Write every clip as a take in one ASCII FBX.

    FBX euler curves are XYZ degrees in the same Y-up space as the GLB (both
    come from ``poselib.local_transforms``), so the file drops straight into
    Maya / MotionBuilder / Unity with one take per clip.
    """
    clips = list(clips if clips is not None else library())
    nodes, idx, special = _node_layout(kt.KatanaSpec())
    # parent map for the FBX connections
    parents: Dict[str, str] = {}
    B = ch.build_skeleton()
    for n in list(B):
        p = B[n]["parent"]
        parents[ch.mixamo_name(n)] = ch.mixamo_name(p) if p else ""
    parents["Katana"] = ch.mixamo_name("RightHand")
    parents["Saya"] = ch.mixamo_name("Hips")
    parents["Armature"] = ""

    def _euler_deg(q: np.ndarray) -> np.ndarray:
        """Quaternion (xyzw) -> XYZ euler in degrees, FBX-compatible order."""
        x, y, z, w = [float(v) for v in q]
        sinr = 2.0 * (w * x + y * z)
        cosr = 1.0 - 2.0 * (x * x + y * y)
        roll = math.atan2(sinr, cosr)
        sinp = 2.0 * (w * y - z * x)
        sinp = max(-1.0, min(1.0, sinp))
        pitch = math.asin(sinp)
        siny = 2.0 * (w * z + x * y)
        cosy = 1.0 - 2.0 * (y * y + z * z)
        yaw = math.atan2(siny, cosy)
        return np.degrees([roll, pitch, yaw])

    anims = []
    for c in clips:
        chan = clip_to_channels(c, nodes, idx, special)   # node index -> TRS
        curves: Dict[str, Dict[str, np.ndarray]] = {}
        for ni, chmap in chan.items():
            name = nodes[ni].name
            T = chmap["translation"][1]
            q = chmap["rotation"][1]
            curves[name] = {
                "T": np.asarray(T, float),
                "R": np.asarray([_euler_deg(x) for x in q], float),
            }
        anims.append((c.name, curves))
    gltf.write_fbx_ascii_skeleton(nodes, parents, anims, clips[0].fps, out_path)
    return out_path


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="assets")
    ap.add_argument("--no-fbx", action="store_true")
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    clips = library()
    info = build_library_glb(os.path.join(a.out, "heroic_male_animations.glb"))
    write_clip_json(os.path.join(a.out, "clips"), clips)
    if not a.no_fbx:
        p = build_library_fbx(os.path.join(a.out, "heroic_male_animations.fbx"), clips)
        print(f"  fbx takes -> {p}")
    print(json.dumps({k: v for k, v in info.items() if k != "clips"}, indent=1)[:600])
    for name, c in info["clips"].items():
        print(f"  {name:18s} {c['frames']:4d} frames  {c['seconds']:.2f}s  loop={c['loop']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
