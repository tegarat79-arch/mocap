"""Build all assets and export them as GLB (+ FBX skeleton).

    python -m mocap_katana.assets.build --out assets

Produces (in ``assets/``):

    character_heroic_male.glb   skinned body + 51-bone Mixamo-named skeleton
    katana.glb                  blade, habaki, tsuba, tsuka  (+ steel/iron PBR)
    saya.glb                    scabbard, fittings, sageo cord
    stage_sekiro.glb            reference courtyard, metric scale
    skeleton_heroic_male.fbx    the same skeleton as an FBX joint tree
    dimensions.json             every real-world dimension used
    CHARACTER_RIG.md            bone table, proportions, retarget notes

Meshes are generated procedurally (see ``character.py``/``katana.py``), so the
repo stays small and the licence is clean; swap in a higher-poly character
later as long as the bone names match.
"""
from __future__ import annotations

import argparse
import json
import os
from typing import Dict, List, Sequence, Tuple

import numpy as np

from .. import dims
from ..gfx import gltf
from . import character as ch
from . import env as envmod
from . import katana as kt


# ---------------------------------------------------------------------------
def _prim_from_mesh(mesh, material: int) -> gltf.Primitive:
    return gltf.Primitive(positions=np.asarray(mesh.v, np.float32),
                          triangles=np.asarray(mesh.f, np.uint32),
                          normals=np.asarray(mesh.n, np.float32),
                          uvs=np.asarray(mesh.uv, np.float32),
                          material=material)


def _split_by_material(mesh, per_vertex_mat, mats) -> list:
    """Split a merged mesh into one primitive per material index."""
    prims = []
    for mi, m in enumerate(mats):
        sel = np.nonzero(per_vertex_mat == mi)[0]
        if len(sel) == 0:
            continue
        remap = -np.ones(len(mesh.v), np.int64)
        remap[sel] = np.arange(len(sel))
        faces = mesh.f[np.all(np.isin(mesh.f, sel), axis=1)]
        if len(faces) == 0:
            continue
        prim = gltf.Primitive(
            positions=np.asarray(mesh.v[sel], np.float32),
            triangles=remap[faces].astype(np.uint32),
            normals=np.asarray(mesh.n[sel], np.float32),
            uvs=np.asarray(mesh.uv[sel], np.float32),
            material=mi)
        prims.append((prim, sel))
    return prims


# ---------------------------------------------------------------------------
def build_character(out_dir: str) -> dict:
    mesh, sk = ch.build_body()
    joints = sk["joints"]
    weights = sk["weights"]
    per_mat = sk["material_per_vertex"]
    joint_names = [str(n) for n in sk["joint_names"]]

    # materials: skin, cloth, leather, metal
    mats = [
        gltf.Material("skin_male", base_color=(0.62, 0.45, 0.36, 1.0),
                      metallic=0.0, roughness=0.62),
        gltf.Material("cloth_gambeson", base_color=(0.13, 0.13, 0.15, 1.0),
                      metallic=0.0, roughness=0.85),
        gltf.Material("leather_boots", base_color=(0.09, 0.07, 0.06, 1.0),
                      metallic=0.0, roughness=0.75),
        gltf.Material("metal_buckles", base_color=(0.35, 0.34, 0.33, 1.0),
                      metallic=0.9, roughness=0.45),
    ]
    prims = []
    for mi in range(len(mats)):
        sel = np.nonzero(per_mat == mi)[0]
        if len(sel) == 0:
            continue
        remap = -np.ones(len(mesh.v), np.int64)
        remap[sel] = np.arange(len(sel))
        faces = mesh.f[np.all(np.isin(mesh.f, sel), axis=1)]
        if len(faces) == 0:
            continue
        p = gltf.Primitive(
            positions=np.asarray(mesh.v[sel], np.float32),
            triangles=remap[faces].astype(np.uint32),
            normals=np.asarray(mesh.n[sel], np.float32),
            uvs=np.asarray(mesh.uv[sel], np.float32),
            material=mi,
            joints=joints[sel].astype(np.uint16),
            weights=weights[sel].astype(np.float32))
        prims.append(p)

    # scene graph: armature root node -> bone nodes -> mesh node
    B = ch.build_skeleton()
    order: List[str] = list(B)
    node_index = {n: i + 1 for i, n in enumerate(order)}
    nodes: List[gltf.Node] = [gltf.Node("Armature", children=[node_index[order[0]]])]
    for n in order:
        head = np.asarray(B[n]["head"], float)
        parent = B[n]["parent"]
        local = head - (np.asarray(B[parent]["head"], float) if parent else 0.0)
        # glTF stores translation in the parent's frame; bones here are not
        # rotated relative to each other in rest, so head-parent is correct.
        nodes.append(gltf.Node(
            ch.mixamo_name(n),
            translation=tuple(float(x) for x in local),
            children=[node_index[c] for c in order if B[c]["parent"] == n],
            extras={"rig_bone": n,
                    "tail": [round(float(x), 5) for x in B[n]["tail"]]}))
    mesh_node = gltf.Node("Body", mesh=0, skin=0)
    nodes.append(mesh_node)
    nodes[0].children.append(len(nodes) - 1)

    skin = {"name": "heroic_male_skin",
            "joints": [node_index[n] for n in order],
            "inverseBindMatrices": None}
    # skinned mesh + skinning needs inverse bind matrices: write them
    ibm = _inverse_bind_matrices(B, order)
    path = os.path.join(out_dir, "character_heroic_male.glb")
    # glTF writer expects the IBM accessor; we add it through a small helper
    gltf.write_glb_with_ibm(path, nodes, meshes=[prims], materials=mats,
                            skins=[skin], ibm=ibm, scene_name="heroic_male")
    info = gltf.validate_glb(path)
    info["bones"] = len(order)
    info["vertices"] = len(mesh.v)
    return info


def _inverse_bind_matrices(B: Dict[str, dict], order: List[str]) -> np.ndarray:
    """Inverse bind matrices: one 4x4 per joint, world-space rest pose."""
    out = []
    for n in order:
        # accumulate parent transforms up to the root
        chain = []
        cur = n
        while cur is not None:
            chain.append(cur)
            cur = B[cur]["parent"]
        M = np.eye(4)
        for c in reversed(chain):
            head = np.asarray(B[c]["head"], float)
            parent = B[c]["parent"]
            local = head - (np.asarray(B[parent]["head"], float) if parent else 0.0)
            T = np.eye(4)
            T[:3, 3] = local
            M = M @ T
        out.append(np.linalg.inv(M))
    return np.stack(out).astype(np.float32)


# ---------------------------------------------------------------------------
def build_katana(out_dir: str, spec: kt.KatanaSpec | None = None) -> dict:
    spec = spec or kt.KatanaSpec()
    parts = kt.build_katana(spec)
    mats = [gltf.Material(**m) for m in kt.materials()[:4]]
    names = ["blade", "habaki", "tsuba", "tsuka"]
    prims = []
    nodes = [gltf.Node("Katana", children=list(range(1, 1 + len(names))))]
    for i, n in enumerate(names):
        m = parts[n]
        prims.append(_prim_from_mesh(m, i))
        nodes.append(gltf.Node(n, mesh=0))
    path = os.path.join(out_dir, "katana.glb")
    gltf.write_glb(path, nodes, meshes=[prims], materials=mats,
                   scene_name="katana")
    info = gltf.validate_glb(path)
    info.update(kt.check_dimensions(spec))
    return info


def build_saya(out_dir: str, spec: kt.KatanaSpec | None = None) -> dict:
    spec = spec or kt.KatanaSpec()
    parts = kt.build_saya(spec)
    mats = [gltf.Material(**kt.materials()[4]),
            gltf.Material(**kt.materials()[5])]
    prims = [_prim_from_mesh(parts["saya"], 0), _prim_from_mesh(parts["sageo"], 1)]
    nodes = [gltf.Node("Saya", children=[1, 2]),
             gltf.Node("saya_body", mesh=0), gltf.Node("sageo", mesh=0)]
    path = os.path.join(out_dir, "saya.glb")
    gltf.write_glb(path, nodes, meshes=[prims], materials=mats, scene_name="saya")
    info = gltf.validate_glb(path)
    info["koiguchi_x_m"] = round(spec.tsuka * 0 + 0.0, 4)
    return info


def build_stage(out_dir: str) -> dict:
    stage = envmod.build_stage()
    mats = [gltf.Material(**m) for m in envmod.materials()]
    mat_of = {"ground": 0, "steps": 1, "engawa": 2, "torii_l": 3, "torii_r": 3,
              "lintel": 3, "lantern": 4, "lantern2": 4}
    prims = [_prim_from_mesh(m, mat_of[k]) for k, m in stage.items()]
    nodes = [gltf.Node("Stage", children=list(range(1, 1 + len(stage))))]
    for k in stage:
        nodes.append(gltf.Node(k, mesh=0))
    path = os.path.join(out_dir, "stage_sekiro.glb")
    gltf.write_glb(path, nodes, meshes=[prims], materials=mats,
                   scene_name="temple_courtyard")
    info = gltf.validate_glb(path)
    info.update(envmod.check_scale())
    return info


# ---------------------------------------------------------------------------
def write_dimensions(out_dir: str, spec: kt.KatanaSpec) -> None:
    d = dict(katana=spec.to_dict(), katana_constants=dims.as_dict(),
             character=ch.rig_summary(), stage=envmod.check_scale())
    with open(os.path.join(out_dir, "dimensions.json"), "w") as fh:
        json.dump(d, fh, indent=2)


def write_character_doc(out_dir: str) -> None:
    B = ch.build_skeleton()
    rows = "\n".join(
        f"| `{ch.mixamo_name(n)}` | {B[n]['parent'] or '-'} | "
        f"{B[n]['head'][1]:.3f} |" for n in B)
    doc = f"""# Character rig — heroic male (Maximo-class proportions)

Generated by `python -m mocap_katana.assets.build`.

| property | value |
|---|---|
| height | {ch.rig_summary()['height_m']} m |
| heads tall | {ch.rig_summary()['heads_tall']} |
| shoulder width | {ch.rig_summary()['shoulder_width_m']} m |
| arm span (fingertips) | {ch.rig_summary()['arm_span_m']} m |
| bones | {ch.rig_summary()['bone_count']} |
| naming | Mixamo (`mixamorig:...`) |
| units | metres, Y-up, origin between the feet |
| facing | +Z |

## Bones (head height above the floor, metres)

| bone | parent | head y |
|---|---|---|
{rows}

## Retarget notes

* Bone names match Mixamo, so Mixamo clips, UE4/5 mannequin retargets and
  Maya HumanIK all map without a translation table.
* The T/A-pose is an 8° A-pose; the mocap layer writes **world-space** joint
  matrices per frame, so retargeting is a pure local-rotation solve
  (`q_local = q_parent^-1 * q_world`) and works on any A/T-pose rig.
* Fingers are 3-bone (thumb 2-bone) and deliberately included: sword grips
  need them (`anim/grips.py` drives them from the hilt geometry).
* The mesh is a correct-volume proxy, not a final character: replace it with a
  high-poly skinned mesh that uses the same bone names, everything downstream
  keeps working.
"""
    with open(os.path.join(out_dir, "CHARACTER_RIG.md"), "w") as fh:
        fh.write(doc)


def write_fbx(out_dir: str) -> dict:
    B = ch.build_skeleton()
    order = list(B)
    nodes = []
    for n in order:
        head = np.asarray(B[n]["head"], float)
        parent = B[n]["parent"]
        local = head - (np.asarray(B[parent]["head"], float) if parent else 0.0)
        nodes.append(gltf.Node(ch.mixamo_name(n), translation=tuple(local)))
    bones = {ch.mixamo_name(n): (ch.mixamo_name(B[n]["parent"])
                                if B[n]["parent"] else "")
             for n in order}
    path = os.path.join(out_dir, "skeleton_heroic_male.fbx")
    gltf.write_fbx_ascii_skeleton(nodes, bones, [], 30.0, path)
    return dict(path=path, bytes=os.path.getsize(path), joints=len(nodes))


# ---------------------------------------------------------------------------
def build_all(out_dir: str = "assets", spec: kt.KatanaSpec | None = None) -> dict:
    os.makedirs(out_dir, exist_ok=True)
    spec = spec or kt.KatanaSpec()
    report = {
        "character": build_character(out_dir),
        "katana": build_katana(out_dir, spec),
        "saya": build_saya(out_dir, spec),
        "stage": build_stage(out_dir),
        "fbx": write_fbx(out_dir),
    }
    write_dimensions(out_dir, spec)
    write_character_doc(out_dir)
    with open(os.path.join(out_dir, "build_report.json"), "w") as fh:
        json.dump(report, fh, indent=2, default=str)
    return report


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="assets")
    ap.add_argument("--total-length", type=float, default=None,
                    help="rescale the katana to this kashira->kissaki length (m)")
    a = ap.parse_args(argv)
    spec = kt.KatanaSpec()
    if a.total_length:
        spec = spec.scaled_to_total(a.total_length)
    rep = build_all(a.out, spec)
    for k, v in rep.items():
        print(f"{k:10s}", {kk: vv for kk, vv in list(v.items())[:6]})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
