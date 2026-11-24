"""glTF 2.0 binary writer with skeletal animation (no Blender needed).

Deliberately small and dependency-free so the asset pipeline runs anywhere:

    from mocap_katana.gfx import gltf
    nodes = [gltf.Node("root", children=[1]), gltf.Node("bone", translation=(0,1,0))]
    gltf.write_glb("out.glb", nodes, meshes=[...], animations=[...])

Conventions
-----------
* right-handed, +Y up, +Z towards the viewer (identical to Blender's default
  export and to Unity's Y-up import), units = metres.
* TRS per node; bones are plain nodes, skin joints by node index.
* Materials use PBR metallic-roughness so the katana reads correctly in any
  viewer/engine without textures.
"""
from __future__ import annotations

import base64
import json
import struct
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

# component types
FLOAT = 5126
UNSIGNED_SHORT = 5123
UNSIGNED_INT = 5125
ARRAY_BUFFER = 34962
ELEMENT_ARRAY_BUFFER = 34963


@dataclass
class Node:
    name: str
    translation: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    rotation: Tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0)  # xyzw
    scale: Tuple[float, float, float] = (1.0, 1.0, 1.0)
    children: List[int] = field(default_factory=list)
    mesh: Optional[int] = None
    skin: Optional[int] = None
    extras: dict = field(default_factory=dict)

    def to_json(self) -> dict:
        d: dict = {"name": self.name}
        if any(abs(v) > 1e-9 for v in self.translation):
            d["translation"] = [float(v) for v in self.translation]
        if abs(self.rotation[3] - 1.0) > 1e-9 or any(
                abs(v) > 1e-9 for v in self.rotation[:3]):
            d["rotation"] = [float(v) for v in self.rotation]
        if any(abs(v - 1.0) > 1e-9 for v in self.scale):
            d["scale"] = [float(v) for v in self.scale]
        if self.children:
            d["children"] = list(self.children)
        if self.mesh is not None:
            d["mesh"] = self.mesh
        if self.skin is not None:
            d["skin"] = self.skin
        if self.extras:
            d["extras"] = self.extras
        return d


@dataclass
class Primitive:
    """One draw call of a mesh; vertices in node space, metres."""
    positions: np.ndarray            # (V,3)
    triangles: np.ndarray            # (F,3) uint
    normals: Optional[np.ndarray] = None
    uvs: Optional[np.ndarray] = None
    material: Optional[int] = None
    joints: Optional[np.ndarray] = None    # (V,4) int
    weights: Optional[np.ndarray] = None   # (V,4) float


@dataclass
class Material:
    name: str
    base_color: Tuple[float, float, float, float] = (0.8, 0.8, 0.8, 1.0)
    metallic: float = 0.0
    roughness: float = 0.7
    emissive: Tuple[float, float, float] = (0.0, 0.0, 0.0)


@dataclass
class Animation:
    name: str
    # node index -> dict with keys "translation"/"rotation"/"scale" ->
    # (times (T,), values (T,3) or (T,4) quaternions)
    channels: Dict[int, Dict[str, Tuple[np.ndarray, np.ndarray]]]
    start: float = 0.0

    def duration(self) -> float:
        t = self.start
        for ch in self.channels.values():
            for times, _ in ch.values():
                if len(times):
                    t = max(t, float(times[-1]))
        return t


class _Buffer:
    def __init__(self) -> None:
        self.blobs: List[bytes] = []
        self.views: List[dict] = []
        self.accessors: List[dict] = []

    def add(self, arr: np.ndarray, kind: str, component: int,
            target: Optional[int] = None, minmax: bool = False) -> int:
        data = np.ascontiguousarray(arr).tobytes()
        off = sum(len(b) for b in self.blobs)
        while off % 4:
            self.blobs.append(b"\x00")
            off += 1
        self.blobs.append(data)
        view = {"buffer": 0, "byteOffset": off, "byteLength": len(data)}
        if target:
            view["target"] = target
        self.views.append(view)
        acc: dict = {"bufferView": len(self.views) - 1, "componentType": component,
                     "count": int(arr.shape[0]), "type": kind}
        if minmax and arr.size:
            mn = np.atleast_1d(np.min(arr, axis=0))
            mx = np.atleast_1d(np.max(arr, axis=0))
            acc["min"] = [float(x) for x in mn]
            acc["max"] = [float(x) for x in mx]
        self.accessors.append(acc)
        return len(self.accessors) - 1


def _quat_from_matrix(R: np.ndarray) -> np.ndarray:
    """3x3 rotation -> xyzw quaternion (robust branchless-ish)."""
    m = R
    tr = m[0, 0] + m[1, 1] + m[2, 2]
    if tr > 0:
        s = np.sqrt(tr + 1.0) * 2
        w = 0.25 * s
        x = (m[2, 1] - m[1, 2]) / s
        y = (m[0, 2] - m[2, 0]) / s
        z = (m[1, 0] - m[0, 1]) / s
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = np.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2
        w = (m[2, 1] - m[1, 2]) / s
        x = 0.25 * s
        y = (m[0, 1] + m[1, 0]) / s
        z = (m[0, 2] + m[2, 0]) / s
    elif m[1, 1] > m[2, 2]:
        s = np.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2
        w = (m[0, 2] - m[2, 0]) / s
        x = (m[0, 1] + m[1, 0]) / s
        y = 0.25 * s
        z = (m[1, 2] + m[2, 1]) / s
    else:
        s = np.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2
        w = (m[1, 0] - m[0, 1]) / s
        x = (m[0, 2] + m[2, 0]) / s
        y = (m[1, 2] + m[2, 1]) / s
        z = 0.25 * s
    q = np.array([x, y, z, w], float)
    n = np.linalg.norm(q)
    return q / n if n > 1e-9 else np.array([0.0, 0.0, 0.0, 1.0])


def write_glb_with_ibm(path: str, nodes: Sequence[Node], meshes, materials,
                       skins, ibm: np.ndarray, scene_name: str = "scene",
                       animations: Sequence["Animation"] = ()) -> None:
    """write_glb variant that also stores inverse bind matrices for skins."""
    # build the binary buffer through the normal writer, then patch the skin
    # accessor: simplest correct approach is to serialise here with the IBM.
    buf = _Buffer()
    gl_meshes = []
    for prims in meshes:
        out = {"primitives": []}
        for p in prims:
            pos = np.asarray(p.positions, np.float32).reshape(-1, 3)
            tri = np.asarray(p.triangles, np.uint32).reshape(-1, 3)
            attrs = {"POSITION": buf.add(pos, "VEC3", FLOAT, ARRAY_BUFFER, minmax=True)}
            if p.normals is not None:
                attrs["NORMAL"] = buf.add(np.asarray(p.normals, np.float32),
                                          "VEC3", FLOAT, ARRAY_BUFFER)
            if p.uvs is not None:
                attrs["TEXCOORD_0"] = buf.add(np.asarray(p.uvs, np.float32),
                                              "VEC2", FLOAT, ARRAY_BUFFER)
            if p.joints is not None and p.weights is not None:
                attrs["JOINTS_0"] = buf.add(np.asarray(p.joints, np.uint16),
                                            "VEC4", UNSIGNED_SHORT, ARRAY_BUFFER)
                attrs["WEIGHTS_0"] = buf.add(np.asarray(p.weights, np.float32),
                                             "VEC4", FLOAT, ARRAY_BUFFER)
            prim = {"attributes": attrs, "mode": 4,
                    "indices": buf.add(tri.reshape(-1), "SCALAR",
                                       UNSIGNED_INT, ELEMENT_ARRAY_BUFFER)}
            if p.material is not None:
                prim["material"] = p.material
            out["primitives"].append(prim)
        gl_meshes.append(out)

    gl_skins = []
    ibm_flat = np.asarray(ibm, np.float32).reshape(-1, 16)
    ibm_acc = buf.add(ibm_flat, "MAT4", FLOAT)
    for sk in skins:
        gl_skins.append({"name": sk.get("name", "skin"), "joints": sk["joints"],
                         "inverseBindMatrices": ibm_acc})

    gl_mats = [{
        "name": m.name,
        "pbrMetallicRoughness": {
            "baseColorFactor": [float(c) for c in m.base_color],
            "metallicFactor": float(m.metallic),
            "roughnessFactor": float(m.roughness)},
        "emissiveFactor": [float(c) for c in m.emissive],
        "doubleSided": True} for m in materials]

    gl_anims = []
    for a in animations:
        samplers, channels = [], []
        for node_idx, chans in a.channels.items():
            for prop, (times, values) in chans.items():
                times = np.asarray(times, np.float32)
                values = np.asarray(values, np.float32)
                if prop == "rotation":
                    for k in range(1, len(values)):
                        if float(values[k] @ values[k - 1]) < 0:
                            values[k] *= -1.0
                tacc = buf.add(times, "SCALAR", FLOAT, minmax=True)
                vacc = buf.add(values, "VEC4" if prop == "rotation" else "VEC3", FLOAT)
                samplers.append({"input": tacc, "output": vacc,
                                 "interpolation": "LINEAR"})
                channels.append({"sampler": len(samplers) - 1,
                                 "target": {"node": node_idx, "path": prop}})
        gl_anims.append({"name": a.name, "samplers": samplers, "channels": channels})

    blob = b"".join(buf.blobs)
    doc = {
        "asset": {"version": "2.0", "generator": "mocap-katana gltf writer"},
        "scene": 0, "scenes": [{"name": scene_name, "nodes": [0]}],
        "nodes": [n.to_json() for n in nodes],
        "buffers": [{"byteLength": len(blob)}],
        "bufferViews": buf.views, "accessors": buf.accessors,
        "meshes": gl_meshes, "materials": gl_mats, "skins": gl_skins,
    }
    if gl_anims:
        doc["animations"] = gl_anims
    js = json.dumps(doc, separators=(",", ":")).encode()
    js += b" " * ((4 - len(js) % 4) % 4)
    blob += b"\x00" * ((4 - len(blob) % 4) % 4)
    total = 12 + 8 + len(js) + 8 + len(blob)
    with open(path, "wb") as fh:
        fh.write(struct.pack("<III", 0x46546C67, 2, total))
        fh.write(struct.pack("<II", len(js), 0x4E4F534A))
        fh.write(js)
        fh.write(struct.pack("<II", len(blob), 0x004E4942))
        fh.write(blob)


def write_glb(path: str, nodes: Sequence[Node],
              meshes: Sequence[Sequence[Primitive]] = (),
              materials: Sequence[Material] = (),
              animations: Sequence[Animation] = (),
              skins: Sequence[dict] = (),
              scene_name: str = "katana") -> None:
    buf = _Buffer()
    gl_meshes = []
    for prims in meshes:
        out = {"primitives": []}
        for p in prims:
            pos = np.asarray(p.positions, np.float32).reshape(-1, 3)
            tri = np.asarray(p.triangles, np.uint32).reshape(-1, 3)
            attrs = {"POSITION": buf.add(pos, "VEC3", FLOAT, ARRAY_BUFFER, minmax=True)}
            if p.normals is not None:
                attrs["NORMAL"] = buf.add(np.asarray(p.normals, np.float32),
                                          "VEC3", FLOAT, ARRAY_BUFFER)
            if p.uvs is not None:
                attrs["TEXCOORD_0"] = buf.add(np.asarray(p.uvs, np.float32),
                                              "VEC2", FLOAT, ARRAY_BUFFER)
            if p.joints is not None and p.weights is not None:
                attrs["JOINTS_0"] = buf.add(np.asarray(p.joints, np.uint16),
                                            "VEC4", UNSIGNED_SHORT, ARRAY_BUFFER)
                attrs["WEIGHTS_0"] = buf.add(np.asarray(p.weights, np.float32),
                                             "VEC4", FLOAT, ARRAY_BUFFER)
            prim = {"attributes": attrs, "mode": 4,
                    "indices": buf.add(tri.reshape(-1), "SCALAR",
                                       UNSIGNED_INT, ELEMENT_ARRAY_BUFFER)}
            if p.material is not None:
                prim["material"] = p.material
            out["primitives"].append(prim)
        gl_meshes.append(out)

    gl_mats = []
    for m in materials:
        gl_mats.append({
            "name": m.name,
            "pbrMetallicRoughness": {
                "baseColorFactor": [float(c) for c in m.base_color],
                "metallicFactor": float(m.metallic),
                "roughnessFactor": float(m.roughness),
            },
            "emissiveFactor": [float(c) for c in m.emissive],
            "doubleSided": True,
        })

    gl_anims = []
    for a in animations:
        samplers, channels = [], []
        for node_idx, chans in a.channels.items():
            for prop, (times, values) in chans.items():
                times = np.asarray(times, np.float32)
                values = np.asarray(values, np.float32)
                if prop == "rotation":
                    # keep quaternions on the same hemisphere -> no flips
                    for k in range(1, len(values)):
                        if float(values[k] @ values[k - 1]) < 0:
                            values[k] *= -1.0
                path_ = {"translation": "translation", "rotation": "rotation",
                         "scale": "scale"}[prop]
                tacc = buf.add(times, "SCALAR", FLOAT, minmax=True)
                vacc = buf.add(values, "VEC4" if prop == "rotation" else "VEC3",
                               FLOAT)
                samplers.append({"input": tacc, "output": vacc,
                                 "interpolation": "LINEAR"})
                channels.append({"sampler": len(samplers) - 1,
                                 "target": {"node": node_idx, "path": path_}})
        gl_anims.append({"name": a.name, "samplers": samplers, "channels": channels})

    blob = b"".join(buf.blobs)
    doc = {
        "asset": {"version": "2.0", "generator": "mocap-katana gltf writer"},
        "scene": 0,
        "scenes": [{"name": scene_name, "nodes": [0]}],
        "nodes": [n.to_json() for n in nodes],
        "buffers": [{"byteLength": len(blob)}],
        "bufferViews": buf.views,
        "accessors": buf.accessors,
    }
    if gl_meshes:
        doc["meshes"] = gl_meshes
    if gl_mats:
        doc["materials"] = gl_mats
    if gl_anims:
        doc["animations"] = gl_anims
    if skins:
        doc["skins"] = list(skins)

    js = json.dumps(doc, separators=(",", ":")).encode()
    js += b" " * ((4 - len(js) % 4) % 4)
    blob += b"\x00" * ((4 - len(blob) % 4) % 4)
    total = 12 + 8 + len(js) + 8 + len(blob)
    with open(path, "wb") as fh:
        fh.write(struct.pack("<III", 0x46546C67, 2, total))
        fh.write(struct.pack("<II", len(js), 0x4E4F534A))
        fh.write(js)
        fh.write(struct.pack("<II", len(blob), 0x004E4942))
        fh.write(blob)


def validate_glb(path: str) -> dict:
    """Cheap structural validation (magic, chunk sizes, accessor bounds)."""
    with open(path, "rb") as fh:
        data = fh.read()
    magic, ver, total = struct.unpack_from("<III", data, 0)
    assert magic == 0x46546C67, "bad glTF magic"
    assert ver == 2, "not glTF 2.0"
    assert total == len(data), f"declared size {total} != {len(data)}"
    off = 12
    doc = None
    bin_len = 0
    while off < len(data):
        clen, ctype = struct.unpack_from("<II", data, off)
        chunk = data[off + 8: off + 8 + clen]
        if ctype == 0x4E4F534A:
            doc = json.loads(chunk.decode("utf-8"))
        elif ctype == 0x004E4942:
            bin_len = clen
        off += 8 + clen
    assert doc is not None, "no JSON chunk"
    for v in doc.get("bufferViews", []):
        assert v["byteOffset"] + v["byteLength"] <= bin_len, "bufferView out of range"
    for a in doc.get("accessors", []):
        assert a["bufferView"] < len(doc["bufferViews"]), "accessor -> bad view"
    for n in doc.get("nodes", []):
        for c in n.get("children", []):
            assert 0 <= c < len(doc["nodes"]), "bad child index"
    for a in doc.get("animations", []):
        for s in a["samplers"]:
            assert s["input"] in range(len(doc["accessors"]))
            assert s["output"] in range(len(doc["accessors"]))
    return {"nodes": len(doc.get("nodes", [])), "meshes": len(doc.get("meshes", [])),
            "animations": [a["name"] for a in doc.get("animations", [])],
            "materials": len(doc.get("materials", [])),
            "bytes": len(data)}


def write_fbx_ascii_skeleton(nodes: Sequence[Node], bones: Dict[str, str],
                             anims: Sequence[Tuple[str, Dict[str, Dict[str, np.ndarray]]]],
                             fps: float, path: str,
                             up="Y") -> None:
    """ASCII FBX 7.4 with a joint hierarchy and TRS animation curves.

    ``bones`` maps node name -> parent name ("" for root).  ``anims`` is a list
    of (take_name, {bone: {"T": (T,3), "R": (T,4 xyzw), "S": (T,3)}}) with one
    key per frame, times implicit at ``fps``.  This is the interchange format
    Maya/MotionBuilder/Unity consume for skeletal takes.
    """
    names = [n.name for n in nodes]
    idx = {n: 1000 + i for i, n in enumerate(names)}
    conns: List[str] = []
    models: List[str] = []
    for n in nodes:
        p = bones.get(n.name, "")
        models.append(
            f'  Model: {idx[n.name]}, "Model::{n.name}", "LimbNode" {{\n'
            f'    Version: 232\n    Properties70:  {{\n'
            f'      P: "Lcl Translation", "Lcl Translation", "", "A",'
            f'{n.translation[0]:.6f},{n.translation[1]:.6f},{n.translation[2]:.6f}\n'
            f'    }}\n    Shading: Y\n    Culling: "CullingOff"\n  }}'
        )
        if p:
            conns.append(f'  C: "OO",{idx[n.name]},{idx[p]}')

    takes: List[str] = []
    anim_curves: List[str] = []
    for take_i, (take_name, curves) in enumerate(anims):
        # IDs must be unique across the whole file, so every take gets its own
        # block; without this the 2nd..nth takes overwrite the 1st on import.
        stack_id = 9000 + take_i * 2
        layer_id = stack_id + 1
        base = 20000 + take_i * 4000
        nframes = max((len(v.get("T", v.get("R", v.get("S", [])))) for v in curves.values()),
                      default=0)
        if not nframes:
            continue
        anim_curves.append(
            f'  AnimationStack: {stack_id}, "AnimStack::{take_name}", "" {{\n'
            f'    Properties70:  {{}}\n  }}\n'
            f'  AnimationLayer: {layer_id}, "AnimLayer::{take_name}", "" {{\n'
            f'  }}'
        )
        anim_curves.append(f'  C: "OO",{stack_id},0')
        anim_curves.append(f'  C: "OO",{layer_id},{stack_id}')
        for bi, (bname, ch) in enumerate(curves.items()):
            if bname not in idx:
                continue
            for kind, width, fbx_prop, axes in (
                    ("T", 3, "Lcl Translation", "XYZ"),
                    ("R", 3, "Lcl Rotation", "XYZ"),
                    ("S", 3, "Lcl Scaling", "XYZ")):
                vals = ch.get(kind)
                if vals is None:
                    continue
                vals = np.asarray(vals, float)
                if vals.ndim != 2 or vals.shape[0] == 0:
                    continue
                if kind == "S" and np.allclose(vals, 1.0):
                    continue          # unit scale adds nothing to the file
                bid = base + bi * 40 + {"T": 0, "R": 10, "S": 20}[kind]
                anim_curves.append(
                    f'  AnimationCurveNode: {bid}, "AnimCurveNode::{bname}_{kind}", "" {{\n'
                    f'    Properties70:  {{\n'
                    f'      P: "d|X", "Number", "", "A",0\n'
                    f'      P: "d|Y", "Number", "", "A",0\n'
                    f'      P: "d|Z", "Number", "", "A",0\n'
                    f'    }}\n  }}')
                anim_curves.append(f'  C: "OO",{bid},{idx[bname]}')
                anim_curves.append(f'  C: "OP",{bid},{layer_id}, "{fbx_prop}"')
                for k, axis_name in enumerate(axes, start=1):
                    cid = bid + k
                    col = vals[:, k - 1]
                    anim_curves.append(
                        f'  AnimationCurve: {cid}, "AnimCurve::{bname}_{kind}_{k}", "" {{\n'
                        f'    Default: {float(col[0]):.6f}\n    KeyVer: 4008\n    KeyTime: ' +
                        ",".join(str(int(round(i * 46186158000 / fps)))
                                 for i in range(vals.shape[0])) +
                        '\n    KeyValueFloat: ' +
                        ",".join(f"{float(v):.6f}" for v in col) +
                        '\n    KeyAttrFlags: 24840\n  }')
                    anim_curves.append(f'  C: "OP",{cid},{bid}, "d|{axis_name}"')

    head = (
        '; FBX 7.4.0 project file\n; mocap-katana skeleton take\n'
        'FBXHeaderExtension:  {\n  FBXHeaderVersion: 1003\n'
        '  Creator: "mocap-katana"\n  FBXVersion: 7400\n}\n'
        'GlobalSettings:  {\n  Version: 1000\n  Properties70:  {\n'
        f'    P: "UpAxis", "int", "Integer", "", {2 if up == "Y" else 1}\n'
        '    P: "UpAxisSign", "int", "Integer", "",1\n'
        '    P: "FrontAxis", "int", "Integer", "",2\n'
        '    P: "FrontAxisSign", "int", "Integer", "",-1\n'
        '    P: "CoordAxis", "int", "Integer", "",0\n'
        '    P: "CoordAxisSign", "int", "Integer", "",1\n'
        '    P: "UnitScaleFactor", "double", "Number", "",100\n'
        '  }\n}\n'
    )
    with open(path, "w") as fh:
        fh.write(head)
        fh.write("Objects:  {\n" + "\n".join(models + anim_curves) + "\n}\n")
        fh.write("Connections:  {\n" + "\n".join(conns) + "\n}\n")
