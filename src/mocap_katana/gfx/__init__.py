"""Small 3D toolkit: quaternions, primitives, skinning weights, mesh ops.

Used to build the character proxy, the katana, the saya and the environment
procedurally, so the whole asset pipeline is reproducible from source control
(the repo stays light; meshes are generated, not committed as binaries).
"""
from __future__ import annotations

from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

# ---------------------------------------------------------------------------
# rotation helpers (quaternions are xyzw everywhere in this project)
# ---------------------------------------------------------------------------
def quat_identity() -> np.ndarray:
    return np.array([0.0, 0.0, 0.0, 1.0])


def quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return np.array([
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
        aw * bw - ax * bx - ay * by - az * bz,
    ])


def quat_from_axis_angle(axis: Sequence[float], angle_rad: float) -> np.ndarray:
    a = np.asarray(axis, float)
    n = np.linalg.norm(a)
    if n < 1e-9:
        return quat_identity()
    a = a / n
    s = np.sin(angle_rad * 0.5)
    return np.array([a[0] * s, a[1] * s, a[2] * s, np.cos(angle_rad * 0.5)])


def quat_to_matrix(q: np.ndarray) -> np.ndarray:
    x, y, z, w = q / (np.linalg.norm(q) + 1e-12)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def quat_slerp(a: np.ndarray, b: np.ndarray, t: float) -> np.ndarray:
    a = a / (np.linalg.norm(a) + 1e-12)
    b = b / (np.linalg.norm(b) + 1e-12)
    d = float(a @ b)
    if d < 0:
        b, d = -b, -d
    if d > 0.9995:
        q = a + (b - a) * t
        return q / (np.linalg.norm(q) + 1e-12)
    th = np.arccos(np.clip(d, -1, 1))
    return (np.sin((1 - t) * th) * a + np.sin(t * th) * b) / np.sin(th)


def quat_from_vectors(src: Sequence[float], dst: Sequence[float]) -> np.ndarray:
    """Shortest rotation taking unit vector src onto dst."""
    a = np.asarray(src, float)
    b = np.asarray(dst, float)
    a = a / (np.linalg.norm(a) + 1e-12)
    b = b / (np.linalg.norm(b) + 1e-12)
    d = float(np.clip(a @ b, -1.0, 1.0))
    if d > 0.999999:
        return quat_identity()
    if d < -0.999999:
        axis = np.cross(a, [1.0, 0.0, 0.0])
        if np.linalg.norm(axis) < 1e-6:
            axis = np.cross(a, [0.0, 1.0, 0.0])
        return quat_from_axis_angle(axis, np.pi)
    axis = np.cross(a, b)
    return quat_from_axis_angle(axis, np.arccos(d))


def quat_look_up(forward: Sequence[float], up_hint: Sequence[float] = (0, 1, 0)
                 ) -> np.ndarray:
    """Rotation whose +Y is ``forward`` (bones are built along +Y)."""
    return quat_from_vectors((0.0, 1.0, 0.0), forward)


def _norm(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.maximum(n, 1e-9)


# ---------------------------------------------------------------------------
# primitives (all return positions/triangles/normals/uvs)
# ---------------------------------------------------------------------------
class Mesh:
    def __init__(self, v: np.ndarray, f: np.ndarray, n: Optional[np.ndarray] = None,
                 uv: Optional[np.ndarray] = None):
        self.v = np.asarray(v, float)
        self.f = np.asarray(f, np.int64).reshape(-1, 3)
        self.n = n if n is not None else _face_normals(self.v, self.f)
        self.uv = uv if uv is not None else _planar_uv(self.v)

    def transformed(self, q: np.ndarray = quat_identity(),
                    t: Sequence[float] = (0, 0, 0),
                    s: Sequence[float] | float = 1.0) -> "Mesh":
        S = np.eye(3) * (np.asarray(s, float) if np.isscalar(s) else np.asarray(s, float))
        R = quat_to_matrix(q)
        v = (self.v @ S.T) @ R.T + np.asarray(t, float)
        n = _norm(self.n @ R.T)
        return Mesh(v, self.f, n, self.uv)

    def merged(self, other: "Mesh") -> "Mesh":
        off = len(self.v)
        v = np.vstack([self.v, other.v])
        f = np.vstack([self.f, other.f + off])
        n = np.vstack([self.n, other.n])
        uv = np.vstack([self.uv, other.uv])
        return Mesh(v, f, n, uv)


def _face_normals(v: np.ndarray, f: np.ndarray) -> np.ndarray:
    fn = _norm(np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]))
    vn = np.zeros_like(v)
    for k in range(3):
        np.add.at(vn, f[:, k], fn)
    return _norm(vn)


def _planar_uv(v: np.ndarray) -> np.ndarray:
    if len(v) == 0:
        return np.zeros((0, 2))
    p = v[:, :2]
    mn, mx = p.min(axis=0), p.max(axis=0)
    rng = np.maximum(mx - mn, 1e-6)
    return (p - mn) / rng


def box(sx: float, sy: float, sz: float) -> Mesh:
    """Axis-aligned box centred on the origin."""
    x, y, z = sx / 2, sy / 2, sz / 2
    v = np.array([[-x, -y, -z], [x, -y, -z], [x, y, -z], [-x, y, -z],
                  [-x, -y, z], [x, -y, z], [x, y, z], [-x, y, z]], float)
    f = np.array([[0, 1, 2], [0, 2, 3], [4, 6, 5], [4, 7, 6],
                  [0, 4, 5], [0, 5, 1], [1, 5, 6], [1, 6, 2],
                  [2, 6, 7], [2, 7, 3], [3, 7, 4], [3, 4, 0]])
    return Mesh(v, f)


def cylinder(radius: float, length: float, rings: int = 12,
             keep_caps: bool = True) -> Mesh:
    """Cylinder along +Y centred on the origin (radius may be a (r0,r1) taper)."""
    r0, r1 = (radius, radius) if np.isscalar(radius) else radius
    ang = np.linspace(0, 2 * np.pi, rings, endpoint=False)
    c, s = np.cos(ang), np.sin(ang)
    top = r1 * np.stack([c, np.zeros_like(c), s], 1) + [0, length / 2, 0]
    bot = r0 * np.stack([c, np.zeros_like(c), s], 1) - [0, length / 2, 0]
    v = np.vstack([top, bot])
    f: List[List[int]] = []
    for i in range(rings):
        j = (i + 1) % rings
        f.append([i, j, rings + j])
        f.append([i, rings + j, rings + i])
    if keep_caps:
        ct = len(v)
        v = np.vstack([v, [0, length / 2, 0]])
        cb = len(v)
        v = np.vstack([v, [0, -length / 2, 0]])
        for i in range(rings):
            j = (i + 1) % rings
            f.append([ct, i, j] if r1 >= 0 else [ct, j, i])
            f.append([cb, rings + j, rings + i])
    return Mesh(v, np.array(f))


def tube(points: Sequence[Sequence[float]], radius: float, rings: int = 10,
         caps: bool = True) -> Mesh:
    """Round tube through a polyline (used for the saya and sword fittings)."""
    pts = np.asarray(points, float)
    n = len(pts)
    tangents = _norm(np.gradient(pts, axis=0))
    # parallel-transport a frame along the curve to avoid twisting
    up = np.array([0.0, 1.0, 0.0])
    if abs(float(tangents[0] @ up)) > 0.9:
        up = np.array([1.0, 0.0, 0.0])
    nrm = _norm(np.cross(tangents[0], up))
    frames = []
    for i in range(n):
        nrm = _norm(nrm - tangents[i] * float(nrm @ tangents[i]))
        binorm = np.cross(tangents[i], nrm)
        frames.append((nrm, binorm))
    ang = np.linspace(0, 2 * np.pi, rings, endpoint=False)
    verts = []
    for i in range(n):
        nrm, binorm = frames[i]
        ring = pts[i] + radius * (np.cos(ang)[:, None] * nrm
                                  + np.sin(ang)[:, None] * binorm)
        verts.append(ring)
    v = np.vstack(verts)
    f = []
    for i in range(n - 1):
        for k in range(rings):
            k2 = (k + 1) % rings
            a, b = i * rings, (i + 1) * rings
            f.append([a + k, a + k2, b + k2])
            f.append([a + k, b + k2, b + k])
    if caps:
        c0 = len(v)
        v = np.vstack([v, pts[0]])
        c1 = len(v)
        v = np.vstack([v, pts[-1]])
        for k in range(rings):
            k2 = (k + 1) % rings
            f.append([c0, k2, k])
            f.append([c1, (n - 1) * rings + k, (n - 1) * rings + k2])
    return Mesh(v, np.array(f))


def sphere(radius: float, seg: int = 16, rings: int = 10) -> Mesh:
    v = [[0, radius, 0]]
    for i in range(1, rings):
        phi = np.pi * i / rings
        for j in range(seg):
            th = 2 * np.pi * j / seg
            v.append([radius * np.sin(phi) * np.cos(th), radius * np.cos(phi),
                      radius * np.sin(phi) * np.sin(th)])
    v.append([0, -radius, 0])
    v = np.array(v, float)
    f = []
    for j in range(seg):
        f.append([0, 1 + j, 1 + (j + 1) % seg])
    for i in range(rings - 2):
        base = 1 + i * seg
        for j in range(seg):
            j2 = (j + 1) % seg
            f.append([base + j, base + seg + j, base + seg + j2])
            f.append([base + j, base + seg + j2, base + j2])
    last = len(v) - 1
    base = 1 + (rings - 2) * seg
    for j in range(seg):
        f.append([last, base + (j + 1) % seg, base + j])
    return Mesh(v, np.array(f))


def ellipsoid(rx: float, ry: float, rz: float, seg: int = 16, rings: int = 10) -> Mesh:
    m = sphere(1.0, seg, rings)
    return Mesh(m.v * np.array([rx, ry, rz]), m.f)


# ---------------------------------------------------------------------------
# skinning
# ---------------------------------------------------------------------------
def bone_segment_distance(p: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    ab = b - a
    t = np.clip(((p - a) @ ab) / max(float(ab @ ab), 1e-9), 0.0, 1.0)
    closest = a + t[:, None] * ab
    return np.linalg.norm(p - closest, axis=1)


def skin_weights(verts: np.ndarray, bones: Dict[str, Tuple[np.ndarray, np.ndarray]],
                 falloff: float = 0.06, max_infl: int = 4,
                 restrict: Optional[Dict[str, Iterable[str]]] = None
                 ) -> Tuple[np.ndarray, np.ndarray]:
    """Distance-based smooth skinning.

    ``bones`` maps name -> (head, tail) in the same space as ``verts``.
    ``restrict`` optionally limits, per bone *or* per region, which bones a
    vertex may bind to (used to stop the left arm voting on the right leg).
    Weights are inverse-distance with a soft falloff, normalised, top-4 kept.
    """
    names = list(bones)
    if not names:
        return np.zeros((len(verts), 4), np.int32), np.zeros((len(verts), 4))
    d = np.zeros((len(verts), len(names)))
    for k, name in enumerate(names):
        a, b = bones[name]
        d[:, k] = bone_segment_distance(verts, np.asarray(a, float), np.asarray(b, float))
    w = 1.0 / np.power(np.maximum(d, 1e-4) + falloff, 3.0)
    if restrict:
        for key, allowed in restrict.items():
            if key not in bones:
                continue
            ki = names.index(key)
            allow_idx = [names.index(a) for a in allowed if a in names]
            mask = np.ones(len(names), bool)
            mask[:] = False
            mask[allow_idx] = True
            # only apply far from the restricted bone
            far = d[:, ki] > 0.35
            w[np.ix_(np.nonzero(far)[0], np.nonzero(~mask)[0])] = 0.0
    order = np.argsort(-w, axis=1)[:, :max_infl]
    ww = np.take_along_axis(w, order, axis=1)
    ww /= np.maximum(ww.sum(axis=1, keepdims=True), 1e-12)
    joints = np.zeros((len(verts), 4), np.int32)
    weights = np.zeros((len(verts), 4), float)
    joints[:, :order.shape[1]] = order
    weights[:, :order.shape[1]] = ww
    return joints, weights
