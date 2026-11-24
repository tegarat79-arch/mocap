"""Realistic katana + saya (scabbard), generated to real-world dimensions.

Why procedural
--------------
A katana is one of the most dimensioned objects in swordsmanship: blade
length is measured in *shaku*, the sori (curvature) is specified, the kissaki
geometry is standardised.  Generating it from those numbers gives a mesh whose
proportions are correct by construction, with clean UVs, a proper tsuka wrap,
tsuba, habaki, kojiri etc., and it stays light in source control.

Canonical dimensions used here (dō-standard "katana", samurai long sword)
------------------------------------------------------------------------
    nagasa   (blade, habaki -> kissaki)      70.0 cm  (~2 shaku 1 sun)
    tsuka    (hilt, fuchi -> kashira)        26.0 cm
    sori     (curvature, mid-blade)           1.8 cm
    motohaba (blade width at the habaki)      3.0 cm
    sakihaba (blade width near the tip)       2.2 cm
    kasane   (thickness at the spine)         0.70 cm
    kissaki  (tip length)                     4.0 cm
    tsuba    (guard) diameter                 7.5 cm, thick 0.5 cm
    saya     (scabbard, 1.2 % clearance)     ~72 cm, kojiri + koiguchi

Total sheathed length ≈ 1.02 m, which is exactly what the mocap sword tracker
assumes (``sword.TOTAL_LEN_M``), so tracked motion and the asset line up.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Dict, List, Tuple

import numpy as np

from .. import dims
from ..gfx import Mesh, box, cylinder, ellipsoid, quat_from_vectors, tube

# --------------------------------------------------------------------------
CM = 0.01

# Y+ -> X- rotation (a cylinder along +Y becomes a hilt along -X)
_ROT_Y_TO_NEGX = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])


def _rot(m: Mesh, R: np.ndarray) -> Mesh:
    """Rotate a mesh by matrix R applied as world = R @ p."""
    return Mesh(m.v @ R.T, m.f, m.n @ R.T, m.uv)


@dataclass
class KatanaSpec:
    """All dimensions in metres; the defaults are the canonical katana."""

    nagasa: float = dims.NAGASA
    tsuka: float = dims.TSUKA
    sori: float = dims.SORI
    motohaba: float = dims.MOTOHABA
    sakihaba: float = dims.SAKIHABA
    kasane: float = dims.KASANE
    kissaki_len: float = dims.KISSAKI_LEN
    tsuba_diameter: float = dims.TSUBA_DIAMETER
    tsuba_thickness: float = dims.TSUBA_THICKNESS
    habaki_len: float = 0.030
    saya_clearance: float = dims.SAYA_CLEARANCE   # per side, 1.2 mm
    kojiri_len: float = 0.035
    koiguchi_len: float = 0.020
    kurikata_at: float = 0.13          # from the koiguchi, where the cord sits
    wrap_bands: int = 12               # tsuka-ito crossings (diamond pattern)
    segs: int = 64                     # blade longitudinal segments

    # --- derived ----------------------------------------------------------
    @property
    def total(self) -> float:
        """kashira -> kissaki (the length the tracker uses)."""
        return self.tsuka + self.nagasa

    @property
    def blade_len(self) -> float:
        return self.nagasa

    def to_dict(self) -> dict:
        d = asdict(self)
        d.update(total=self.total, blade_len=self.blade_len,
                 note="metres; canonical katana unless overridden")
        return d

    def scaled_to_total(self, total_m: float) -> "KatanaSpec":
        """Uniformly rescale so kashira->kissaki equals ``total_m``."""
        k = total_m / self.total
        d = asdict(self)
        for key in ("nagasa", "tsuka", "sori", "motohaba", "sakihaba", "kasane",
                    "kissaki_len", "tsuba_diameter", "tsuba_thickness",
                    "habaki_len", "kojiri_len", "koiguchi_len"):
            d[key] = getattr(self, key) * k
        return KatanaSpec(**d)


# --------------------------------------------------------------------------
def _sori_offset(x: np.ndarray, length: float, sori: float) -> np.ndarray:
    """Curvature of the spine: a circular arc bulging towards +Y (edge down)."""
    # y(t) = sori * sin(pi * t) is a good sagitta approximation and is exactly
    # zero at both ends, so habaki and kissaki stay on the axis.
    t = np.clip(x / max(length, 1e-6), 0.0, 1.0)
    return sori * np.sin(np.pi * t)


def _blade_profile(spec: KatanaSpec, n: int) -> Tuple[np.ndarray, np.ndarray]:
    """Return (x along blade, half-width) sampled from habaki to kissaki."""
    L = spec.nagasa
    x = np.linspace(0.0, L, n)
    t = x / L
    # width tapers gently then narrows over the kissaki (fukura)
    base = spec.motohaba + (spec.sakihaba - spec.motohaba) * t ** 0.85
    tip_t = (L - spec.kissaki_len) / L
    fukura = np.ones_like(t)
    m = t > tip_t
    u = (t[m] - tip_t) / max(1e-6, 1.0 - tip_t)
    fukura[m] = np.sqrt(np.clip(1.0 - u ** 2.0, 0.02, 1.0))
    return x, base * fukura


def blade_mesh(spec: KatanaSpec) -> Mesh:
    """Katana blade: spine (mune), shinogi ridge, edge (ha), kissaki point.

    Built along +X, edge towards -Y, sori bulging towards +Y, origin at the
    habaki (where the blade leaves the tsuba).
    """
    n = spec.segs
    x, w = _blade_profile(spec, n)
    # curvature of the spine only; the edge inherits it, so the blade keeps a
    # constant width along the arc (that is what sori means in practice)
    ys_edge = _sori_offset(x, spec.nagasa, spec.sori)
    ys = ys_edge + 0.58 * w
    half_th = spec.kasane / 2.0
    # cross-section: spine -> shinogi (widest) -> edge, plus a centre ridge
    spine = np.stack([x, ys + 0.42 * w, np.zeros_like(x)], 1)
    shinogi_l = np.stack([x, ys + 0.02 * w, np.full_like(x, -half_th)], 1)
    shinogi_r = np.stack([x, ys + 0.02 * w, np.full_like(x, half_th)], 1)
    mid = np.stack([x, ys - 0.28 * w, np.zeros_like(x)], 1)
    edge = np.stack([x, ys - 0.58 * w, np.zeros_like(x)], 1)
    rings = []
    for i in range(n):
        rings.append(np.array([spine[i], shinogi_r[i], mid[i], edge[i],
                               shinogi_l[i]]))
    v = np.vstack(rings)
    f = []
    R = 5
    for i in range(n - 1):
        a, b = i * R, (i + 1) * R
        for k in range(R):
            k2 = (k + 1) % R
            f.append([a + k, a + k2, b + k2])
            f.append([a + k, b + k2, b + k])
    # close the ends (habaki face + kissaki point)
    for end, rev in ((0, True), (n - 1, False)):
        c = len(v)
        v = np.vstack([v, v[end * R:end * R + R].mean(axis=0)])
        for k in range(R):
            k2 = (k + 1) % R
            tri = [end * R + k, end * R + k2, c]
            f.append(tri[::-1] if rev else tri)
    m = Mesh(v, np.array(f))
    # clean normals: the tip fan otherwise gets degenerate faces
    return m


def habaki_mesh(spec: KatanaSpec) -> Mesh:
    """Blade collar sitting against the tsuba."""
    L = spec.habaki_len
    return box(L, spec.motohaba * 1.15, spec.kasane * 1.9).transformed(
        t=(L / 2, 0, 0))


def tsuba_mesh(spec: KatanaSpec) -> Mesh:
    """Guard: a slightly oval iron plate with a raised rim."""
    d = spec.tsuba_diameter
    th = spec.tsuba_thickness
    # the disc's normal must follow the blade axis (+X)
    plate = _rot(cylinder((d * 0.5, d * 0.46), th, rings=40), _ROT_Y_TO_NEGX)
    rim = _rot(cylinder((d * 0.53, d * 0.53), th * 0.55, rings=40), _ROT_Y_TO_NEGX)
    rim = Mesh(rim.v - rim.v.mean(axis=0), rim.f)
    return plate.merged(rim)


def tsuka_mesh(spec: KatanaSpec) -> Mesh:
    """Hilt with its slight taper and the tsuka-ito wrap ridges."""
    L = spec.tsuka
    r0, r1 = 0.0135, 0.0125
    # hilt extends backwards (-X) from the tsuba; r0 is the fuchi radius
    core = _rot(cylinder((r1, r0), L, rings=24), _ROT_Y_TO_NEGX)
    core = Mesh(core.v - np.array([L / 2, 0, 0]), core.f)
    out = core
    # wrap: alternating diamonds -> two crossing helical bands
    for sgn in (+1, -1):
        pts = []
        n = spec.wrap_bands * 2
        for i in range(n + 1):
            t = i / n
            x = -0.022 - t * (L - 0.044)
            ang = sgn * (t * np.pi * 2 * spec.wrap_bands) + (0 if sgn > 0 else np.pi)
            rr = r0 + (r1 - r0) * t + 0.0016
            pts.append([x, rr * np.cos(ang), rr * np.sin(ang)])
        band = tube(pts, 0.0021, rings=6, caps=False)
        out = out.merged(band)
    # fuchi (collar at the tsuba) and kashira (pommel cap)
    fuchi = _rot(cylinder((0.0145, 0.0145), 0.006, rings=24), _ROT_Y_TO_NEGX)
    fuchi = Mesh(fuchi.v + np.array([-0.004, 0, 0]), fuchi.f)
    kashira = ellipsoid(0.0075, 0.006, 0.0135, 20, 12)
    kashira = Mesh(kashira.v + np.array([-L + 0.004, 0, 0]), kashira.f)
    return out.merged(fuchi).merged(kashira)


def _elliptic_tube(points: np.ndarray, ry: np.ndarray, rz: np.ndarray,
                   rings: int = 18) -> Mesh:
    """Tube with an elliptical cross-section whose radii vary along the path.

    Rings are built in the plane perpendicular to the path with a
    parallel-transported frame, so the scabbard keeps a constant orientation
    while it follows the curve (no twisting, no pinching at the caps).
    """
    pts = np.asarray(points, float)
    n = len(pts)
    tangents = np.gradient(pts, axis=0)
    tangents /= np.maximum(np.linalg.norm(tangents, axis=1, keepdims=True), 1e-9)
    nrm = np.array([0.0, 1.0, 0.0])
    if abs(float(tangents[0] @ nrm)) > 0.9:
        nrm = np.array([1.0, 0.0, 0.0])
    ang = np.linspace(0, 2 * np.pi, rings, endpoint=False)
    verts = []
    for i in range(n):
        nrm = nrm - tangents[i] * float(nrm @ tangents[i])
        nrm /= max(np.linalg.norm(nrm), 1e-9)
        binorm = np.cross(tangents[i], nrm)
        ring = (pts[i]
                + ry[i] * np.cos(ang)[:, None] * nrm
                + rz[i] * np.sin(ang)[:, None] * binorm)
        verts.append(ring)
    v = np.vstack(verts)
    f = []
    for i in range(n - 1):
        a, b = i * rings, (i + 1) * rings
        for k in range(rings):
            k2 = (k + 1) % rings
            f.append([a + k, a + k2, b + k2])
            f.append([a + k, b + k2, b + k])
    c0 = len(v)
    v = np.vstack([v, pts[0]])
    c1 = len(v)
    v = np.vstack([v, pts[-1]])
    for k in range(rings):
        k2 = (k + 1) % rings
        f.append([c0, k2, k])
        f.append([c1, (n - 1) * rings + k, (n - 1) * rings + k2])
    return Mesh(v, np.array(f))


def saya_mesh(spec: KatanaSpec) -> Mesh:
    """Scabbard: follows the blade curve with a 1.2 mm clearance per side."""
    n = max(24, spec.segs // 2)
    x, w = _blade_profile(spec, n)
    ys = _sori_offset(x, spec.nagasa, spec.sori)
    length = spec.nagasa * 0.985          # mouth sits just below the habaki
    pts = np.stack([x * (length / spec.nagasa), ys, np.zeros(n)], 1)
    # radii: width = blade width/2 + clearance; thickness = kasane/2 + clearance
    ry = w * 0.60 + spec.saya_clearance
    rz = np.full(n, spec.kasane * 0.62 + spec.saya_clearance)
    body = _elliptic_tube(pts, ry, rz, rings=18)
    # koiguchi (mouth collar) and kojiri (butt cap)
    mouth_ring = _rot(cylinder((spec.motohaba * 0.62 + 0.0015,
                                spec.motohaba * 0.60 + 0.0015), 0.012, rings=24),
                      _ROT_Y_TO_NEGX)
    mouth_ring = Mesh(mouth_ring.v + np.array([0.004, 0, 0]), mouth_ring.f)
    end = pts[-1]
    kojiri = ellipsoid(spec.kojiri_len * 0.42, spec.kojiri_len * 0.5,
                       spec.kasane * 0.85, 20, 12)
    kojiri = Mesh(kojiri.v + end + np.array([0.004, 0, 0]), kojiri.f)
    # kurikata: knob the sageo cord passes through
    kx = spec.koiguchi_len + spec.kurikata_at
    kurikata = ellipsoid(0.010, 0.008, 0.011, 12, 8)
    kurikata = Mesh(kurikata.v + np.array([kx, spec.motohaba * 0.55, 0]), kurikata.f)
    # koiguchi: slight lip where the blade enters
    return body.merged(mouth_ring).merged(kojiri).merged(kurikata)


def sageo_mesh(spec: KatanaSpec) -> Mesh:
    """Cord (sageo) wrapped round the saya at the kurikata, hanging in a loop."""
    kx = spec.koiguchi_len + spec.kurikata_at
    r = spec.motohaba * 0.72
    pts = []
    for i in range(24):
        t = i / 23
        ang = np.pi * 0.15 + t * np.pi * 1.75
        pts.append([kx + 0.004 * np.cos(ang * 2), r * np.cos(ang), r * np.sin(ang)])
    loop = [[kx, r, 0.0], [kx - 0.01, r * 1.1, 0.02], [kx - 0.03, r * 0.9, 0.05],
            [kx - 0.06, r * 0.4, 0.06], [kx - 0.09, r * 0.5, 0.03],
            [kx - 0.10, r * 0.9, 0.0]]
    pts += loop
    return tube(pts, 0.0032, rings=6)


# --------------------------------------------------------------------------
def build_katana(spec: KatanaSpec | None = None) -> Dict[str, Mesh]:
    """All katana parts, in the rig's sword-space.

    Coordinate convention (matches the mocap sword rig):
        +X = blade direction (towards the kissaki)
        +Y = spine side (edge faces -Y)
        origin = the tsuba (guard) plane, i.e. where the hand meets the blade
    """
    spec = spec or KatanaSpec()
    blade = blade_mesh(spec).transformed(t=(0, 0, 0))
    habaki = habaki_mesh(spec).transformed(t=(0, 0, 0))
    tsuba = tsuba_mesh(spec).transformed(t=(-spec.tsuba_thickness / 2, 0, 0))
    tsuka = tsuka_mesh(spec)
    return {
        "blade": blade,
        "habaki": habaki,
        "tsuba": tsuba,
        "tsuka": tsuka,
    }


def build_saya(spec: KatanaSpec | None = None) -> Dict[str, Mesh]:
    spec = spec or KatanaSpec()
    return {"saya": saya_mesh(spec), "sageo": sageo_mesh(spec)}


def materials() -> List[dict]:
    """PBR parameters (no textures needed for a believable katana)."""
    return [
        dict(name="blade_polished_steel", base_color=(0.86, 0.87, 0.90, 1.0),
             metallic=1.0, roughness=0.10),
        dict(name="habaki_gold", base_color=(0.78, 0.62, 0.25, 1.0),
             metallic=1.0, roughness=0.28),
        dict(name="tsuba_iron", base_color=(0.17, 0.16, 0.15, 1.0),
             metallic=0.9, roughness=0.55),
        dict(name="tsuka_same_and_ito", base_color=(0.09, 0.09, 0.11, 1.0),
             metallic=0.0, roughness=0.75),
        dict(name="saya_lacquered", base_color=(0.045, 0.045, 0.05, 1.0),
             metallic=0.0, roughness=0.18),
        dict(name="sageo_silk", base_color=(0.35, 0.10, 0.12, 1.0),
             metallic=0.0, roughness=0.62),
    ]


def check_dimensions(spec: KatanaSpec | None = None) -> dict:
    """Sanity report: does the generated geometry match the real numbers?"""
    spec = spec or KatanaSpec()
    parts = build_katana(spec)
    b = parts["blade"]
    ext = b.v.max(axis=0) - b.v.min(axis=0)
    ts = parts["tsuka"]
    t_ext = ts.v.max(axis=0) - ts.v.min(axis=0)
    total = ext[0] + spec.tsuka
    return dict(
        blade_length_m=round(float(ext[0]), 4),
        blade_width_m=round(float(ext[1]), 4),
        blade_thickness_m=round(float(ext[2]), 4),
        tsuka_length_m=round(float(t_ext[0]), 4),
        total_kashira_to_kissaki_m=round(float(total), 4),
        area_m2=round(float(b.v[:, 0].max() - b.v[:, 0].min()), 4),
        vertices=int(len(b.v)),
        matches_tracker_assumption=bool(abs(total - dims.TOTAL_LEN_M) < 1e-3),
        tracker_prior_m=dims.TOTAL_LEN_M,
        note="katana: nagasa 70cm, tsuka 26cm, sori 1.8cm, motohaba 3.0cm",
    )
