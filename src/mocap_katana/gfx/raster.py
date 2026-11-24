"""Tiny software renderer: capsules + quads, z-buffer, lambert + rim light.

Not a replacement for a real renderer - it exists so every animation can be
*looked at* inside CI/sandbox with no GPU, no Blender, no display.  It reads
the same skeleton/sword data that goes into the GLB, so what you see is what
the engine gets.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import math

import cv2
import numpy as np

Vec3 = np.ndarray


def look_at(eye: Vec3, target: Vec3, up=(0, 1, 0)) -> np.ndarray:
    f = np.asarray(target, float) - np.asarray(eye, float)
    f /= np.linalg.norm(f) + 1e-12
    u = np.asarray(up, float)
    s = np.cross(f, u)
    if np.linalg.norm(s) < 1e-6:
        s = np.cross(f, [0.0, 0.0, 1.0])
    s /= np.linalg.norm(s) + 1e-12
    u2 = np.cross(s, f)
    # rows are the camera axes -> this is the world->camera rotation
    R = np.stack([s, u2, -f], 0)
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = -R @ np.asarray(eye, float)
    return T


def persp(fov_deg: float, w: int, h: int, near: float = 0.05,
          far: float = 100.0) -> np.ndarray:
    f = 1.0 / np.tan(np.radians(fov_deg) / 2)
    aspect = w / h
    P = np.zeros((4, 4))
    P[0, 0] = f / aspect
    P[1, 1] = f
    P[2, 2] = (far + near) / (near - far)
    P[2, 3] = (2 * far * near) / (near - far)
    P[3, 2] = -1.0
    return P


class Raster:
    def set_view(self, view: np.ndarray, fov_deg: float = 38.0) -> None:
        self._view = view
        self._focal = 1.0 / np.tan(np.radians(fov_deg) / 2)

    def __init__(self, w: int, h: int, bg: Tuple[float, float, float] = (0.10, 0.11, 0.13)):
        self.w, self.h = w, h
        self._focal = 1.0
        self.img = np.zeros((h, w, 3), np.float32)
        self.img[:] = bg
        self.depth = np.full((h, w), np.inf, np.float32)

    # -- primitives --------------------------------------------------------
    def _proj(self, P: np.ndarray, pts: np.ndarray):
        """``P`` is PROJ @ VIEW: the camera-space w (= -z) drives perspective."""
        p = np.concatenate([pts, np.ones((len(pts), 1))], 1)
        clip = p @ np.asarray(P).T
        # PROJ*VIEW leaves w = 1, so divide by the camera-space -z instead
        view = p @ np.asarray(self._view).T if getattr(self, "_view", None) is not None else None
        if view is not None:
            clip[:, 3] = np.maximum(-view[:, 2], 1e-4)
        w = clip[:, 3]
        ok = w > 1e-5
        ndc = np.zeros((len(pts), 3))
        ndc[ok] = clip[ok, :3] / w[ok, None]
        x = (ndc[:, 0] * 0.5 + 0.5) * self.w
        y = (1 - (ndc[:, 1] * 0.5 + 0.5)) * self.h
        # third component = camera-space depth in metres (drives px/metre)
        depth = np.abs(clip[:, 3]) if view is None else np.maximum(-view[:, 2], 1e-4)
        return np.stack([x, y, depth], 1), ok

    def capsule(self, P: np.ndarray, a: Vec3, b: Vec3, r: float,
                color: Tuple[float, float, float], light: Vec3,
                rim: bool = True, segments: int = 10) -> None:
        # NOTE: colours are sRGB-ish 0..1; the canvas is stored BGR uint8
        """Draw a capsule as a screen-space thick line with a fake tube shading."""
        scr, ok = self._proj(P, np.stack([a, b]))
        if not ok.all():
            return
        x0, y0, z0 = scr[0]
        x1, y1, z1 = scr[1]
        # screen radius from the perspective scale at the midpoint
        zc = (z0 + z1) / 2
        # focal length in pixels / depth == pixels per metre at that distance
        scale = (self.h * 0.5 * self._focal) / max(abs(zc), 1e-3)
        pr = max(1.0, r * scale)
        n = max(segments, 14)
        # orthonormal half-width / length unit vectors (draw in "line space")
        span = max(pr * 1.0, 1.5)
        axis = np.array([x1 - x0, y1 - y0])
        L = max(float(np.linalg.norm(axis)), 1e-3)
        axis /= L
        perp = np.array([-axis[1], axis[0]]) * span
        # Draw OVERLAPPING stripes: the offset step between stripes is 2*span/(n-1),
        # so the stroke must be at least that wide or the tube shows gaps (the
        # classic "striped limb" artefact at small render sizes).
        step = 2.0 * span / max(n - 1, 1)
        thick = max(2, int(round(step * 1.9)))
        for k in range(n):
            th = (k / max(n - 1, 1)) * 2.0 - 1.0          # -1 .. 1 across the tube
            # lambert-ish wrap: bright crest slightly off-centre, dark rim
            shade = 0.30 + 0.70 * max(0.0, math.cos(th * 1.25 - 0.45)) ** 0.85
            b, g, r = [int(np.clip(c * shade * 255, 0, 255)) for c in color[::-1]]
            off = perp * th
            cv2.line(self._canvas(),
                     (int(round(x0 + off[0])), int(round(y0 + off[1]))),
                     (int(round(x1 + off[0])), int(round(y1 + off[1]))),
                     (b, g, r), thick, cv2.LINE_AA)
        # end caps (slightly darker than the crest so the joint reads as a ball)
        for (cx, cy) in ((x0, y0), (x1, y1)):
            b, g, r = [int(np.clip(c * 190, 0, 255)) for c in color[::-1]]
            cv2.circle(self._canvas(), (int(round(cx)), int(round(cy))),
                       max(1, int(span * 0.94)), (b, g, r), -1, cv2.LINE_AA)

    def blade(self, P: np.ndarray, pts: Sequence[Vec3], width: float,
              color=(0.86, 0.88, 0.92), edge=(0.55, 0.62, 0.70)) -> None:
        """Blade as a filled quad with a bright edge highlight."""
        scr, ok = self._proj(P, np.asarray(pts, float))
        if not ok.all():
            return
        for i in range(len(scr) - 1):
            a, b = scr[i], scr[i + 1]
            zc = (a[2] + b[2]) / 2
            scale = (self.h * 0.5 * self._focal) / max(abs(zc), 1e-3)
            wpx = max(1.5, width * scale)
            bgr = [int(np.clip(c * 255, 0, 255)) for c in color[::-1]]
            egr = [int(np.clip(c * 255, 0, 255)) for c in edge[::-1]]
            cv2.line(self._canvas(), (int(a[0]), int(a[1])), (int(b[0]), int(b[1])),
                     bgr, int(wpx), cv2.LINE_AA)
            cv2.line(self._canvas(), (int(a[0]), int(a[1])), (int(b[0]), int(b[1])),
                     egr, max(1, int(wpx * 0.35)), cv2.LINE_AA)

    def ground(self, P: np.ndarray, y: float = 0.0, size: float = 12.0,
               color=(0.22, 0.21, 0.19)) -> None:
        g = np.array([[-size, y, -size], [size, y, -size],
                      [size, y, size], [-size, y, size]], float)
        scr, ok = self._proj(P, g)
        if not ok.all():
            return
        cv2.fillPoly(self._canvas(), [scr[:, :2].astype(np.int32)],
                     [int(np.clip(c * 255, 0, 255)) for c in color[::-1]])

    def _canvas(self):
        return self._img8 if hasattr(self, "_img8") else self._init_canvas()

    def _init_canvas(self):
        self._img8 = np.ascontiguousarray(self.img[:, :, ::-1] * 255).astype(np.uint8)
        return self._img8

    def finish(self) -> np.ndarray:
        img = self._canvas()
        # soft vignette + slight grade so shapes are readable
        yy, xx = np.mgrid[0:self.h, 0:self.w]
        r = np.sqrt(((xx - self.w / 2) / (self.w / 2)) ** 2 +
                    ((yy - self.h / 2) / (self.h / 2)) ** 2)
        # smooth falloff; a hard clip here shows up as concentric bands once the
        # GIF is quantised to a palette
        vig = (1.02 - 0.20 * np.clip(r, 0, 1.6) ** 2)[:, :, None]
        out = np.clip(img.astype(np.float32) * vig, 0, 255).astype(np.uint8)
        return out


# ---------------------------------------------------------------------------
# skeleton drawing from the same solve the GLB uses
BONE_COLOR = (0.78, 0.70, 0.62)
LIMB_R = dict(Arm=0.052, ForeArm=0.042, Hand=0.034, UpLeg=0.078, Leg=0.055,
              Foot=0.040, ToeBase=0.034)


def draw_character(R: Raster, P: np.ndarray, joints: Dict[str, np.ndarray],
                   dark: float = 1.0) -> None:
    from ..anim import poselib as PL

    light = np.array([0.3, 0.8, 0.5])
    CLOTH = (0.26, 0.26, 0.29)
    CLOTH_D = (0.19, 0.19, 0.22)
    SKIN = (0.62, 0.48, 0.38)
    # torso: pelvis -> ribs -> chest -> neck, tapered so the silhouette reads
    chain = [("Hips", "Spine", 0.110), ("Spine", "Spine1", 0.118),
             ("Spine1", "Spine2", 0.126), ("Spine2", "Neck", 0.086),
             ("Neck", "Head", 0.044)]
    for a, b, r in chain:
        if a in joints and b in joints:
            R.capsule(P, joints[a], joints[b], r * dark,
                      CLOTH if a != "Neck" else CLOTH_D, light)
    # head: joint -> HeadTop_End keeps the skull the rig's own length
    if "Head" in joints:
        h = joints["Head"]
        top = joints.get("HeadTop_End", h + np.array([0.0, 0.235, -0.01]))
        R.capsule(P, h + (top - h) * 0.12, top, 0.086 * dark, SKIN, light)
    # collarbones / shoulder caps, so arms join the torso instead of floating
    for side in ("Left", "Right"):
        sh = joints.get(f"{side}Arm")
        sh2 = joints.get(f"{side}Shoulder")
        if sh is not None and "Spine2" in joints:
            base = joints["Spine2"] + np.array([0.03 if side == "Left" else -0.03,
                                                0.012, 0.0])
            R.capsule(P, base, sh, 0.062 * dark, CLOTH_D, light)
    for side in ("Left", "Right"):
        for bone, r in LIMB_R.items():
            nm = f"{side}{bone}"
            if nm not in joints:
                continue
            nxt = _next_joint(nm, joints)
            if nxt is None:
                continue
            col = (SKIN if bone == "Hand"
                   else (0.31, 0.29, 0.27) if bone in ("ToeBase", "Foot")
                   else CLOTH)
            R.capsule(P, joints[nm], nxt, r * dark, col, light)
    # pelvis mass + obi band, both drawn ACROSS the body so the round end caps
    # stay at the sides and never read as a disc
    if "Hips" in joints:
        h = joints["Hips"]
        R.capsule(P, h + np.array([0.105, 0.012, 0.0]),
                  h + np.array([-0.105, 0.012, 0.0]), 0.086 * dark,
                  CLOTH_D, light)
        R.capsule(P, h + np.array([0.112, 0.055, 0.0]),
                  h + np.array([-0.112, 0.055, 0.0]), 0.052 * dark,
                  (0.36, 0.11, 0.11), light)


def _next_joint(nm: str, joints) -> Optional[np.ndarray]:
    from ..anim import poselib as PL
    from ..assets.character import build_skeleton
    B = build_skeleton()
    kids = [c for c in B if B[c]["parent"] == nm.replace("mixamorig:", "")]
    if not kids:
        return None
    return joints.get(kids[0])


def draw_sword(R: Raster, P: np.ndarray, state, dims_mod) -> None:
    from .. import dims as D
    tsuba = np.asarray(state.tsuba, float)
    axis = np.asarray(state.axis, float)
    kashira = tsuba - axis * D.TSUKA
    tip = tsuba + axis * D.NAGASA
    # hilt
    R.capsule(P, kashira, tsuba, 0.016, (0.10, 0.09, 0.09), np.array([0.3, 0.8, 0.5]))
    # blade with a slight sori bow
    pts = []
    for k in range(6):
        f = k / 5
        bow = np.cross(axis, state.edge_up) * 0.012 * np.sin(np.pi * f)
        pts.append(tsuba + axis * (D.NAGASA * f) + bow)
    R.blade(P, pts, 0.012)


def draw_saya(R: Raster, P: np.ndarray, state, dims_mod) -> None:
    from .. import dims as D
    mouth = np.asarray(state.koiguchi, float)
    end = mouth + np.asarray(state.axis, float) * (D.NAGASA * 0.99)
    R.capsule(P, mouth, end, 0.019, (0.06, 0.06, 0.07), np.array([0.3, 0.8, 0.5]))
