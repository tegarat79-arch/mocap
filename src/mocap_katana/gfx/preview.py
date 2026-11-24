"""Contact-sheet previews of every animation clip, rendered on the CPU.

    python -m mocap_katana.gfx.preview --out assets/previews

Why this exists: the clips are authored procedurally, so they must be *looked
at*.  There is no GPU and no Blender in this sandbox, so ``raster.py`` draws the
exact same skeleton/katana/saya data that goes into the GLB.  Each clip becomes
one strip of evenly spaced frames, and all strips are stacked into a single
montage for a one-glance audit.
"""
from __future__ import annotations

import argparse
import os
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from .. import dims
from . import raster as RS


# ---------------------------------------------------------------------------
# camera rigs: a frontal 3/4 view for combat, a profile view for locomotion
def view_front(eye=(2.35, 1.32, 2.60), target=(0.0, 0.98, 0.16)):
    return RS.look_at(list(eye), list(target))


def view_side(eye=(3.35, 1.25, 0.35), target=(0.0, 0.98, 0.0)):
    return RS.look_at(list(eye), list(target))


VIEWS = dict(front=view_front, side=view_side)


# ---------------------------------------------------------------------------
def render_frame(clip, i: int, view: np.ndarray, w: int = 240, h: int = 300,
                 fov: float = 36.0) -> np.ndarray:
    R = RS.Raster(w, h)
    R.set_view(view, fov)
    P = RS.persp(fov, w, h) @ view
    R.ground(P)
    RS.draw_character(R, P, clip.poses[i].joints)
    if clip.saya is not None and i < len(clip.saya):
        RS.draw_saya(R, P, clip.saya[i], dims)
    if clip.sword is not None and i < len(clip.sword):
        sw = clip.sword[i]
        if float(getattr(sw, "sheathed", 0.0)) < 0.985:
            RS.draw_sword(R, P, sw, dims)
    img = R.finish()
    # frame number, bottom-left
    cv2.putText(img, str(i), (6, h - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.42,
                (210, 210, 210), 1, cv2.LINE_AA)
    return img


def clip_strip(clip, view: np.ndarray, count: int = 8, w: int = 240,
               h: int = 300) -> np.ndarray:
    n = clip.frames
    idx = np.unique(np.linspace(0, n - 1, min(count, n)).round().astype(int))
    tiles = [render_frame(clip, int(i), view, w, h) for i in idx]
    strip = np.hstack(tiles)
    bar = np.zeros((26, strip.shape[1], 3), np.uint8)
    bar[:] = (26, 26, 30)
    strip = np.vstack([bar, strip])
    cv2.putText(strip, f"{clip.name}   {n}f  {n / clip.fps:.2f}s"
                + ("  (loop)" if clip.loop else ""),
                (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (235, 235, 235), 1,
                cv2.LINE_AA)
    return strip


# ---------------------------------------------------------------------------
def _sheet_name(clip) -> str:
    return clip.name


def build(out_dir: str, only: Optional[Sequence[str]] = None,
          montage: bool = True, count: int = 8) -> Dict[str, str]:
    from ..anim import clips as C

    os.makedirs(out_dir, exist_ok=True)
    lib = C.library()
    if only:
        want = set(only)
        lib = [c for c in lib if c.name in want]
    paths: Dict[str, str] = {}
    strips: List[np.ndarray] = []
    vf, vs = VIEWS["front"](), VIEWS["side"]()
    for clip in lib:
        view = vs if clip.name in ("walk_guarded", "run_leap", "dodge_backstep") else vf
        strip = clip_strip(clip, view, count=count)
        p = os.path.join(out_dir, f"{_sheet_name(clip)}.jpg")
        cv2.imwrite(p, strip)
        paths[clip.name] = p
        strips.append(strip)
    if montage and strips:
        width = max(s.shape[1] for s in strips)
        cols = 2 if len(strips) > 4 else 1
        padded = []
        for s in strips:
            if s.shape[1] < width:
                pad = np.zeros((s.shape[0], width - s.shape[1], 3), np.uint8)
                pad[:] = (26, 26, 30)
                s = np.hstack([s, pad])
            padded.append(s)
        rows = []
        for r in range(0, len(padded), cols):
            chunk = padded[r:r + cols]
            while len(chunk) < cols:
                chunk.append(np.zeros_like(padded[0]))
            row = np.hstack([np.hstack([c, np.zeros((c.shape[0], 6, 3), np.uint8)])
                             for c in chunk])
            rows.append(row)
            rows.append(np.zeros((10, row.shape[1], 3), np.uint8))
        sheet = np.vstack(rows)
        # keep montages a sane size: scale down if tall
        max_h = 3600
        if sheet.shape[0] > max_h:
            k = max_h / sheet.shape[0]
            sheet = cv2.resize(sheet, (int(sheet.shape[1] * k), max_h),
                               interpolation=cv2.INTER_AREA)
        p = os.path.join(out_dir, "_montage.jpg")
        cv2.imwrite(p, sheet)
        paths["_montage"] = p
    return paths


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="render clip contact sheets")
    ap.add_argument("--out", default="assets/previews")
    ap.add_argument("--clips", nargs="*", default=None,
                    help="only these clip names")
    ap.add_argument("--count", type=int, default=8, help="frames per strip")
    ap.add_argument("--no-montage", action="store_true")
    a = ap.parse_args(argv)
    paths = build(a.out, a.clips, montage=not a.no_montage, count=a.count)
    for k, v in paths.items():
        print(f"{k:20s} {v}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
