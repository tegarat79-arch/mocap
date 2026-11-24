"""Reference environment: a Sekiro-like temple courtyard stage.

Not a level - a *motion reference* stage with correct real-world scale so the
animations read the way they will in-engine:

    * 12 m x 12 m packed-earth courtyard with a subtly raked gravel ring,
    * a stone step / engawa porch along one side (2 steps, 0.18 m each),
    * a torii-like gate column pair for parallax,
    * a low stone lantern for scale reference,
    * a checkerboard-free neutral backdrop so motion capture overlays stay readable.

Everything is metric, Y-up, origin at the centre of the courtyard, +Z is the
"camera side" the character faces.
"""
from __future__ import annotations

from typing import Dict

import numpy as np

from ..gfx import Mesh, box, cylinder, ellipsoid


def ground(size: float = 12.0) -> Mesh:
    g = box(size, 0.12, size).transformed(t=(0, -0.06, 0))
    return g


def stone_steps(n: int = 2, rise: float = 0.18, run: float = 0.42,
                width: float = 9.0) -> Mesh:
    out = None
    for i in range(n):
        b = box(width, rise, run).transformed(
            t=(0, rise / 2 + i * rise, 2.6 - i * run))
        out = b if out is None else out.merged(b)
    return out


def engawa(length: float = 9.0, depth: float = 2.0, height: float = 0.36) -> Mesh:
    deck = box(length, 0.10, depth).transformed(t=(0, height, 2.55 + depth / 2))
    posts = None
    for x in np.linspace(-length / 2 + 0.3, length / 2 - 0.3, 5):
        p = cylinder(0.075, height, rings=12).transformed(
            t=(x, height / 2, 2.55 + depth - 0.15))
        posts = p if posts is None else posts.merged(p)
    return deck.merged(posts)


def torii_post(x: float, height: float = 4.2, radius: float = 0.22) -> Mesh:
    col = cylinder((radius * 1.15, radius), height, rings=16).transformed(
        t=(x, height / 2, 5.4))
    base = cylinder(radius * 1.6, 0.22, rings=16).transformed(t=(x, 0.11, 5.4))
    return col.merged(base)


def lintel(width: float = 5.6, height: float = 4.2) -> Mesh:
    beam = box(width, 0.24, 0.30).transformed(t=(0, height - 0.12, 5.4))
    upper = box(width * 0.9, 0.18, 0.24).transformed(t=(0, height + 0.06, 5.4))
    return beam.merged(upper)


def stone_lantern(scale: float = 1.0) -> Mesh:
    s = scale
    base = cylinder(0.24 * s, 0.18 * s, rings=8).transformed(t=(0, 0.09 * s, 0))
    shaft = cylinder((0.09 * s, 0.11 * s), 0.7 * s, rings=8).transformed(
        t=(0, 0.53 * s, 0))
    head = box(0.34 * s, 0.26 * s, 0.34 * s).transformed(t=(0, 1.01 * s, 0))
    roof = cylinder((0.30 * s, 0.06 * s), 0.16 * s, rings=4).transformed(
        t=(0, 1.22 * s, 0))
    return base.merged(shaft).merged(head).merged(roof)


def build_stage() -> Dict[str, Mesh]:
    stage = {
        "ground": ground(),
        "steps": stone_steps(),
        "engawa": engawa(),
        "torii_l": torii_post(-2.7),
        "torii_r": torii_post(+2.7),
        "lintel": lintel(),
        "lantern": stone_lantern().transformed(t=(-3.9, 0.0, 1.1)),
        "lantern2": stone_lantern(0.85).transformed(t=(3.9, 0.0, 1.1)),
    }
    return stage


def materials() -> list:
    return [
        dict(name="packed_earth", base_color=(0.30, 0.26, 0.21, 1.0),
             metallic=0.0, roughness=0.95),
        dict(name="stone_step", base_color=(0.42, 0.41, 0.38, 1.0),
             metallic=0.0, roughness=0.85),
        dict(name="wood_engawa", base_color=(0.26, 0.19, 0.13, 1.0),
             metallic=0.0, roughness=0.80),
        dict(name="lacquer_vermillion", base_color=(0.42, 0.07, 0.05, 1.0),
             metallic=0.0, roughness=0.35),
        dict(name="stone_lantern", base_color=(0.36, 0.35, 0.33, 1.0),
             metallic=0.0, roughness=0.90),
        dict(name="backdrop", base_color=(0.16, 0.17, 0.18, 1.0),
             metallic=0.0, roughness=1.0),
    ]


def check_scale() -> dict:
    st = build_stage()
    g = st["ground"]
    return dict(
        courtyard_m=[round(float(x), 2) for x in
                     (g.v.max(0) - g.v.min(0))[[0, 2]]],
        step_height_m=0.18, engawa_height_m=0.36,
        torii_height_m=round(float(st["torii_l"].v[:, 1].max()), 2),
        lantern_height_m=round(float(st["lantern"].v[:, 1].max()), 2),
        parts=len(st),
    )
