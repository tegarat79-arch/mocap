"""Self-checks that do not need the user's footage.

    python -m mocap_katana.selftest

Verifies the guard rules, the exported file formats and the tracker on a
synthetic clip with known ground truth (if one is present in ``testdata/``).
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile

import numpy as np

from . import guards as G
from .rig import _euler_zyx, _bone_rotation
from .sword import SwordPose, render_sword_mask

CASES = [
    ("chudan",      0.75,  0.70,  0.85,  0.05,   -5, "chudan"),
    ("jodan",       2.10,  1.55,  0.30, -0.10,   80, "jodan"),
    ("gedan",      -1.20, -0.60,  0.60,  0.05, -120, "gedan"),
    ("hasso",       1.60,  1.05,  0.10,  0.45,   85, "hasso"),
    ("waki",       -0.30,  0.02, -0.90,  0.30,  170, "waki"),
    ("side_high",   1.60,  0.55,  0.10,  0.00,   55, "side_high"),
    ("side_right",  1.45,  0.50,  1.20,  0.10,   40, "side_right"),
    ("side_left",   1.45,  0.50, -1.20, -0.10,  140, "side_left"),
    ("kasumi",      1.10,  0.60,  1.40, -0.10,   60, "kasumi"),
]


def check_guards() -> int:
    bad = 0
    for name, th, hh, tdx, hdx, ang, exp in CASES:
        got, _ = G.classify_guard(th, hh, tdx, hdx, ang)
        ok = got == exp
        bad += not ok
        print(f"  {'ok  ' if ok else 'FAIL'} {name:11s} -> {got:10s} (want {exp})")
    return bad


def check_math() -> int:
    bad = 0
    # rotation round-trip
    for ax in np.eye(3):
        R = _bone_rotation({"a": np.zeros(3), "b": ax}, "a")
        if not np.allclose(R @ R.T, np.eye(3), atol=1e-6):
            bad += 1
            print("  FAIL rotation not orthonormal")
    eul = _euler_zyx(np.eye(3))
    if np.abs(eul).max() > 1e-6:
        bad += 1
        print("  FAIL euler identity", eul)
    print(f"  {'ok' if not bad else 'FAIL'} rotation maths")
    return bad


def check_mask() -> int:
    sp = SwordPose(index=0, t=0.0, kashira=np.array([10.0, 10.0]),
                   kissaki=np.array([110.0, 10.0]), tsuba=np.array([38.0, 10.0]),
                   grip=np.array([40.0, 10.0]), angle_deg=0.0, conf=1.0,
                   kashira3d=np.zeros(3), kissaki3d=np.ones(3), length_px=100.0)
    m = render_sword_mask(sp, (64, 128))
    ok = m.shape == (64, 128) and m.max() == 255 and m[10, 60] > 200
    print(f"  {'ok' if ok else 'FAIL'} sword mask")
    return 0 if ok else 1


def check_synthetic(video: str = "testdata/synth_swing.mp4") -> int:
    if not os.path.exists(video) or not os.path.exists(video + ".gt.json"):
        print("  skip (no synthetic clip with ground truth)")
        return 0
    from .pose import BodyTracker
    from .sword import KatanaTracker
    from .video import iter_frames, probe

    gt = {g["frame"]: g for g in json.load(open(video + ".gt.json"))}
    info = probe(video)
    tr = KatanaTracker()
    err_t, err_a = [], []
    with BodyTracker(model_complexity=1, detect_hands=False) as bt:
        for idx, frame in iter_frames(video, 0, None, info, max_width=960):
            fp = bt.process(frame, idx, idx / info.fps)
            sp = tr.track(frame, fp)
            if sp is None or idx not in gt:
                continue
            s = 960.0 / info.width
            kt = np.array(gt[idx]["kissaki"]) * s
            kh = np.array(gt[idx]["kashira"]) * s
            err_t.append(np.linalg.norm(sp.kissaki - kt))
            ga = np.degrees(np.arctan2(-(kt - kh)[1], (kt - kh)[0]))
            da = abs((sp.angle_deg - ga + 180) % 360 - 180)
            err_a.append(min(da, 180 - da))
    mt, ma = float(np.median(err_t)), float(np.median(err_a))
    ok = mt < 90 and ma < 25
    print(f"  {'ok' if ok else 'FAIL'} synthetic clip: median tip error "
          f"{mt:.1f} px, angle error {ma:.1f} deg ({len(err_t)} frames)")
    return 0 if ok else 1


def check_exports() -> int:
    """Run the pipeline on the synthetic clip and validate every output."""
    if not os.path.exists("testdata/synth_swing.mp4"):
        print("  skip (no synthetic clip)")
        return 0
    from .pipeline import RunConfig, run_video

    out = tempfile.mkdtemp(prefix="mocap_selftest_")
    run_video("testdata/synth_swing.mp4", out,
              RunConfig(mode="full", max_width=640, model_complexity=1,
                        detect_hands=False, render_preview=False,
                        save_masks=False), log=lambda *a: None)
    need = ["motion.json", "motion.npz", "motion.bvh", "quality.json",
            "guards.csv", "rig_hierarchy.fbx", "import_in_blender.py"]
    bad = 0
    for f in need:
        p = os.path.join(out, f)
        if not os.path.exists(p) or os.path.getsize(p) < 50:
            print(f"  FAIL missing/empty {f}")
            bad += 1
    bvh = open(os.path.join(out, "motion.bvh")).read()
    if "MOTION" not in bvh or "Frames: 45" not in bvh:
        print("  FAIL bvh content")
        bad += 1
    d = json.load(open(os.path.join(out, "motion.json")))
    if len(d["frames"]) != 45 or "sword3d" not in d["frames"][0]:
        print("  FAIL motion.json content")
        bad += 1
    if not bad:
        print("  ok exports")
    return bad


def main() -> int:
    print("guard classifier")
    bad = check_guards()
    print("math")
    bad += check_math()
    print("masks")
    bad += check_mask()
    print("tracker (synthetic ground truth)")
    bad += check_synthetic()
    print("exports")
    bad += check_exports()
    print(f"\n{'ALL CHECKS PASSED' if not bad else f'{bad} CHECK(S) FAILED'}")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
