#!/usr/bin/env python3
"""Score the tracker against the synthetic clip's ground truth."""
import json, sys, os, argparse
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from mocap_katana.video import probe, iter_frames
from mocap_katana.pose import BodyTracker
from mocap_katana.sword import KatanaTracker

ap = argparse.ArgumentParser()
ap.add_argument("video")
ap.add_argument("--max-width", type=int, default=1280)
a = ap.parse_args()
gt = {g["frame"]: g for g in json.load(open(a.video + ".gt.json"))}
info = probe(a.video)
err_tip, err_hilt, ang_err, confs = [], [], [], []
perp_tip, along_tip, perp_hilt, along_hilt = [], [], [], []
tr = KatanaTracker()
with BodyTracker(model_complexity=1, detect_hands=False) as bt:
    for idx, frame in iter_frames(a.video, 0, None, info, max_width=a.max_width):
        fp = bt.process(frame, idx, idx / info.fps)
        sp = tr.track(frame, fp)
        g = gt[idx]
        if sp is None:
            err_tip.append(np.nan); err_hilt.append(np.nan); ang_err.append(np.nan); confs.append(0)
            continue
        kt, kh = np.array(g["kissaki"]), np.array(g["kashira"])
        scale = a.max_width / info.width
        kt, kh = kt * scale, kh * scale
        err_tip.append(np.linalg.norm(sp.kissaki - kt))
        err_hilt.append(np.linalg.norm(sp.kashira - kh))
        ax = (kt - kh) / (np.linalg.norm(kt - kh) + 1e-9)
        d_tip = sp.kissaki - kt
        perp_tip.append(abs(float(d_tip[0] * -ax[1] + d_tip[1] * ax[0])))
        along_tip.append(abs(float(d_tip @ ax)))
        d_h = sp.kashira - kh
        perp_hilt.append(abs(float(d_h[0] * -ax[1] + d_h[1] * ax[0])))
        along_hilt.append(abs(float(d_h @ ax)))
        ga = np.degrees(np.arctan2(-(kt - kh)[1], (kt - kh)[0]))
        da = abs((sp.angle_deg - ga + 180) % 360 - 180)
        ang_err.append(da if da < 90 else 180 - da)
        confs.append(sp.conf)
def s(x, name):
    x = np.array(x, float); ok = np.isfinite(x)
    print(f"{name}: mean {np.nanmean(x):7.2f}  median {np.nanmedian(x):7.2f}  "
          f"p95 {np.nanpercentile(x,95):7.2f}  max {np.nanmax(x):7.2f}")
print(f"frames: {len(err_tip)}   mean conf {np.mean(confs):.2f}")
s(err_tip, "tip error (px)")
s(err_hilt, "pommel error (px)")
s(ang_err, "blade angle error (deg)")
s(perp_tip, "  tip perpendicular px")
s(along_tip, "  tip along-axis px")
s(perp_hilt, "  pommel perpendicular px")
s(along_hilt, "  pommel along-axis px")

# --- decomposed error: along-axis vs perpendicular -------------------------
