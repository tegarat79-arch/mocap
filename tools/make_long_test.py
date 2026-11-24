#!/usr/bin/env python3
"""Compose a *long* synthetic defence clip from several still poses.

The result mimics the real long video: the performer mostly talks (no sword
motion), then raises into a guard, holds it, and blocks to the side, etc.
Cross-fades between stills give the tracker real sword motion between the
poses while the body stays plausible.

    python tools/make_long_test.py --out testdata/synth_long.mp4
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from mocap_katana.video import write_video  # noqa: E402

# (image, label, hold seconds)
DEFAULT_SEQUENCE = [
    ("testdata/src_pose_chudan.png", "chudan", 2.0),
    ("testdata/src_pose_side_block.png", "side", 1.6),
    ("testdata/src_pose_chudan.png", "chudan", 1.5),
]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="testdata/synth_long.mp4")
    ap.add_argument("--fps", type=float, default=30.0)
    ap.add_argument("--fade", type=float, default=0.35, help="cross-fade seconds")
    a = ap.parse_args()

    imgs = []
    for path, label, secs in DEFAULT_SEQUENCE:
        im = cv2.imread(path)
        if im is None:
            raise SystemExit(f"missing {path}")
        imgs.append((im, label, secs))
    # unify size
    h = max(im.shape[0] for im, _, _ in imgs)
    w = max(im.shape[1] for im, _, _ in imgs)
    imgs = [(cv2.resize(im, (w, h)), lb, s) for im, lb, s in imgs]

    nfade = max(1, int(a.fps * a.fade))
    frames, labels = [], []
    for k, (im, label, secs) in enumerate(imgs):
        n = int(a.fps * secs)
        for i in range(n):
            if k > 0 and i < nfade:
                alpha = i / nfade
                prev = imgs[k - 1][0]
                fr = cv2.addWeighted(prev, 1 - alpha, im, alpha, 0)
            else:
                fr = im.copy()
                # a little handheld drift so it is not a frozen frame
                M = np.float32([[1, 0, 0.6 * np.sin(i * 0.3)], [0, 1, 0.4 * np.sin(i * 0.21)]])
                fr = cv2.warpAffine(fr, M, (w, h), borderMode=cv2.BORDER_REFLECT)
            frames.append(fr)
            labels.append(label)
    write_video(a.out, frames, a.fps)
    with open(a.out + ".labels.json", "w") as fh:
        json.dump(labels, fh)
    print(f"wrote {a.out}: {len(frames)} frames ({len(frames)/a.fps:.1f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
