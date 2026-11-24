#!/usr/bin/env python3
"""Build a synthetic test clip with KNOWN sword ground truth.

We warp a single generated still along a scripted sword motion (rotate about
the grip + translate), so we know exactly where the blade is in every frame.
That gives the tracker an objective accuracy number before real footage lands.

Usage:
    python tools/make_synthetic_clip.py --src testdata/src_pose_chudan.png \
        --out testdata/synth_swing.mp4 --frames 60

Notes: the source image must show the whole body plus the full sword.  The
script rewrites the GT json next to the video as <out>.gt.json.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from mocap_katana.video import write_video  # noqa: E402


def find_sword_seed(img: np.ndarray, debug: str | None = None):
    """Locate hilt-grip and tip in a still frame (Hough over strong edges)."""
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    g = cv2.createCLAHE(2.0, (8, 8)).apply(g)
    edges = cv2.Canny(cv2.GaussianBlur(g, (5, 5), 0), 60, 160)
    lines = cv2.HoughLinesP(edges, 1, np.pi / 360, threshold=70,
                            minLineLength=int(img.shape[0] * 0.18),
                            maxLineGap=12)
    if lines is not None and lines.ndim == 2:
        lines = lines[:, None, :]
    best = None
    if lines is None:
        raise SystemExit("no line found")
    for x1, y1, x2, y2 in lines[:, 0]:
        L = math.hypot(x2 - x1, y2 - y1)
        # blade is above the waist and spans a wide horizontal-ish band
        cy = (y1 + y2) / 2
        if cy > img.shape[0] * 0.6:
            continue
        if best is None or L > best[0]:
            best = (L, np.array([x1, y1], float), np.array([x2, y2], float))
    _, p, q = best
    # Hough often returns a fragment: grow it along its own direction using
    # gradient support so the seed spans hilt -> tip.
    mag = cv2.magnitude(cv2.Sobel(np.float32(g), cv2.CV_32F, 1, 0, 3),
                        cv2.Sobel(np.float32(g), cv2.CV_32F, 0, 1, 3))
    mag = cv2.GaussianBlur(mag, (5, 5), 0)
    d = q - p
    d /= np.linalg.norm(d) + 1e-9
    nrm = np.array([-d[1], d[0]])

    def support(pt, length):
        ts = np.linspace(-length / 2, length / 2, 25)
        acc = 0.0
        for t in ts:
            v = 0.0
            for o in (-1.5, 0.0, 1.5):
                pt2 = pt + d * t + nrm * o
                x, y = int(round(pt2[0])), int(round(pt2[1]))
                if 0 <= y < mag.shape[0] and 0 <= x < mag.shape[1]:
                    v += mag[y, x]
            acc += v
        return acc / len(ts)

    for end, sign in ((q, +1), (p, -1)):
        step = 8.0
        while True:
            nxt = end + d * sign * step
            if not (0 <= nxt[0] < img.shape[1] and 0 <= nxt[1] < img.shape[0]):
                break
            if support(nxt, 26) < 0.55 * support(end, 26):
                break
            end = nxt
        if sign > 0:
            q = end
        else:
            p = end
    return p, q


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", default="testdata/synth_swing.mp4")
    ap.add_argument("--frames", type=int, default=60)
    ap.add_argument("--fps", type=float, default=30.0)
    ap.add_argument("--amp", type=float, default=-38.0, help="swing amplitude (deg)")
    args = ap.parse_args()

    img = cv2.imread(args.src)
    if img is None:
        raise SystemExit(f"cannot read {args.src}")
    a, b = find_sword_seed(img)
    # The kashira is the end near the fists; the kissaki is the far end.
    # Use MediaPipe's wrists (same detector the pipeline uses) to decide.
    import mediapipe as mp
    with mp.solutions.pose.Pose(static_image_mode=True, model_complexity=1) as pose:
        res = pose.process(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    wrist = np.mean([[p.x * img.shape[1], p.y * img.shape[0]]
                     for p in res.pose_landmarks.landmark
                     if p.visibility > 0.3][:0] or
                    [[res.pose_landmarks.landmark[i].x * img.shape[1],
                      res.pose_landmarks.landmark[i].y * img.shape[0]]
                     for i in (15, 16)], axis=0)
    hilt, tip = (a, b) if np.linalg.norm(a - wrist) < np.linalg.norm(b - wrist) else (b, a)
    grip = hilt + (tip - hilt) * 0.22
    print(f"seed hilt={hilt.round(1)} tip={tip.round(1)} grip={grip.round(1)}")

    H, W = img.shape[:2]
    gt = []
    frames = []
    for i in range(args.frames):
        u = i / max(1, args.frames - 1)
        # scripted motion: swing the blade up and down + slight body drift
        ang = math.radians(args.amp * math.sin(u * math.pi * 2.0))
        dx = 18 * math.sin(u * math.pi)
        dy = -10 * math.sin(u * math.pi * 2.0)
        M = cv2.getRotationMatrix2D(tuple(grip), math.degrees(ang),
                                   1.0 + 0.02 * math.sin(u * math.pi))
        M[0, 2] += dx
        M[1, 2] += dy
        frame = cv2.warpAffine(img, M, (W, H), flags=cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_REFLECT)
        frames.append(frame)

        def tf(p):
            v = M @ np.array([p[0], p[1], 1.0])
            return v.astype(float)

        gt.append(dict(frame=i, kashira=tf(hilt).tolist(), kissaki=tf(tip).tolist(),
                       grip=tf(grip).tolist()))
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    write_video(args.out, frames, args.fps)
    with open(args.out + ".gt.json", "w") as fh:
        json.dump(gt, fh)
    print("wrote", args.out, len(frames), "frames")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
