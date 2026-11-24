#!/usr/bin/env python3
"""Command line entry point.

    python -m mocap_katana.cli VIDEO --out OUT_DIR --mode full
    python -m mocap_katana.cli VIDEO --out OUT_DIR --mode defence

`full`    : strict frame-by-frame rigging of a short attack clip (all frames
            exported, sword mask per frame, QA sheet).
`defence` : same rigging but the sword-arm activity analysis splits the long
            talking clip into guard windows and extracts the real blocks.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

from .pipeline import RunConfig, run_video


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("videos", nargs="+", help="input video file(s)")
    ap.add_argument("--out", default="out", help="output root directory")
    ap.add_argument("--mode", choices=["full", "defence"], default="full")
    ap.add_argument("--max-width", type=int, default=1280,
                    help="processing width; higher = more accurate, slower")
    ap.add_argument("--model", type=int, choices=[0, 1, 2], default=2,
                    help="mediapipe pose model complexity (2 = heaviest)")
    ap.add_argument("--no-hands", action="store_true")
    ap.add_argument("--no-preview", action="store_true")
    ap.add_argument("--no-masks", action="store_true")
    ap.add_argument("--masks-only-events", action="store_true")
    ap.add_argument("--start", type=int, default=None, help="first frame")
    ap.add_argument("--end", type=int, default=None, help="last frame (exclusive)")
    ap.add_argument("--sword-length", type=float, default=1.02,
                    help="katana total length in metres (kashira->kissaki)")
    args = ap.parse_args(argv)

    summary = {}
    for v in args.videos:
        name = os.path.splitext(os.path.basename(v))[0]
        out_dir = os.path.join(args.out, name)
        cfg = RunConfig(mode=args.mode, max_width=args.max_width,
                        model_complexity=args.model,
                        detect_hands=not args.no_hands,
                        render_preview=not args.no_preview,
                        save_masks=not args.no_masks,
                        masks_only_events=args.masks_only_events,
                        start=args.start, end=args.end,
                        total_len_m=args.sword_length)
        print(f"\n=== {name} ({args.mode}) -> {out_dir}")
        summary[name] = run_video(v, out_dir, cfg)
    with open(os.path.join(args.out, "summary.json"), "w") as fh:
        json.dump(summary, fh, indent=2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
