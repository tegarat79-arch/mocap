#!/usr/bin/env python3
"""Make sure MediaPipe's pose models exist locally.

MediaPipe downloads ``pose_landmark_full/heavy.tflite`` from
``storage.googleapis.com`` on first use.  On restricted networks that fails,
so this script extracts the same weights from the official MediaPipe npm
packages instead (``@mediapipe/pose``), which are served by the npm registry.

    python tools/fetch_models.py            # add heavy + lite next to mediapipe
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tarfile
import tempfile

WANT = {
    "pose_landmark_heavy.tflite": "pose_landmark_heavy.tflite",
    "pose_landmark_lite.tflite": "pose_landmark_lite.tflite",
    "pose_landmark_full.tflite": "pose_landmark_full.tflite",
}


def pose_module_dir() -> str:
    import mediapipe

    return os.path.join(os.path.dirname(mediapipe.__file__), "modules", "pose_landmark")


def main() -> int:
    dst = pose_module_dir()
    missing = [f for f in WANT if not os.path.exists(os.path.join(dst, f))]
    if not missing:
        print(f"all pose models present in {dst}")
        return 0
    print(f"missing: {missing} -> extracting from @mediapipe/pose (npm)")
    with tempfile.TemporaryDirectory() as tmp:
        try:
            subprocess.run(["npm", "pack", "@mediapipe/pose", "--silent"],
                           cwd=tmp, check=True, capture_output=True)
        except Exception as e:
            print("npm pack failed:", e)
            print("Alternative: copy the .tflite files from another mediapipe install,")
            print(f"or set them manually in {dst}")
            return 1
        tgz = [f for f in os.listdir(tmp) if f.endswith(".tgz")][0]
        with tarfile.open(os.path.join(tmp, tgz)) as tf:
            for member in tf.getmembers():
                base = os.path.basename(member.name)
                if base in WANT:
                    with tf.extractfile(member) as src, \
                            open(os.path.join(dst, WANT[base]), "wb") as out:
                        shutil.copyfileobj(src, out)
                    print("  wrote", os.path.join(dst, WANT[base]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
