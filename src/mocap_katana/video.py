"""Video IO helpers built on ffmpeg (imageio-ffmpeg binary) + OpenCV.

Everything works with any codec ffmpeg can decode, decodes one frame at a
time (streaming) so long clips never have to fit in RAM, and can dump a
frame-exact PNG sequence for visual QA.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
from dataclasses import dataclass
from typing import Iterator, Optional, Tuple

import cv2
import numpy as np


def ffmpeg_exe() -> str:
    env = os.environ.get("FFMPEG_BINARY")
    if env and os.path.exists(env):
        return env
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:  # pragma: no cover
        exe = shutil.which("ffmpeg")
        if not exe:
            raise RuntimeError(
                "ffmpeg not found. `pip install imageio-ffmpeg` or set FFMPEG_BINARY."
            )
        return exe


@dataclass
class VideoInfo:
    path: str
    width: int
    height: int
    fps: float
    n_frames: int
    duration: float
    rotation: int = 0

    def as_dict(self) -> dict:
        return dict(
            path=self.path,
            width=self.width,
            height=self.height,
            fps=self.fps,
            n_frames=self.n_frames,
            duration=self.duration,
            rotation=self.rotation,
        )


def probe(path: str) -> VideoInfo:
    """Read stream metadata with ffprobe (bundled with imageio-ffmpeg wheel)."""
    exe = ffmpeg_exe()
    probe_exe = exe.replace("ffmpeg-", "ffprobe-")
    if os.path.exists(probe_exe):
        cmd = [
            probe_exe, "-v", "error", "-select_streams", "v:0",
            "-show_entries", "stream=width,height,r_frame_rate,nb_frames,"
            "duration,avg_frame_rate:stream_tags=rotate:stream_side_data=rotation",
            "-of", "json", path,
        ]
        out = subprocess.run(cmd, capture_output=True, text=True).stdout
        try:
            st = json.loads(out)["streams"][0]
            w, h = int(st["width"]), int(st["height"])
            num, den = (st.get("avg_frame_rate") or st["r_frame_rate"]).split("/")
            fps = float(num) / float(den) if float(den) else 30.0
            n = int(st.get("nb_frames") or 0)
            dur = float(st.get("duration") or 0.0)
            rot = 0
            for sd in st.get("side_data_list", []) or []:
                if "rotation" in sd:
                    rot = int(float(sd["rotation"]))
            if not rot:
                rot = int(float((st.get("tags") or {}).get("rotate", 0) or 0))
            if not n and dur:
                n = int(round(dur * fps))
            if rot % 180:
                w, h = h, w
            return VideoInfo(path, w, h, fps, n, dur, rot)
        except Exception:
            pass
    cap = cv2.VideoCapture(path)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    return VideoInfo(path, w, h, fps, n, n / fps if fps else 0.0)


def count_frames(path: str) -> int:
    """Exact frame count (decodes the file; accurate where nb_frames is absent)."""
    cmd = [ffmpeg_exe(), "-v", "error", "-i", path, "-map", "0:v:0",
           "-c", "copy", "-f", "null", "-"]
    cmd = [ffmpeg_exe(), "-v", "error", "-i", path, "-map", "0:v:0",
           "-f", "null", "-nostats", "-progress", "pipe:1", "-"]
    out = subprocess.run(cmd, capture_output=True, text=True).stdout
    n = 0
    for line in out.splitlines():
        if line.startswith("frame="):
            n = max(n, int(line.split("=", 1)[1]))
    return n


def iter_frames(path: str, start: int = 0, end: Optional[int] = None,
                info: Optional[VideoInfo] = None, max_width: Optional[int] = None
                ) -> Iterator[Tuple[int, np.ndarray]]:
    """Yield (frame_index, BGR uint8) frames decoded by ffmpeg.

    Bounded memory, tolerant of variable frame rate containers (ffmpeg
    re-samples to a constant rate given by -r so indices stay monotonic).
    """
    info = info or probe(path)
    cmd = [ffmpeg_exe(), "-v", "error", "-nostdin"]
    if start:
        cmd += ["-ss", f"{start / info.fps:.6f}"]
    cmd += ["-i", path, "-map", "0:v:0"]
    if max_width:
        cmd += ["-vf", f"scale='if(gt(iw,{max_width}),{max_width},iw)':-2"]
    cmd += ["-r", f"{info.fps}", "-f", "rawvideo", "-pix_fmt", "bgr24", "pipe:1"]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, bufsize=10 ** 8)
    w, h = info.width, info.height
    if max_width and w > max_width:
        h = int(round(h * max_width / w / 2)) * 2
        w = max_width
    fbytes = w * h * 3
    idx = start
    try:
        while True:
            buf = proc.stdout.read(fbytes)
            if not buf or len(buf) < fbytes:
                break
            if end is not None and idx >= end:
                break
            yield idx, np.frombuffer(buf, np.uint8).reshape(h, w, 3)
            idx += 1
    finally:
        proc.stdout.close()
        proc.kill()
        proc.wait()


def extract_frames(path: str, out_dir: str, every: int = 1, start: int = 0,
                   end: Optional[int] = None, jpg: bool = True) -> int:
    """Dump frames to disk as ``frame_000123.png`` for manual verification."""
    os.makedirs(out_dir, exist_ok=True)
    info = probe(path)
    n = 0
    for idx, frame in iter_frames(path, start, end, info):
        if (idx - start) % every:
            continue
        name = os.path.join(out_dir, f"frame_{idx:06d}." + ("jpg" if jpg else "png"))
        cv2.imwrite(name, frame, [cv2.IMWRITE_JPEG_QUALITY, 92] if jpg else [])
        n += 1
    return n


def _even(v: int) -> int:
    return v if v % 2 == 0 else v - 1


def _encoder(out_path: str, w: int, h: int, fps: float, crf: int = 18,
             pix_fmt: str = "bgr24"):
    cmd = [ffmpeg_exe(), "-v", "error", "-y", "-f", "rawvideo",
           "-pix_fmt", pix_fmt, "-s", f"{w}x{h}", "-r", f"{fps}", "-i", "pipe:0",
           "-c:v", "libx264", "-preset", "medium", "-crf", str(crf),
           "-pix_fmt", "yuv420p", "-movflags", "+faststart", out_path]
    return subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)


def write_video(path: str, frames, fps: float, crf: int = 18) -> None:
    """Encode an iterable of BGR frames to H.264 mp4 (odd sizes are cropped)."""
    proc = None
    err = b""
    try:
        for frame in frames:
            h, w = frame.shape[:2]
            if proc is None:
                proc = _encoder(path, _even(w), _even(h), fps, crf)
            if frame.shape[0] != _even(h) or frame.shape[1] != _even(w):
                frame = frame[:_even(h), :_even(w)]
            proc.stdin.write(np.ascontiguousarray(frame, dtype=np.uint8).tobytes())
    except BrokenPipeError:
        pass
    finally:
        if proc is not None:
            try:
                proc.stdin.close()
            except Exception:
                pass
            err = proc.stderr.read() or b""
            proc.wait()
    if proc is not None and proc.returncode not in (0, None) and not os.path.exists(path):
        raise RuntimeError(f"ffmpeg encode failed ({proc.returncode}): "
                           f"{err.decode(errors='replace')[:800]}")


def rgba_overlay_to_video(path: str, frames, fps: float) -> None:
    """Encode frames with alpha (H,W,4) to a VP9 webm with transparency."""
    cmd = [ffmpeg_exe(), "-v", "warning", "-y", "-f", "rawvideo",
           "-pix_fmt", "rgba", "-s", "WxH", "-r", str(fps), "-i", "pipe:0",
           "-c:v", "libvpx-vp9", "-pix_fmt", "yuva420p", "-b:v", "0",
           "-crf", "28", "-auto-alt-ref", "0", path]
    proc = None
    for frame in frames:
        h, w = frame.shape[:2]
        if proc is None:
            cmd[cmd.index("WxH")] = f"{w}x{h}"
            proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        proc.stdin.write(np.ascontiguousarray(frame).tobytes())
    if proc is not None:
        proc.stdin.close()
        proc.wait()
