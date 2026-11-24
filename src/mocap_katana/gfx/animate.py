"""Playable GIFs and videos of every clip - the deliverable you can eyeball.

    python -m mocap_katana.gfx.animate --out assets/media

Two products:

* **one GIF per clip** (``assets/media/gifs/<clip>.gif``) - loops forever for
  looping clips, plays once for one-shots.  GitHub renders these inline in a
  README or issue, which is the whole point: the motion must be *watchable*
  without a 3D engine.
* **videos**: a montage ``all_clips.mp4`` walking through the whole library
  with a caption card before each clip, plus per-family reels
  (``guards.mp4``, ``deflects.mp4``, ``attacks.mp4``, ``locomotion.mp4``,
  ``swordwork.mp4``).  Every video also gets a mute ``.gif`` twin so it can be
  dropped straight into a Markdown file.

Everything is rendered with ``raster.py`` from the exact data the GLB carries,
so the GIFs are a truthful preview of what the engine plays.

Timing note: GIF frame delay must be a whole number of centiseconds, so a
60 fps authoring rate is exported at 60/2 = 30 fps (delay 3.33 -> 3 cs is too
fast, 4 cs too slow; we resample the timeline instead of lying about the time).
"""
from __future__ import annotations

import argparse
import os
import struct
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from .. import dims
from . import raster as RS

# ---------------------------------------------------------------------------
# look
FAMILY_COLOR = {
    "guard": (0.32, 0.62, 0.95),
    "deflect": (1.00, 0.72, 0.24),
    "block": (0.95, 0.45, 0.35),
    "attack": (0.90, 0.32, 0.32),
    "react": (0.72, 0.45, 0.90),
    "sword": (0.35, 0.85, 0.70),
    "loco": (0.55, 0.80, 0.50),
}

CLIP_FAMILY = {
    "guard_chudan": "guard", "guard_jodan": "guard", "guard_gedan": "guard",
    "deflect_above": "deflect", "deflect_left": "deflect", "deflect_right": "deflect",
    "block_above": "block", "block_left": "block", "block_right": "block",
    "attack_kesa": "attack", "attack_kirioroshi": "attack", "draw_slash": "attack",
    "hit_reaction": "react", "hit_reaction_back": "react", "dodge_backstep": "react",
    "draw_katana": "sword", "sheathe_katana": "sword",
    "idle_combat": "loco", "walk_guarded": "loco", "run_leap": "loco",
    "strafe_left": "loco", "strafe_right": "loco", "crouch_ready": "loco",
}

SHORT: Dict[str, str] = {
    "guard_chudan": "CHUDAN   middle guard",
    "guard_jodan": "JODAN   high guard",
    "guard_gedan": "GEDAN   low guard",
    "deflect_above": "DEFLECT   from above",
    "deflect_left": "DEFLECT   left",
    "deflect_right": "DEFLECT   right",
    "block_above": "BLOCK   overhead",
    "block_left": "BLOCK   left",
    "block_right": "BLOCK   right",
    "attack_kesa": "ATTACK   kesa-giri",
    "attack_kirioroshi": "ATTACK   kirioroshi",
    "draw_slash": "NUKIUCHI   draw + cut",
    "hit_reaction": "HIT   front",
    "hit_reaction_back": "HIT   back",
    "dodge_backstep": "DODGE   backstep",
    "draw_katana": "BATTO   draw from saya",
    "sheathe_katana": "NOTO   sheathe",
    "idle_combat": "IDLE   combat ready",
    "walk_guarded": "WALK   guarded",
    "run_leap": "RUN   leap",
    "strafe_left": "STRAFE   left",
    "strafe_right": "STRAFE   right",
    "crouch_ready": "CROUCH   ready",
}

FAMILY_REELS = {
    "guards": ["guard_chudan", "guard_jodan", "guard_gedan"],
    "deflects": ["deflect_above", "deflect_left", "deflect_right"],
    "blocks": ["block_above", "block_left", "block_right"],
    "attacks": ["attack_kesa", "attack_kirioroshi", "draw_slash"],
    "reactions": ["hit_reaction", "hit_reaction_back", "dodge_backstep"],
    "swordwork": ["draw_katana", "sheathe_katana"],
    "locomotion": ["idle_combat", "walk_guarded", "run_leap", "strafe_left",
                   "strafe_right", "crouch_ready"],
}

# camera: fight clips read best from a 3/4 front, travel clips from the side
SIDE_CLIPS = {"walk_guarded", "run_leap", "dodge_backstep", "strafe_left",
              "strafe_right"}


def camera(clip_name: str) -> np.ndarray:
    if clip_name in SIDE_CLIPS:
        return RS.look_at([3.15, 1.22, 1.05], [0.0, 0.98, 0.0])
    return RS.look_at([2.30, 1.30, 2.62], [0.0, 0.98, 0.16])


# ---------------------------------------------------------------------------
@dataclass
class Frame:
    img: np.ndarray
    label: str


def resample_indices(n_frames: int, src_fps: float, dst_fps: float) -> List[int]:
    """Frame numbers that reproduce the clip's real duration at ``dst_fps``.

    Nearest-neighbour on the source timeline: a 120-frame 60 fps clip becomes
    60 frames at 30 fps, so the GIF plays at exactly the authored speed.  This
    is the difference between an honest preview and a slow-motion one.
    """
    if n_frames <= 1:
        return [0]
    want = max(2, int(round(n_frames / src_fps * dst_fps)))
    last = n_frames - 1
    return [int(round(i * last / (want - 1))) for i in range(want)]


def render_clip(clip, w: int = 400, h: int = 460, fov: float = 34.0,
                step: int = 1, indices: Optional[Sequence[int]] = None
                ) -> List[np.ndarray]:
    """Render (a resampled subset of) a clip's frames as BGR images."""
    view = camera(clip.name)
    out: List[np.ndarray] = []
    if indices is not None:
        idxs = list(indices)
    else:
        idxs = list(range(0, clip.frames, max(1, step)))
        if idxs and idxs[-1] != clip.frames - 1:
            idxs.append(clip.frames - 1)
    for i in idxs:
        R = RS.Raster(w, h, bg=(0.09, 0.10, 0.12))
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
        out.append(R.finish())
    return out


# ---------------------------------------------------------------------------
def _label_bar(img: np.ndarray, text: str, sub: str = "",
               color=(0.85, 0.85, 0.88)) -> np.ndarray:
    h, w = img.shape[:2]
    band = np.zeros((52, w, 3), np.uint8)
    band[:] = (22, 22, 26)
    _fit_text(band, text, 10, 22, w - 20, cv2.FONT_HERSHEY_DUPLEX, 0.56,
              tuple(int(c * 255) for c in color[::-1]), 1)
    if sub:
        _fit_text(band, sub, 10, 43, w - 20, cv2.FONT_HERSHEY_SIMPLEX, 0.44,
                  (145, 145, 150), 1)
    return np.vstack([band, img])


def _fit_text(img: np.ndarray, text: str, x: int, y: int, max_w: int,
              font, scale: float, color, thick: int = 1) -> None:
    """Draw text, shrinking until it fits ``max_w`` (no overflow off-frame)."""
    while scale > 0.28:
        (tw, _), _ = cv2.getTextSize(text, font, scale, thick)
        if tw <= max_w:
            break
        scale -= 0.04
    cv2.putText(img, text, (x, y), font, scale, color, thick, cv2.LINE_AA)


def _title_card(text: str, sub: str, w: int, h: int, color,
                hold: int = 12) -> List[np.ndarray]:
    """A caption panel that is the same size as a labelled clip frame.

    Clip frames are ``_label_bar``-topped, so the card must include the bar band
    too - otherwise its first frame is a different height and the stacked video
    flips it.  Text is auto-fitted to the width.
    """
    img = np.zeros((h, w, 3), np.uint8)
    img[:] = (20, 20, 24)
    bar = np.zeros((52, w, 3), np.uint8)
    bar[:] = (22, 22, 26)
    img[:52] = bar
    col = tuple(int(c * 255) for c in color[::-1])
    if text:
        _fit_text(img, text, 10, 24, w - 20, cv2.FONT_HERSHEY_DUPLEX, 0.62, col, 1)
    if sub:
        _fit_text(img, sub, 10, 44, w - 20, cv2.FONT_HERSHEY_SIMPLEX, 0.42,
                  (145, 145, 150), 1)
    return [img] * hold


# ---------------------------------------------------------------------------
def _global_palette(frames: Sequence[np.ndarray], n: int = 128) -> np.ndarray:
    """One palette for the whole clip, from a temporal median of samples.

    A per-frame palette would shimmer, and a palette built from frame 0 alone
    drops the colours that only appear mid-cut (the blade highlight, the red
    obi).  Sampling every Nth frame and taking the median pixels is cheap and
    stable.
    """
    picks = [frames[i] for i in range(0, len(frames), max(1, len(frames) // 12))]
    stack = np.stack(picks)
    med = np.median(stack, axis=0).astype(np.uint8)      # BGR
    from PIL import Image
    q = Image.fromarray(med[:, :, ::-1]).quantize(colors=n, method=Image.MEDIANCUT)
    return np.array(q.getpalette()[:n * 3], np.uint8).reshape(-1, 3)   # RGB


_LUT_CACHE: dict[bytes, tuple[np.ndarray, int]] = {}


def _index_lut(palette_rgb: np.ndarray, step: int = 8) -> tuple[np.ndarray, int]:
    """Nearest-palette LUT on a coarse RGB cube; cached per palette."""
    key = palette_rgb.tobytes() + bytes([step])
    hit = _LUT_CACHE.get(key)
    if hit is not None:
        return hit
    pal = palette_rgb.astype(np.int16)
    cube = np.arange(0, 256, step).astype(np.int16)
    grid = np.stack(np.meshgrid(cube, cube, cube, indexing="ij"), -1).reshape(-1, 3)
    lut = np.empty(len(grid), np.uint8)
    for i in range(0, len(grid), 8192):
        chunk = grid[i:i + 8192]
        d = ((chunk[:, None, :] - pal[None, :, :]) ** 2).sum(-1)
        lut[i:i + 8192] = np.argmin(d, axis=1)
    if len(_LUT_CACHE) > 8:
        _LUT_CACHE.clear()
    _LUT_CACHE[key] = (lut, step)
    return lut, step


def _index_frame(img_bgr: np.ndarray, palette_rgb: np.ndarray) -> np.ndarray:
    """Map a BGR frame onto a fixed palette (nearest colour, no dithering)."""
    h, w = img_bgr.shape[:2]
    rgb = img_bgr[:, :, ::-1].reshape(-1, 3).astype(np.int16)
    lut, step = _index_lut(palette_rgb)
    n = 256 // step
    key = ((rgb[:, 0] // step) * n * n
           + (rgb[:, 1] // step) * n
           + (rgb[:, 2] // step))
    return lut[key].reshape(h, w)


def _lzw_like_rows(_):
    return None


def write_gif(frames: Sequence[np.ndarray], path: str, fps: float = 30.0,
              loop: bool = True, max_colors: int = 128,
              progress: bool = False) -> str:
    """Write an animated GIF with per-frame durations we control ourselves.

    PIL silently *merges* a frame into the previous one when it considers them
    identical, which silently changes the clip's duration and drops frames.
    Here every frame gets its own palette index map and is written as its own
    GIF image block with its own delay, so the frame count and the timing are
    exactly what we asked for.
    """
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    # GIF delays are whole centiseconds, so 30 fps (33.33 ms) is not expressible
    # as a constant delay.  Instead of rounding it to 30 ms (which plays the clip
    # 10% fast), distribute 3/3/4 cs so the CUMULATIVE time matches the timeline
    # exactly: frame i ends at round((i+1)*100/fps) centiseconds.
    n = len(frames)
    boundaries = [int(round(i * 100.0 / max(fps, 1e-6))) for i in range(n + 1)]
    delays = [max(2, boundaries[i + 1] - boundaries[i]) for i in range(n)]
    h, w = frames[0].shape[:2]
    pal = _global_palette(frames, max_colors)
    keep = min(len(pal), max_colors)
    with open(path, "wb") as fh:
        fh.write(b"GIF89a")
        fh.write(struct.pack("<HH", w, h))
        fh.write(bytes([0xF7, 0x00, 0x00]))          # global table, 256 entries
        table = np.zeros((256, 3), np.uint8)
        table[:keep] = pal[:keep]
        fh.write(table.tobytes())
        # NETSCAPE looping extension
        fh.write(b"\x21\xff\x0bNETSCAPE2.0\x03\x01")
        fh.write(struct.pack("<H", 0 if loop else 1))
        fh.write(b"\x00")
        for k, fr in enumerate(frames):
            idx = _index_frame(fr, pal).astype(np.uint8)
            fh.write(b"\x21\xf9\x04")
            fh.write(struct.pack("<B", 0x04))        # disposal 1, no transparency
            fh.write(struct.pack("<H", delays[k]))
            fh.write(b"\x00\x00")
            fh.write(b"\x2c")
            fh.write(struct.pack("<HHHH", 0, 0, w, h))
            fh.write(b"\x00")                        # no local colour table
            fh.write(b"\x08")                        # LZW min code size 8
            fh.write(_lzw_encode(idx))
            if progress and k % 10 == 0:
                print(f"      gif {k}/{len(frames)}", flush=True)
        fh.write(b"\x3b")
    return path


def _lzw_encode(idx: np.ndarray, min_code: int = 8) -> bytes:
    """GIF LZW, variable code width, clear code on table overflow."""
    clear = 1 << min_code
    eoi = clear + 1
    w = idx.shape[1]
    # flatten rows in GIF order with a 1-pixel sentinel handled by explicit
    # dict lookups (no sentinel needed; the stream simply ends)
    stream = idx.reshape(-1).tolist()
    out = bytearray()
    bitbuf = 0
    bitcnt = 0
    code_size = min_code + 1
    table = {(i,): i for i in range(clear)}
    next_code = eoi + 1

    def emit(code):
        nonlocal bitbuf, bitcnt
        bitbuf |= code << bitcnt
        bitcnt += code_size
        while bitcnt >= 8:
            out.append(bitbuf & 0xFF)
            bitbuf >>= 8
            bitcnt -= 8

    emit(clear)
    cur = (stream[0],)
    for px in stream[1:]:
        nxt = cur + (px,)
        if nxt in table:
            cur = nxt
            continue
        emit(table[cur])
        if next_code < 4096:
            table[nxt] = next_code
            next_code += 1
            if next_code > (1 << code_size) and code_size < 12:
                code_size += 1
        else:
            emit(clear)
            table = {(i,): i for i in range(clear)}
            next_code = eoi + 1
            code_size = min_code + 1
        cur = (px,)
    emit(table[cur])
    emit(eoi)
    if bitcnt:
        out.append(bitbuf & 0xFF)
    # split into sub-blocks of at most 255 bytes
    body = bytearray()
    for i in range(0, len(out), 255):
        chunk = out[i:i + 255]
        body.append(len(chunk))
        body += chunk
    body.append(0)
    return bytes(body)


def write_video(frames: Sequence[np.ndarray], path: str, fps: float = 30.0,
                backend: str = "auto") -> str:
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    h, w = frames[0].shape[:2]
    for f in frames:
        if f.shape[:2] != (h, w):
            raise ValueError("all frames must share one size")
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    vw = cv2.VideoWriter(path, fourcc, fps, (w, h))
    if not vw.isOpened():
        raise RuntimeError(f"cannot open video writer for {path}")
    for f in frames:
        vw.write(f)
    vw.release()
    return path


# ---------------------------------------------------------------------------
def clip_media(clip, out_dir: str, w: int = 400, h: int = 460,
               fps_out: float = 30.0, step: int = 1) -> Dict[str, object]:
    """Render one clip to GIF + MP4, with a caption band burned in."""
    idxs = resample_indices(clip.frames, clip.fps, fps_out)
    frames = render_clip(clip, w, h, step=1, indices=idxs)
    fam = CLIP_FAMILY.get(clip.name, "loco")
    col = FAMILY_COLOR[fam]
    sub = f"{clip.frames}f @ {clip.fps:.0f}fps   {clip.frames / clip.fps:.2f}s"
    if clip.loop:
        sub += "   loop"
    tagged = [_label_bar(f, SHORT.get(clip.name, clip.name.upper()), sub, col)
              for f in frames]
    # preview GIFs always loop: a one-shot clip that freezes on its last frame
    # looks broken in a README.  The timing stays exact, and .mp4 is the
    # authoritative non-looping version.
    gif = write_gif(tagged, os.path.join(out_dir, "gifs", f"{clip.name}.gif"),
                    fps=fps_out, loop=True)
    mp4 = write_video(tagged, os.path.join(out_dir, "mp4", f"{clip.name}.mp4"),
                      fps=fps_out)
    return dict(name=clip.name, gif=gif, mp4=mp4, frames=len(tagged),
                seconds=round(len(tagged) / fps_out, 2))


def build(out_dir: str = "assets/media", w: int = 400, h: int = 460,
          fps_out: float = 30.0, only: Optional[Sequence[str]] = None,
          with_reels: bool = True) -> Dict[str, object]:
    from ..anim import clips as C

    lib = {c.name: c for c in C.library()}
    names = list(only) if only else list(lib)
    per_clip = {}
    for n in names:
        if n not in lib:
            raise SystemExit(f"unknown clip {n!r}")
        per_clip[n] = clip_media(lib[n], out_dir, w, h, fps_out)
        print(f"  gif+mp4 {n:20s} {per_clip[n]['frames']:4d} frames")

    made: Dict[str, object] = dict(clips=per_clip)

    # ---- per-family reels ------------------------------------------------
    if with_reels:
        reel_paths = {}
        for reel, members in FAMILY_REELS.items():
            frames: List[np.ndarray] = []
            fam_col = FAMILY_COLOR[CLIP_FAMILY.get(members[0], "loco")]
            frames += _title_card(reel.upper(), " / ".join(members), w, h + 52,
                                  fam_col, hold=10)
            for m in members:
                if m not in lib:
                    continue
                cl = lib[m]
                sub = f"{cl.frames}f @ {cl.fps:.0f}fps   {cl.frames / cl.fps:.2f}s"
                if cl.loop:
                    sub += "   loop"
                idxs = resample_indices(cl.frames, cl.fps, fps_out)
                rendered = [_label_bar(f, SHORT.get(m, m.upper()), sub, fam_col)
                            for f in render_clip(cl, w, h, indices=idxs)]
                frames += rendered
                frames += [rendered[-1]] * 8        # short beat between clips
            frames += _title_card("", "", w, h + 52, fam_col, hold=1)
            p = write_video(frames, os.path.join(out_dir, f"{reel}.mp4"), fps=fps_out)
            write_gif(frames, os.path.join(out_dir, f"{reel}.gif"), fps=fps_out,
                      loop=True)
            reel_paths[reel] = p
            print(f"  reel  {reel:20s} {len(frames):4d} frames")
        made["reels"] = reel_paths

    # ---- full library montage -------------------------------------------
    frames = []
    frames += _title_card("KATANA ANIMATION LIBRARY",
                          f"{len(lib)} clips   Sekiro-style guard / deflect / attack",
                          w, h + 52, (0.9, 0.9, 0.92), hold=14)
    for name in names:
        cl = lib[name]
        fam = CLIP_FAMILY.get(name, "loco")
        col = FAMILY_COLOR[fam]
        frames += _title_card(SHORT.get(name, name.upper()),
                              f"{cl.frames}f @ {cl.fps:.0f}fps   "
                              f"{cl.frames / cl.fps:.2f}s"
                              + ("   loop" if cl.loop else ""),
                              w, h + 52, col, hold=8)
        idxs = resample_indices(cl.frames, cl.fps, fps_out)
        rendered = [_label_bar(f, SHORT.get(name, name.upper()),
                               f"{cl.frames}f   {cl.frames / cl.fps:.2f}s", col)
                    for f in render_clip(cl, w, h, indices=idxs)]
        frames += rendered
        frames += [rendered[-1]] * 6
    p = write_video(frames, os.path.join(out_dir, "all_clips.mp4"), fps=fps_out)
    write_gif(frames, os.path.join(out_dir, "all_clips.gif"), fps=fps_out,
              loop=True)
    made["montage"] = p
    print(f"  montage all_clips {'':11s} {len(frames):4d} frames")
    return made


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="GIFs + videos of every clip")
    ap.add_argument("--out", default="assets/media")
    ap.add_argument("--width", type=int, default=400)
    ap.add_argument("--height", type=int, default=460)
    ap.add_argument("--fps", type=float, default=30.0)
    ap.add_argument("--clips", nargs="*", default=None)
    ap.add_argument("--no-reels", action="store_true")
    a = ap.parse_args(argv)
    made = build(a.out, a.width, a.height, a.fps, a.clips,
                 with_reels=not a.no_reels)
    print(f"\n{len(made['clips'])} clips -> {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
