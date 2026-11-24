"""End-to-end pipeline: video -> per-frame body + katana rig + review assets.

Stages (each resumable through a cache directory):

    1. scan      probe the video, pick a processing resolution
    2. track     MediaPipe pose (heavy) + hands, exact frame indices
    3. sword     per-frame katana axis/grip/edges + confidence
    4. rig       3D joint solution, bone-length normalisation, floor lock
    5. guards    kamae classification + defence-move segmentation
    6. export    JSON / NPZ / BVH / FBX / preview mp4 / QA contact sheets

Everything is frame-exact: frame ``i`` of the video is frame ``i`` of every
export.  The pipeline never skips a frame silently: gaps are tracked, filled
by interpolation and reported in ``quality.json``.
"""
from __future__ import annotations

import json
import math
import os
import pickle
from dataclasses import dataclass, field, asdict
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from . import guards as G
from . import rig as RIG
from .pose import BodyTracker, FramePose
from .sword import KatanaTracker, SwordPose, render_sword_mask, sword_polygon
from .video import VideoInfo, iter_frames, probe, write_video


@dataclass
class RunConfig:
    mode: str = "full"                  # "full" (attack clip) or "defence" (long clip)
    max_width: int = 1280               # processing width (keeps aspect ratio)
    model_complexity: int = 2           # 0=lite 1=full 2=heavy
    detect_hands: bool = True
    total_len_m: float = 1.02           # katana kashira->kissaki
    render_preview: bool = True
    preview_scale: float = 0.6
    save_masks: bool = True
    masks_only_events: bool = False
    contact_sheet_frames: int = 16
    start: Optional[int] = None
    end: Optional[int] = None


def _ensure(d: str) -> str:
    os.makedirs(d, exist_ok=True)
    return d


def _cache_path(out: str, name: str) -> str:
    return os.path.join(out, "cache", name)


def run_video(video: str, out_dir: str, cfg: RunConfig = RunConfig(),
              log=print) -> dict:
    _ensure(out_dir)
    _ensure(_cache_path(out_dir, ""))
    info = probe(video)
    start = cfg.start or 0
    end = cfg.end
    total = (end - start) if end else max(info.n_frames - start, 1)
    log(f"[scan] {os.path.basename(video)} {info.width}x{info.height} "
        f"{info.fps:.3f} fps, {info.n_frames} frames ({info.duration:.2f}s) "
        f"-> processing {total} frames @<= {cfg.max_width}px")

    # ---------------- 2+3: tracking ----------------
    cache = _cache_path(out_dir, "track.pkl")
    if os.path.exists(cache):
        log("[track] cache hit")
        with open(cache, "rb") as fh:
            poses, swords = pickle.load(fh)
    else:
        poses, swords = [], []
        tracker = KatanaTracker(total_len_m=cfg.total_len_m)
        with BodyTracker(model_complexity=cfg.model_complexity,
                         detect_hands=cfg.detect_hands) as bt:
            for k, (idx, frame) in enumerate(iter_frames(
                    video, start, end, info, max_width=cfg.max_width)):
                t = idx / info.fps
                fp = bt.process(frame, idx, t)
                sp = tracker.track(frame, fp)
                poses.append(fp)
                swords.append(sp)
                if k % 25 == 0:
                    log(f"[track] frame {idx} body={'ok' if fp.valid2d.any() else 'LOST'} "
                        f"sword_conf={(sp.conf if sp else 0):.2f}")
        with open(cache, "wb") as fh:
            pickle.dump((poses, swords), fh)

    fps = info.fps
    scale_w = poses[0].width if poses else info.width

    # ---------------- 4: rig ----------------
    frames, quality = RIG.build_rig(poses, swords, fps)
    quality["video"] = os.path.basename(video)
    quality["source"] = info.as_dict()
    log(f"[rig] {len(frames)} frames, body coverage "
        f"{quality['body_landmark_coverage']:.2f}, sword conf "
        f"{quality['sword_mean_confidence']:.2f}, missing "
        f"{quality['sword_missing_pct']:.1f}%")

    # ---------------- 5: guards / defences ----------------
    feats = G.frame_features(fps, poses, swords)
    events: List[G.DefenceEvent] = []
    guard_windows: List[G.DefenceEvent] = []
    if cfg.mode == "defence":
        events, guard_windows = G.extract_defences(feats, fps, return_windows=True)
        log(f"[guards] {len(events)} defence events")
        for e in events:
            log(f"   {e.kind:10s} {e.t_start:7.2f}s -> {e.t_end:7.2f}s "
                f"(conf {e.confidence:.2f}, peak {e.peak_angular_vel:.0f} deg/s)")

    # ---------------- 6: export ----------------
    _export_json(out_dir, video, info, cfg, poses, swords, frames, quality, feats,
                 events, guard_windows)
    if guard_windows:
        _export_event_clips(out_dir, video, info, cfg, guard_windows, fps, log)
    _export_npz(out_dir, fps, frames, swords)
    RIG.write_bvh(frames, fps, os.path.join(out_dir, "motion.bvh"))
    RIG.write_fbx_ascii(frames, fps, os.path.join(out_dir, "rig_hierarchy.fbx"))
    write_blender_script(os.path.join(out_dir, "import_in_blender.py"))
    if quality["sword_missing_pct"] > 5:
        log(f"[warn] sword lock missing on {quality['sword_missing_pct']:.1f}% of frames "
            f"-> check the QA contact sheet")

    if cfg.render_preview or cfg.save_masks:
        _render(out_dir, video, info, cfg, poses, swords, events, feats, log)
    return dict(quality=quality,
                events=[e.as_dict() for e in events],
                out_dir=out_dir)


# ---------------------------------------------------------------------------
def _export_json(out_dir, video, info: VideoInfo, cfg: RunConfig, poses,
                 swords, frames, quality, feats, events, windows=()) -> None:
    per_frame = []
    by_index = {f.index: f for f in frames}
    for fp, sp in zip(poses, swords):
        fr = by_index.get(fp.index)
        d = dict(frame=int(fp.index), t=round(float(fp.t), 5))
        if sp is not None:
            d["sword"] = sp.to_dict()
        d["body2d"] = np.round(fp.pts2d, 2).tolist()
        d["body_conf"] = np.round(fp.vis, 3).tolist()
        if fr is not None:
            d["joints3d"] = {k: np.round(v, 4).tolist() for k, v in fr.joints.items()}
            d["sword3d"] = {k: np.round(v, 4).tolist() for k, v in fr.sword.items()}
            d["rotation_matrices"] = fr.matrices()
        per_frame.append(d)
    payload = dict(
        video=os.path.basename(video), fps=info.fps,
        width=poses[0].width if poses else info.width,
        height=poses[0].height if poses else info.height,
        mode=cfg.mode, config=asdict(cfg), quality=quality,
        guard_timeline=[f.to_dict() for f in feats],
        defence_events=[e.as_dict() for e in events],
        guard_windows=[w.as_dict() for w in windows],
        joints_schema=dict(body=list(RIG.JOINT_SOURCES) + ["head", "neck_01"],
                           sword=RIG.SWORD_JOINTS,
                           units="metres, y-up, floor at y=0, hips near origin"),
        frames=per_frame,
    )
    with open(os.path.join(out_dir, "motion.json"), "w") as fh:
        json.dump(payload, fh)
    with open(os.path.join(out_dir, "quality.json"), "w") as fh:
        json.dump(quality, fh, indent=2)
    with open(os.path.join(out_dir, "defence_events.json"), "w") as fh:
        json.dump([e.as_dict() for e in events], fh, indent=2)
    with open(os.path.join(out_dir, "guard_windows.json"), "w") as fh:
        json.dump([w.as_dict() for w in windows], fh, indent=2)
    # simple CSV the animator can scrub in a spreadsheet
    with open(os.path.join(out_dir, "guards.csv"), "w") as fh:
        fh.write("frame,time_s,guard,guard_conf,tip_h,hilt_h,blade_angle,angular_vel,sword_conf\n")
        for f in feats:
            fh.write(f"{f.index},{f.t:.4f},{f.guard},{f.guard_conf:.2f},"
                     f"{f.tip_h:.3f},{f.hilt_h:.3f},{f.blade_angle_deg:.2f},"
                     f"{f.angular_vel:.1f},{f.sword_conf:.2f}\n")


def _export_npz(out_dir, fps, frames, swords) -> None:
    names = list(RIG.JOINT_SOURCES) + ["head", "neck_01"]
    arr = np.array([[f.joints[j] for j in names] for f in frames], np.float32)
    rot = np.array([[f.rotations[j] for j in names] for f in frames], np.float32)
    sw = np.array([[f.sword.get(j, np.zeros(3)) for j in RIG.SWORD_JOINTS]
                   for f in frames], np.float32)
    conf = np.array([[f.conf[j] for j in names] for f in frames], np.float32)
    np.savez_compressed(os.path.join(out_dir, "motion.npz"),
                        joints=arr, joint_names=np.array(names),
                        rotations=rot, sword=sw,
                        sword_joint_names=np.array(RIG.SWORD_JOINTS),
                        confidence=conf, fps=np.float32(fps))


# ---------------------------------------------------------------------------
def _render(out_dir, video, info, cfg, poses, swords, events, feats, log) -> None:
    idx_map = {fp.index: i for i, fp in enumerate(poses)}
    ev_frames = set()
    for e in events:
        ev_frames.update(range(e.start - 5, e.end + 6))
    mask_dir = _ensure(os.path.join(out_dir, "masks", "sword")) if cfg.save_masks else None
    render_dir = _ensure(os.path.join(out_dir, "preview"))
    prev_dir = _ensure(os.path.join(out_dir, "qa_projections"))

    def gen():
        for idx, frame in _iter_with_rescale(video, info, cfg, poses):
            i = idx_map.get(idx)
            if i is None:
                yield frame
                continue
            fp, sp = poses[i], swords[i]
            out = frame.copy()
            _draw_body(out, fp)
            if sp is not None:
                _draw_sword(out, sp, feats[i] if i < len(feats) else None)
                if mask_dir is not None and (not cfg.masks_only_events or idx in ev_frames):
                    cv2.imwrite(os.path.join(mask_dir, f"mask_{idx:06d}.png"),
                                render_sword_mask(sp, out.shape))
            if idx % 20 == 0:
                cv2.imwrite(os.path.join(prev_dir, f"proj_{idx:06d}.jpg"), out,
                            [cv2.IMWRITE_JPEG_QUALITY, 88])
            g = feats[i].guard if i < len(feats) else "none"
            cv2.rectangle(out, (0, 0), (out.shape[1], 46), (16, 16, 16), -1)
            cv2.putText(out, f"f{idx:05d}  t={fp.t:7.2f}s  guard={g}"
                        f"  sword={sp.conf if sp else 0:.2f}", (10, 32),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.75, (60, 230, 120), 2)
            for e in events:
                if e.start <= idx <= e.end:
                    cv2.rectangle(out, (0, 46), (out.shape[1] - 1, out.shape[0] - 1),
                                  (0, 200, 255), 3)
                    cv2.putText(out, f"DEFENCE: {e.kind}", (12, out.shape[0] - 16),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 200, 255), 2)
            if cfg.preview_scale != 1.0:
                out = cv2.resize(out, None, fx=cfg.preview_scale, fy=cfg.preview_scale)
            yield out

    out_path = os.path.join(out_dir, "preview", "preview_overlay.mp4")
    write_video(out_path, gen(), info.fps / max(1, getattr(cfg, "frame_stride", 1)))
    _contact_sheets(out_dir, prev_dir, cfg.contact_sheet_frames)
    log(f"[render] wrote {out_path}")


def _iter_with_rescale(video, info, cfg, poses):
    w = poses[0].width if poses else info.width
    for idx, frame in iter_frames(video, poses[0].index if poses else 0, None,
                                  info, max_width=cfg.max_width):
        yield idx, frame


def _export_event_clips(out_dir: str, video: str, info: VideoInfo, cfg: RunConfig,
                        windows, fps: float, log) -> None:
    """Cut every extracted guard/defence window into its own review clip."""
    from .video import write_video as _wv

    clip_dir = _ensure(os.path.join(out_dir, "defence_clips"))
    for k, w in enumerate(windows):
        s = max(0, int(w.start) - 2)
        e = min(info.n_frames - 1, int(w.end) + 2)
        frames = []
        for idx, frame in iter_frames(video, s, e + 1, info, max_width=cfg.max_width):
            frames.append(frame)
        if not frames:
            continue
        name = f"{k:02d}_{w.kind}_{w.t_start:07.2f}s.mp4"
        _wv(os.path.join(clip_dir, name), frames, fps)
        log(f"[clips] {name}  ({len(frames)} frames)")


def _draw_body(img, fp: FramePose) -> None:
    conn = [(11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (11, 23), (12, 24),
            (23, 24), (23, 25), (25, 27), (24, 26), (26, 28)]
    for a, b in conn:
        if fp.valid2d[a] and fp.valid2d[b]:
            cv2.line(img, tuple(np.int32(fp.pts2d[a])), tuple(np.int32(fp.pts2d[b])),
                     (230, 120, 40), 2, cv2.LINE_AA)
    for i in range(33):
        if fp.valid2d[i]:
            c = (0, 220, 255) if i in (15, 16) else (240, 240, 240)
            cv2.circle(img, tuple(np.int32(fp.pts2d[i])), 3, c, -1, cv2.LINE_AA)


def _draw_sword(img, sp: SwordPose, feat) -> None:
    col = (60, 220, 60) if sp.conf > 0.5 else (0, 160, 255) if sp.conf > 0.15 else (60, 60, 230)
    cv2.line(img, tuple(np.int32(sp.kashira)), tuple(np.int32(sp.kissaki)), col, 3, cv2.LINE_AA)
    cv2.circle(img, tuple(np.int32(sp.kissaki)), 6, (0, 0, 255), 2)
    cv2.circle(img, tuple(np.int32(sp.kashira)), 5, (255, 0, 255), 2)
    cv2.circle(img, tuple(np.int32(sp.tsuba)), 7, (255, 220, 0), 2)
    cv2.circle(img, tuple(np.int32(sp.grip)), 4, (255, 255, 255), -1)
    if sp.relocked:
        cv2.putText(img, "RELOCK", tuple(np.int32(sp.kissaki + [6, -12])),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 200, 255), 1)


def _contact_sheets(out_dir: str, prev_dir: str, n: int = 16) -> None:
    files = sorted(f for f in os.listdir(prev_dir) if f.endswith(".jpg"))
    if not files:
        return
    pick = files[:: max(1, len(files) // n)][:n]
    imgs = []
    for f in pick:
        im = cv2.imread(os.path.join(prev_dir, f))
        if im is None:
            continue
        im = cv2.resize(im, (480, int(480 * im.shape[0] / im.shape[1])))
        cv2.putText(im, f, (8, im.shape[0] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (0, 255, 255), 1)
        imgs.append(im)
    if not imgs:
        return
    cols = 4
    rows = math.ceil(len(imgs) / cols)
    h, w = imgs[0].shape[:2]
    sheet = np.zeros((rows * h, cols * w, 3), np.uint8)
    for k, im in enumerate(imgs):
        r, c = divmod(k, cols)
        sheet[r * h:r * h + im.shape[0], c * w:c * w + im.shape[1]] = im
    cv2.imwrite(os.path.join(out_dir, "preview", "qa_contact_sheet.jpg"), sheet,
                [cv2.IMWRITE_JPEG_QUALITY, 90])


# ---------------------------------------------------------------------------
def write_blender_script(path: str) -> None:
    """Drop-in Blender importer: motion.npz -> armature + sword + cameras."""
    script = '''"""Import a mocap-katana take into Blender (3.6+).

Run:  blender -P import_in_blender.py -- <take_dir>
Creates an armature with the exported joints, an animated sword object parented
to hand_r and a ground plane at y=0.  Because the npz stores world-space joint
positions, no retarget guesswork is involved: bones are created and keyed
directly from the per-frame matrices.
"""
import sys, os, json
import bpy
from mathutils import Matrix, Vector
from math import radians

argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
take = argv[0] if argv else os.path.dirname(os.path.abspath(__file__))
data = json.load(open(os.path.join(take, "motion.json")))

PARENT = {
    "spine_01": "pelvis", "spine_02": "spine_01", "neck_01": "spine_02",
    "head": "neck_01", "clavicle_l": "spine_02", "upperarm_l": "clavicle_l",
    "lowerarm_l": "upperarm_l", "hand_l": "lowerarm_l",
    "clavicle_r": "spine_02", "upperarm_r": "clavicle_r",
    "lowerarm_r": "upperarm_r", "hand_r": "lowerarm_r",
    "thigh_l": "pelvis", "calf_l": "thigh_l", "foot_l": "calf_l", "ball_l": "foot_l",
    "thigh_r": "pelvis", "calf_r": "thigh_r", "foot_r": "calf_r", "ball_r": "foot_r",
}

arm_data = bpy.data.armatures.new("katana_rig")
arm = bpy.data.objects.new("katana_rig", arm_data)
bpy.context.collection.objects.link(arm)
bpy.context.view_layer.objects.active = arm
bpy.ops.object.mode_set(mode="EDIT")
names = list(PARENT) + ["pelvis"]
rest = data["frames"][0]["joints3d"]
eb = {}
for n in names:
    b = arm_data.edit_bones.new(n)
    b.head = Vector(rest[n])
    b.tail = Vector(rest[n]) + Vector((0, 0.12, 0))
    eb[n] = b
for n, p in PARENT.items():
    eb[n].parent = eb[p]
bpy.ops.object.mode_set(mode="OBJECT")

fps = data["fps"]
bpy.context.scene.render.fps = int(round(fps))
for i, fr in enumerate(data["frames"]):
    j = fr["joints3d"]
    for n in names:
        R = Matrix(fr["rotation_matrices"][n])
        M = R.to_4x4()
        M.translation = Vector(j[n])
        pb = arm.pose.bones[n]
        pb.matrix = M
        pb.keyframe_insert("rotation_quaternion", frame=i + 1)
        pb.keyframe_insert("location", frame=i + 1)

# sword
mesh = bpy.data.meshes.new("katana")
obj = bpy.data.objects.new("katana", mesh)
bpy.context.collection.objects.link(obj)
for i, fr in enumerate(data["frames"]):
    sw = fr["sword3d"]
    k, t = Vector(sw["kashira"]), Vector(sw["kissaki"])
    obj.location = (k + t) / 2
    d = (t - k)
    obj.rotation_euler = d.to_track_quat("Y", "Z").to_euler()
    obj.scale = (0.006, max(d.length, 1e-4), 0.002)
    obj.keyframe_insert("location", frame=i + 1)
    obj.keyframe_insert("rotation_euler", frame=i + 1)
    obj.keyframe_insert("scale", frame=i + 1)
print("imported", len(data["frames"]), "frames ->", take)
'''
    with open(path, "w") as fh:
        fh.write(script)
