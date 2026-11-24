"""Guard (kamae) classification and defence-move extraction.

Works on top of the per-frame body+sword tracks, so it is purely geometric
and auditable: every decision can be plotted against the video.

Guard classes implemented (katana, both hands on the hilt):
    chudan    middle guard      - blade forward, tip at throat height
    jodan     high guard        - sword above the head
    gedan     low guard         - tip pointing down towards the floor
    hasso     shoulder guard    - hilt beside the head, blade vertical
    waki      side guard        - hilt at the hip, blade back and low
    kasumi    high side guard   - hilt in front of the chest / shoulder height,
                                  blade diagonal across the upper body
    side_high / side_left / side_right : lateral blocks (受け) where the blade
                                  is thrown to one side above shoulder height
    none      not a recognised guard (talking, walking, resting the sword)

A *defence event* is a segment where the sword travels with high angular
velocity and settles into a stable guard, i.e. an actual blocking action
rather than a pause.  Those are the segments extracted from the long video.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .pose import FramePose
from .sword import SwordPose

GUARDS = ["chudan", "jodan", "gedan", "hasso", "waki", "kasumi",
          "side_high", "side_left", "side_right", "none"]

# Human-readable labels (also used in the report)
GUARD_FA = {
    "chudan": "چودان — گارد میانی",
    "jodan": "جودان — گارد بالا",
    "gedan": "گدان — گارد پایین",
    "hasso": "هسو — گارد کنار سر",
    "waki": "واکی — گارد کنار بدن",
    "kasumi": "کاسومی — گارد مورب بالا",
    "side_high": "دفاع از بالا",
    "side_left": "دفاع از سمت چپ",
    "side_right": "دفاع از سمت راست",
    "none": "بدون گارد مشخص",
}


@dataclass
class FrameFeatures:
    index: int
    t: float
    guard: str
    guard_conf: float
    # geometry, all relative to body scale (1.0 = shoulder-to-hip length)
    tip_h: float          # tip height above hip, in body units
    hilt_h: float         # hilt height above hip
    tip_dx: float         # tip lateral offset from body centre (right = +)
    hilt_dx: float
    blade_angle_deg: float  # screen angle of blade (0 = horizontal to the right)
    angular_vel: float    # deg / s
    tip_speed: float      # body units / s
    body_speed: float
    sword_conf: float

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class DefenceEvent:
    start: int
    end: int
    kind: str                  # guard label reached
    peak_angle_deg: float
    peak_angular_vel: float
    t_start: float
    t_end: float
    confidence: float
    notes: str = ""

    def as_dict(self) -> dict:
        d = asdict(self)
        d["duration_s"] = round(self.t_end - self.t_start, 3)
        return d


# ---------------------------------------------------------------------------
def frame_features(fps: float, poses: List[FramePose], swords: List[SwordPose]
                   ) -> List[FrameFeatures]:
    """Compute per-frame geometry and classify each frame's guard."""
    n = len(poses)
    out: List[FrameFeatures] = []
    prev_angle = None
    prev_tip = None
    prev_time = None
    prev_hip_centre = None
    for i, (fp, sp) in enumerate(zip(poses, swords)):
        scale = max(fp.scale_px_per_m(), 1e-3)
        if sp is None:
            out.append(FrameFeatures(fp.index, fp.t, "none", 0.0,
                                     0, 0, 0, 0, 0, 0, 0, 0, 0, 0.0))
            continue
        hip = (fp.pts2d[23] + fp.pts2d[24]) / 2.0
        sh = (fp.pts2d[11] + fp.pts2d[12]) / 2.0
        # y grows downwards in image space -> flip for "height".
        # Unit = torso height, but never smaller than the shoulder width, so a
        # leaning/rotating performer does not blow up the normalised values.
        torso = max(abs(hip[1] - sh[1]), 0.9 * abs(fp.pts2d[11][0] - fp.pts2d[12][0]), 1e-3)
        tip_h = (hip[1] - sp.kissaki[1]) / torso
        hilt_h = (hip[1] - sp.grip[1]) / torso
        tip_dx = (sp.kissaki[0] - hip[0]) / torso
        hilt_dx = (sp.grip[0] - hip[0]) / torso
        ang = float(np.degrees(np.arctan2(-(sp.kissaki[1] - sp.kashira[1]),
                                          (sp.kissaki[0] - sp.kashira[0]))))
        av = 0.0
        if prev_angle is not None and prev_time is not None:
            dt = max(fp.t - prev_time, 1e-3)
            av = abs(_wrap(ang - prev_angle)) / dt
        ts = 0.0
        if prev_tip is not None and prev_time is not None:
            ts = float(np.linalg.norm(sp.kissaki - prev_tip)) / max(fp.t - prev_time, 1e-3) / torso
        bs = 0.0
        if prev_hip_centre is not None and prev_time is not None:
            bs = float(np.linalg.norm(hip - prev_hip_centre)) / max(fp.t - prev_time, 1e-3) / torso
        # a low-confidence sword lock must not produce a confident guard label
        gc_scale = float(np.clip((sp.conf - 0.25) / 0.45, 0.0, 1.0))
        g, gc = classify_guard(tip_h, hilt_h, tip_dx, hilt_dx, ang)
        if abs(tip_h) > 3.5 or abs(hilt_h) > 3.0 or abs(tip_dx) > 3.5:
            g, gc = "none", 0.2 * gc_scale      # implausible geometry -> no claim
        else:
            gc *= gc_scale
        out.append(FrameFeatures(fp.index, fp.t, g, gc, tip_h, hilt_h, tip_dx,
                                 hilt_dx, ang, av, ts, bs, float(sp.conf)))
        prev_angle, prev_tip, prev_time, prev_hip_centre = ang, sp.kissaki.copy(), fp.t, hip
    return out


def classify_guard(tip_h: float, hilt_h: float, tip_dx: float, hilt_dx: float,
                   angle_deg: float) -> Tuple[str, float]:
    """Rule-based kamae classifier.

    Inputs are normalised by torso height, +y up, +dx = image right, the
    origin is the hip centre.  Rules are ordered from the most distinctive
    posture to the most generic, so a guard is never claimed twice.

    The categories follow the kamae a kendoka actually shows on camera, plus
    the three lateral blocks the long clip is being mined for:

        jodan      hands above the head, blade up/back
        hasso      hilt beside the head (left or right), blade vertical
        gedan      tip down towards the floor
        waki       hilt at the hip, blade back
        chudan     middle guard, blade forward, tip at chest/throat height
        kasumi     hilt in front of the chest, blade diagonal across the body
        side_high  blade thrown up over the head (block from above)
        side_left  block to the performer's left
        side_right block to the performer's right
    """
    a = _wrap(angle_deg)
    blade_up = a > 45 or a < -135
    blade_down = -135 < a < -45
    blade_fwd = abs(a) <= 45           # pointing forward, roughly horizontal
    laterality = tip_dx - hilt_dx      # +: tip is to the image right of the hilt
    # a lateral block needs BOTH the hilt and the tip thrown to that side;
    # a kasumi merely tilts the blade while the hands stay centred
    hilt_side = abs(hilt_dx) > 0.35
    tip_side = abs(tip_dx) > 0.95

    # --- 1. hands above the head ------------------------------------------
    if hilt_h > 1.05:
        if abs(hilt_dx) <= 0.55 and (blade_up or tip_h > 1.6):
            return "jodan", 0.9
        if abs(hilt_dx) > 0.45 and abs(a) > 40:
            side = "left" if hilt_dx < 0 else "right"
            return f"side_{side}", 0.8
        return "jodan", 0.7

    # --- 2. hilt beside the head (hasso) -----------------------------------
    if hilt_h > 0.85 and abs(hilt_dx) > 0.18 and abs(a) > 55:
        return "hasso", 0.85

    # --- 2b. kasumi first: hands in front of the chest, blade diagonal -----
    if (0.2 < hilt_h <= 0.8 and abs(hilt_dx) < 0.45 and -0.15 < tip_h < 1.15
            and 25 < abs(a) < 80 and tip_h > hilt_h):
        return "kasumi", 0.75

    # --- 3. high lateral block: blade crosses above the shoulders ----------
    # (the hilt must be low: with the hilt at chest height and the blade
    # diagonal this is kasumi, not a lateral block)
    if tip_h > 1.0 and hilt_h < 0.75 and abs(a) > 20:
        if laterality > 0.9 and laterality > 2.0 * hilt_dx and tip_side:
            return "side_right", 0.8
        if laterality < -0.9 and laterality < 2.0 * hilt_dx and tip_side:
            return "side_left", 0.8
        if tip_h > 1.15:
            return "side_high", 0.75
        return "kasumi", 0.65

    # --- 4. low guard ------------------------------------------------------
    if tip_h < -0.35 and blade_down:
        return "gedan", 0.85
    if hilt_h < 0.1 and abs(a) > 100:
        return "waki", 0.8

    # --- 5. middle guard ---------------------------------------------------
    if blade_fwd and -0.45 < hilt_h < 1.35 and abs(tip_dx) < 1.15:
        return "chudan", 0.9
    # --- 6. diagonal across the upper body ---------------------------------
    if 25 < abs(a) < 80 and abs(tip_dx) > 0.5 and -0.2 < hilt_h <= 1.2:
        return "kasumi", 0.7
    if blade_up and abs(tip_dx) > 0.9:
        return "kasumi", 0.55
    return "none", 0.3


def _wrap(a: float) -> float:
    while a > 180:
        a -= 360
    while a <= -180:
        a += 360
    return a


# ---------------------------------------------------------------------------
def extract_defences(feats: List[FrameFeatures], fps: float,
                     min_event_s: float = 0.6, max_event_s: float = 8.0,
                     active_av: float = 75.0, active_speed: float = 0.9,
                     stable_s: float = 0.30,
                     guards_of_interest: Optional[Sequence[str]] = None,
                     return_windows: bool = False):
    """Find blocking actions inside a long clip.

    The long clip is mostly talking/teaching: the sword is held still and the
    body gestures.  A real block (uke) has a very different signature, and the
    detector uses three independent pieces of evidence:

      1. **motion** - the sword turns fast (angular velocity of the blade) or
         the tip travels a long way, and the *body* is comparatively still
         (so walking around and gesturing do not count),
      2. **arrival** - the motion ends in a guard the classifier recognises,
      3. **hold** - that guard stays stable for ``stable_s`` seconds.

    With ``return_windows`` the function also returns the full guard windows
    (start, end, guard) so the caller can cut whole "guard demonstrations"
    out of the talking footage, not only the impact moments.
    """
    want = set(guards_of_interest or
               ["jodan", "gedan", "hasso", "kasumi", "side_high",
                "side_left", "side_right", "chudan", "waki"])
    n = len(feats)
    if n == 0:
        return ([], []) if return_windows else []
    av = np.array([f.angular_vel for f in feats])
    ts = np.array([f.tip_speed for f in feats])
    bs = np.array([f.body_speed for f in feats])
    conf = np.array([f.sword_conf for f in feats])
    # sword moves but the body does not -> a strike/block, not walking
    sword_active = (av > active_av) | (ts > active_speed)
    body_still = bs < 0.85
    active = (sword_active & body_still & (conf > 0.2))
    # bridge single-frame dropouts (an occluded frame must not split an event)
    active = _close(active, max(1, int(fps * 0.12)))
    active = _dilate(active, max(1, int(fps * 0.08)))

    events: List[DefenceEvent] = []
    windows: List[DefenceEvent] = []
    i = 0
    while i < n:
        if not active[i]:
            i += 1
            continue
        j = i
        while j < n and active[j]:
            j += 1
        # the impact is followed by a hold: look a little past the motion
        k = min(n - 1, j + int(fps * 1.2))
        seg = feats[i:k + 1]
        guard, gconf, held = _dominant_tail_guard(seg, fps, stable_s)
        dur = feats[min(j, n - 1)].t - feats[i].t
        if guard in want and gconf >= 0.5 and dur >= 0.15:
            ev = DefenceEvent(start=max(0, i), end=min(n - 1, k), kind=guard,
                              peak_angle_deg=float(np.max(np.abs(
                                  [f.blade_angle_deg for f in seg]))),
                              peak_angular_vel=float(np.max(av[i:k + 1])),
                              t_start=feats[max(0, i)].t,
                              t_end=feats[min(n - 1, k)].t,
                              confidence=float(gconf),
                              notes=f"guard held {held:.2f}s after the motion")
            events.append(ev)
            _merge_window(windows, ev, fps)
        i = max(j, i + 1)
    events = _dedupe(events, fps)
    windows = _coalesce_windows(_dedupe(windows, fps), feats, fps)
    return (events, windows) if return_windows else events


def _merge_window(windows: List[DefenceEvent], ev: DefenceEvent,
                  fps: float) -> None:
    if windows and ev.start <= windows[-1].end + int(0.3 * fps):
        w = windows[-1]
        w.end = max(w.end, ev.end)
        w.t_end = max(w.t_end, ev.t_end)
        w.peak_angular_vel = max(w.peak_angular_vel, ev.peak_angular_vel)
        if ev.confidence > w.confidence:
            w.kind, w.confidence = ev.kind, ev.confidence
        return None
    windows.append(DefenceEvent(**{**ev.__dict__}))


def _coalesce_windows(windows: List[DefenceEvent], feats: List[FrameFeatures],
                      fps: float) -> List[DefenceEvent]:
    """Grow each event to the full span where its guard is actually held."""
    out = []
    n = len(feats)
    for w in windows:
        s, e = w.start, w.end
        pad = int(0.25 * fps)
        while s > 0 and feats[s - 1].guard == w.kind and (w.start - s) < 6 * fps:
            s -= 1
        while e + 1 < n and feats[e + 1].guard == w.kind and (e - w.end) < 6 * fps:
            e += 1
        w.start, w.end = max(0, s - pad), min(n - 1, e + pad)
        w.t_start, w.t_end = feats[w.start].t, feats[w.end].t
        out.append(w)
    return out


def _dominant_tail_guard(seg: List[FrameFeatures], fps: float, stable_s: float
                         ) -> Tuple[str, float, float]:
    """Guard held at the end of the segment + how long it stayed held."""
    need = max(2, int(fps * stable_s))
    best = ("none", 0.0, 0.0)
    for gl in GUARDS:
        if gl == "none":
            continue
        run = 0
        starts = []
        for k, f in enumerate(seg):
            if f.guard == gl:
                run += 1
                if run == 1:
                    starts.append(k)
            else:
                run = 0
        if run >= need and starts:
            conf = float(np.mean([seg[s].guard_conf for s in starts[:1]]))
            return gl, max(conf, 0.6), run / fps
    # fall back to the most frequent labelled guard in the last 40 % of segment
    tail = seg[int(len(seg) * 0.6):] or seg
    counts: Dict[str, float] = {}
    for f in tail:
        if f.guard != "none":
            counts[f.guard] = counts.get(f.guard, 0.0) + f.guard_conf
    if counts:
        gl = max(counts, key=counts.get)
        return gl, min(0.7, counts[gl] / max(len(tail), 1)), 0.0
    return best


def _close(mask: np.ndarray, k: int) -> np.ndarray:
    if k <= 1:
        return mask
    out = mask.copy()
    run = 0
    for i in range(len(mask)):
        if mask[i]:
            run += 1
        else:
            if 0 < run <= k:
                out[i - run:i] = True
            run = 0
    return out


def _dilate(mask: np.ndarray, k: int) -> np.ndarray:
    if k <= 1:
        return mask
    out = mask.copy()
    for i in np.nonzero(mask)[0]:
        out[max(0, i - k):min(len(mask), i + k + 1)] = True
    return out


def _dedupe(events: List[DefenceEvent], fps: float) -> List[DefenceEvent]:
    events.sort(key=lambda e: e.start)
    out: List[DefenceEvent] = []
    for e in events:
        if out and e.start <= out[-1].end + int(fps * 0.25):
            # merge, keeping the most confident guard label
            prev = out[-1]
            prev.end = max(prev.end, e.end)
            prev.t_end = max(prev.t_end, e.t_end)
            if e.confidence > prev.confidence:
                prev.kind, prev.confidence = e.kind, e.confidence
            prev.peak_angular_vel = max(prev.peak_angular_vel, e.peak_angular_vel)
        else:
            out.append(e)
    return out
