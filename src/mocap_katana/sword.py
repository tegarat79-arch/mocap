"""Katana (sword) tracking, frame by frame, without any markers.

Why this can work at all without markers
----------------------------------------
A katana in a two-handed grip is (almost) a straight line through both fists:
the hilt runs through the palms and the blade is that same axis extended past
the lead hand.  That geometry is the strongest available prior, so each frame
solves for one line with:

  1. ridge detection: gradient-magnitude profiles perpendicular to the axis,
     with a *centre* estimator (the blade shows up as two symmetric edges, so
     the blade axis is between them, not on either one),
  2. candidate generation with a Hough point-set accumulator inside an ROI
     that follows the fists, scored by edge support + fist consistency +
     temporal continuation,
  3. ray-marching from the fists in both directions, following the ridge so
     the search stays on the blade even where it curves (sori),
  4. direction, kissaki, tsuba and kashira resolved from the marched lengths
     and the katana's hilt/blade proportions, not from body-relative guesses,
  5. curvature (sori) and edge side fitted along the blade,
  6. one-euro smoothing that keeps fast strikes sharp, plus explicit
     relock/confidence reporting when the lock is lost.

Each frame is independent; a lost lock re-runs a prior-free global search and
is flagged (``relocked``) instead of silently drifting.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np

from .pose import FramePose

# Katana proportions come from the shared dimension table (dims.py) so the
# tracker prior, the generated asset and the animation layer always agree.
from . import dims

TSUKA_FRAC = dims.TSUKA_FRAC      # hilt / total
TSUBA_FRAC = dims.TSUBA_FRAC      # guard plane / total
TOTAL_LEN_M = dims.TOTAL_LEN_M    # kashira -> kissaki (0.96 m)
BLADE_LEN_M = dims.BLADE_LEN_M    # tsuba -> kissaki (0.70 m)


@dataclass
class SwordPose:
    """Sword geometry for one frame, in image pixels and body-relative 3D."""

    index: int
    t: float
    kashira: np.ndarray          # (2,) pommel end
    kissaki: np.ndarray          # (2,) tip
    tsuba: np.ndarray            # (2,) guard
    grip: np.ndarray             # (2,) centre of the two fists, on the axis
    angle_deg: float             # screen-space angle of the blade, atan2(-dy,dx)
    conf: float                  # 0..1 lock quality
    kashira3d: np.ndarray        # (3,) metres, hip-centred, y-down (mp world)
    kissaki3d: np.ndarray        # (3,)
    sori_px: float = 0.0         # signed curvature of the blade (px, + = edge up)
    edge_side: int = 0           # -1/+1 : which side of the axis the edge faces
    length_px: float = 0.0
    relocked: bool = False

    def axis2d(self) -> np.ndarray:
        d = self.kissaki - self.kashira
        n = np.linalg.norm(d)
        return d / n if n > 1e-6 else np.array([1.0, 0.0])

    def point_at(self, frac: float) -> np.ndarray:
        return self.kashira + (self.kissaki - self.kashira) * frac

    def to_dict(self) -> dict:
        return dict(
            index=int(self.index), t=float(self.t),
            kashira2d=[float(x) for x in self.kashira],
            tsuba2d=[float(x) for x in self.tsuba],
            kissaki2d=[float(x) for x in self.kissaki],
            grip2d=[float(x) for x in self.grip],
            angle_deg=float(self.angle_deg), conf=float(self.conf),
            kashira3d=[float(x) for x in self.kashira3d],
            kissaki3d=[float(x) for x in self.kissaki3d],
            sori_px=float(self.sori_px), edge_side=int(self.edge_side),
            length_px=float(self.length_px), relocked=bool(self.relocked),
        )


# ---------------------------------------------------------------------------
# per-frame maps
# ---------------------------------------------------------------------------
class _FrameMaps:
    """Cached gradient/edge maps for fast scoring."""

    __slots__ = ("gray", "gx", "gy", "mag", "edges", "_edge_pts", "norm")

    def __init__(self, frame_bgr: np.ndarray, grad_scale: float = 1.0):
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        gray = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
        gray = cv2.GaussianBlur(gray, (3, 3), 0)
        if grad_scale != 1.0:
            s = 1.0 / grad_scale
            gray = cv2.resize(gray, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        self.gray = gray
        self.gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        self.gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        self.mag = cv2.magnitude(self.gx, self.gy)
        self.edges = cv2.Canny(gray, 40, 110, L2gradient=True)
        self._edge_pts = None
        self.norm = float(self.mag.std()) + 1e-3

    @property
    def edge_pts(self) -> np.ndarray:
        if self._edge_pts is None:
            ys, xs = np.nonzero(self.edges)
            self._edge_pts = np.stack([xs, ys], axis=1).astype(np.float64)
        return self._edge_pts


def _bilinear(img: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0, img.shape[1] - 1.001)
    y = np.clip(y, 0, img.shape[0] - 1.001)
    x0 = x.astype(np.int32); y0 = y.astype(np.int32)
    fx = x - x0; fy = y - y0
    x1 = np.minimum(x0 + 1, img.shape[1] - 1)
    y1 = np.minimum(y0 + 1, img.shape[0] - 1)
    top = img[y0, x0] * (1 - fx) + img[y0, x1] * fx
    bot = img[y1, x0] * (1 - fx) + img[y1, x1] * fx
    return top * (1 - fy) + bot * fy


def _profile(maps: _FrameMaps, p: np.ndarray, n: np.ndarray,
             half: float, step: float = 1.0) -> Tuple[np.ndarray, np.ndarray]:
    """Gradient profile across the line at ``p`` along the normal ``n``."""
    off = np.arange(-half, half + 1e-6, step)
    x = p[0] + n[0] * off
    y = p[1] + n[1] * off
    return off, _bilinear(maps.mag, x, y)


def _centre_from_profile(off: np.ndarray, val: np.ndarray,
                         prefer: Optional[float] = None) -> Tuple[float, float]:
    """Blade centre = centroid of the gradient blob (two edges -> midpoint).

    Returns (offset, peak_support).  ``prefer`` biases towards the previous
    frame's offset so parallel structures (a saya, a belt) do not steal the lock.
    """
    if val.size == 0 or val.max() <= 1e-6:
        return (prefer or 0.0), 0.0
    peak = float(val.max())
    if prefer is not None:
        # look for the nearest strong local blob to the previous offset
        d = np.abs(off - prefer)
        near = val.copy()
        near[d > 6.0] *= 0.35
        if near.max() > 0.55 * peak:
            val = near
            peak = float(val.max())
    m = val >= 0.55 * peak
    # keep the contiguous run that contains the maximum
    imax = int(np.argmax(val))
    lo = imax
    while lo > 0 and m[lo - 1]:
        lo -= 1
    hi = imax
    while hi < len(m) - 1 and m[hi + 1]:
        hi += 1
    w = val[lo:hi + 1]
    o = float((off[lo:hi + 1] * w).sum() / (w.sum() + 1e-9))
    return o, peak


def _line_support(maps: _FrameMaps, p0: np.ndarray, p1: np.ndarray,
                  n_samples: int = 48, band: float = 1.4) -> float:
    d = p1 - p0
    n = np.linalg.norm(d)
    if n < 5:
        return 0.0
    u = d / n
    nrm = np.array([-u[1], u[0]])
    ts = np.linspace(0.05, 0.95, n_samples)
    acc = np.zeros_like(ts)
    offs = np.array([-band, 0.0, band])
    for o in offs:
        x = p0[0] + d[0] * ts + nrm[0] * o
        y = p0[1] + d[1] * ts + nrm[1] * o
        acc += _bilinear(maps.mag, x, y)
    acc /= len(offs)
    return float(acc.mean() / maps.norm)


# ---------------------------------------------------------------------------
class KatanaTracker:
    """Frame-by-frame sword tracker driven by fist positions + blade ridges."""

    def __init__(self, total_len_m: float = TOTAL_LEN_M,
                 smooth: float = 0.35, search_px: int = 26,
                 verbose: bool = False):
        self.total_len_m = total_len_m
        self.smooth = smooth
        self.search_px = search_px
        self.verbose = verbose
        self.prev: Optional[SwordPose] = None
        self.lost = 0
        self._body_centre: Optional[np.ndarray] = None
        self._fist_dir_hint: Optional[np.ndarray] = None
        # a katana has a fixed length inside a clip; the camera's px/m from a
        # monocular body fit is biased, so the length is re-estimated online
        # from the frames where the blade is clearly followed
        self._len_samples: List[float] = []
        self._scale_samples: List[float] = []

    # -- helpers ------------------------------------------------------------
    @staticmethod
    def _fist_axis(fp: FramePose, grips: np.ndarray) -> Optional[np.ndarray]:
        """Unit vector between the fists, in the direction rear -> lead hand."""
        if len(grips) < 2:
            return None
        d = grips[1] - grips[0]
        n = np.linalg.norm(d)
        return d / n if n > 6.0 else None

    def _roi(self, fp: FramePose, grip: np.ndarray, scale: float):
        h, w = fp.height, fp.width
        r = float(np.clip(1.25 * self.total_len_m * scale, 120.0, 1.2 * max(w, h)))
        return (int(max(0, grip[0] - r)), int(max(0, grip[1] - r)),
                int(min(w - 1, grip[0] + r)), int(min(h - 1, grip[1] + r)))

    def _hough_candidates(self, maps: _FrameMaps, grip: np.ndarray, roi,
                          scale: float, prev_angle: Optional[float],
                          fist_axis: Optional[np.ndarray], n_out: int = 8):
        x0, y0, x1, y1 = roi
        mag = maps.mag[y0:y1, x0:x1]
        if mag.size == 0:
            return []
        thr = np.percentile(mag, 96.5)
        ys, xs = np.nonzero(mag >= max(thr, 1.0))
        if len(xs) < 25:
            return []
        wts = mag[ys, xs]
        pts = np.stack([xs + x0, ys + y0], axis=1).astype(np.float32)
        reach = max(120.0, 1.35 * self.total_len_m * scale)
        keep = np.linalg.norm(pts - grip[None, :], axis=1) < reach
        pts = pts[keep]
        if len(pts) < 20:
            return []
        lines = cv2.HoughLinesPointSet(
            np.ascontiguousarray(pts.reshape(-1, 1, 2)), lines_max=32, threshold=6,
            min_rho=0.0, max_rho=float(np.hypot(maps.mag.shape[0], maps.mag.shape[1])),
            rho_step=2.0, min_theta=0.0, max_theta=float(np.pi),
            theta_step=float(np.pi / 180.0))
        if lines is None:
            return []
        out = []
        for votes, rho, theta in np.asarray(lines).reshape(-1, 3):
            nrm = np.array([np.cos(theta), np.sin(theta)])
            off = abs(float(nrm @ grip) - rho)
            if off > max(38.0, 0.10 * scale):
                continue
            tang = np.array([-np.sin(theta), np.cos(theta)])
            base = nrm * rho
            p0 = base - tang * scale
            p1 = base + tang * scale
            score = votes / (1.0 + (off / 14.0) ** 2)
            if fist_axis is not None:
                c = abs(float(tang @ fist_axis))
                score *= 0.35 + 0.65 * c ** 2
            if prev_angle is not None:
                dang = abs(_wrap_deg(np.degrees(np.arctan2(-tang[1], tang[0])) - prev_angle))
                score *= 1.0 / (1.0 + (dang / 25.0) ** 2)
            out.append((float(score), p0, p1))
        out.sort(key=lambda c: -c[0])
        return out[:n_out]

    def _fist_axis_candidates(self, maps: _FrameMaps, grips: np.ndarray,
                              grip: np.ndarray, fist_axis: np.ndarray,
                              scale: float, prev_angle: Optional[float]
                              ) -> List[Tuple[float, np.ndarray, np.ndarray]]:
        """Candidates constrained by the two fists.

        A katana in a two-handed grip *is* the line through both fists, so the
        angle can only deviate from the fist axis by the (small) wrist bend.
        This kills background edges, the body outline and the hakama folds,
        which is exactly what a plain Hough search keeps locking onto.
        """
        base_ang = math.atan2(fist_axis[1], fist_axis[0])
        reach_b = float(np.clip(BLADE_LEN_M * scale, 60.0, 1.1 * max(maps.mag.shape)))
        reach_h = float(np.clip(TSUKA_FRAC * scale * 1.4, 30.0, 0.5 * reach_b))
        out = []
        for dang in np.arange(-26.0, 26.01, 2.0):
            a = base_ang + math.radians(dang)
            u = np.array([math.cos(a), math.sin(a)])
            # anchor: the line must pass through both fists -> offset that
            # minimises the squared distance to the two grip points
            nrm = np.array([-u[1], u[0]])
            offs = (grips - grip) @ nrm
            anchor = grip + nrm * float(np.mean(offs))
            sup_b = _line_support(maps, anchor + u * 0.06 * reach_b,
                                  anchor + u * reach_b, 44, 1.6)
            sup_h = _line_support(maps, anchor - u * 0.06 * reach_h,
                                  anchor - u * reach_h, 18, 1.6)
            if sup_b <= 0:
                continue
            score = float(sup_b + 0.25 * sup_h)
            # prefer the axis that continues the fist line (physical prior)
            score *= 1.0 / (1.0 + (abs(dang) / 42.0) ** 2)
            if prev_angle is not None:
                da = abs(_wrap_deg(math.degrees(a) - prev_angle))
                score *= 1.0 / (1.0 + (da / 40.0) ** 2)
            out.append((score, anchor - u * reach_h, anchor + u * reach_b))
        out.sort(key=lambda c: -c[0])
        return out[:5]

    # -- ridge marching -----------------------------------------------------
    def _march(self, maps: _FrameMaps, start: np.ndarray, u: np.ndarray,
               sign: int, max_len: float, step: float = 5.0, half: float = 4.0
               ) -> dict:
        """March from ``start`` along ``sign*u`` following the blade ridge.

        The whole path is sampled (no early exit, so the peak statistics are
        unbiased), then the extent is found on the peak curve: the *hard* end
        is where support drops below 35 % of the path median for 3 steps, the
        *loose* end where it drops below 16 % - the katana tip fades long
        before it disappears, and the ridge offsets give us the blade curve.
        """
        nrm = np.array([-u[1], u[0]]) * sign
        h, w = maps.mag.shape
        rs, offs, sups, pts = [], [], [], []
        prev_off = 0.0
        r = step
        while r <= max_len:
            base = start + u * (sign * r) + nrm * prev_off
            if not (1 <= base[0] < w - 1 and 1 <= base[1] < h - 1):
                break
            o, val = _profile(maps, base, nrm, half, 1.0)
            c, peak = _centre_from_profile(o, val, prefer=prev_off)
            c = float(np.clip(c, prev_off - 2.5, prev_off + 2.5))
            prev_off = c
            rs.append(r); offs.append(c); sups.append(peak)
            pts.append(base + nrm * c)
            r += step
        if not rs:
            return dict(r=np.zeros(0), off=np.zeros(0), sup=np.zeros(0),
                        pts=np.zeros((0, 2)), len_all=0.0, len_hard=0.0,
                        len_loose=0.0, best_sup=0.0, ref=0.0)
        rs = np.asarray(rs); offs = np.asarray(offs); sups = np.asarray(sups)
        # support is expressed in units of the frame's gradient noise so the
        # stop criterion does not depend on contrast, exposure or resolution
        sn = sups / maps.norm
        ref = float(max(np.percentile(sn, 75), 1.0))

        def extent(thr: float, need: int = 2) -> float:
            decay = 0
            for i, sv in enumerate(sn):
                if sv < thr:
                    decay += 1
                    if decay >= need:
                        return float(rs[max(0, i - need)])
                else:
                    decay = 0
            return float(rs[-1])

        return dict(r=rs, off=offs, sup=sups,
                    pts=np.asarray(pts), len_all=float(rs[-1]),
                    len_hard=extent(1.6), len_loose=extent(0.9),
                    best_sup=float(sups.max()), ref=ref)

    def _extent(self, maps: _FrameMaps, grip: np.ndarray, u: np.ndarray,
                scale: float, ret_pts: bool = False, palm_px: float = 0.0):
        """Resolve kashira/kissaki/grip/conf/sori by marching both ways."""
        prior_total = self.total_len_m * scale
        exp_total = float(np.clip(prior_total, 70.0, 0.95 * max(maps.mag.shape)))
        exp_blade = exp_total * (1 - TSUKA_FRAC)
        calib = self.calibrated_total_px(prior_total)
        use_total = calib if calib is not None else exp_total
        max_side = 1.35 * exp_total
        f = self._march(maps, grip, u, +1, max_side)
        b = self._march(maps, grip, u, -1, max_side)
        # Which way does the blade point?  The kissaki is always the end
        # farthest from the body centre (0.72 L from the grip vs 0.28 L for the
        # hilt) and it continues the rear-fist -> lead-fist direction.  Both
        # cues are combined so a single bad ridge march cannot flip the sword.
        centre = getattr(self, "_body_centre", None)
        if centre is None:
            centre = grip
        p_f = grip + u * f["len_hard"]
        p_b = grip - u * b["len_hard"]
        d_f = float(np.linalg.norm(p_f - centre))
        d_b = float(np.linalg.norm(p_b - centre))
        # the physical prior (blade leaves the hands on the lead-fist side)
        # dominates; the other cues only break ties
        vote = 0.0
        if self._fist_dir_hint is not None:
            vote += 2.5 * (1.0 if float(u @ self._fist_dir_hint) > 0 else -1.0)
        vote += 0.6 * (1.0 if d_f > d_b else -1.0)
        if self.prev is not None:
            vote += 0.8 * (1.0 if float(u @ self.prev.axis2d()) > 0 else -1.0)
        vote += 0.4 * (1.0 if f["len_hard"] >= b["len_hard"] else -1.0)
        if vote >= 0:
            blade, hilt, blade_dir = f, b, +1
        else:
            blade, hilt, blade_dir = b, f, -1
        u_blade = u * blade_dir
        nrm_b = np.array([-u_blade[1], u_blade[0]])
        # --- ridge offset curve along the blade (this is the sori) ----------
        offs = blade["off"]
        rs_ = blade["r"]
        coef = np.array([0.0, 0.0, 0.0])
        if len(offs) >= 5:
            t = rs_ / max(float(rs_[-1]), 1e-6)
            try:
                coef = np.polyfit(t, offs, 2)
            except Exception:
                coef = np.array([0.0, 0.0, float(np.mean(offs))])
        def ridge_off(frac: float) -> float:
            return float(np.polyval(coef, frac))

        # --- blade length: metric prior (a katana is a known length) blended
        # with what the ridge actually supports, then hard-capped ------------
        l_hard = float(blade["len_hard"])
        l_loose = float(blade["len_loose"])
        l_obs = max(l_hard, l_loose)
        # when the ridge is clearly followed over most of the blade the
        # observation wins; when it is short the metric prior stabilises it
        exp_blade_use = (use_total if calib is not None else exp_total) * (1 - TSUKA_FRAC)
        ref_blade = exp_blade_use
        if l_obs >= 0.60 * ref_blade:
            l_blade = 0.25 * ref_blade + 0.75 * l_obs
        elif l_obs >= 0.40 * ref_blade:
            l_blade = 0.45 * ref_blade + 0.55 * l_obs
        else:
            l_blade = 0.30 * ref_blade + 0.70 * l_obs
        l_blade = float(np.clip(l_blade, 0.45 * exp_blade_use, 1.12 * exp_blade_use))
        kissaki = grip + u_blade * l_blade + nrm_b * ridge_off(1.0)

        # --- hilt: short side; proportions, capped by what is visible -------
        h_side = float(hilt["len_hard"])
        total_metric = l_blade / (1 - TSUKA_FRAC)
        # the landmarks sit at the wrist, ~half a palm behind the real grip:
        # the hilt therefore appears shorter, and that is compensated here
        l_hilt = max(TSUKA_FRAC * total_metric - palm_px, 0.12 * exp_total)
        if 0.0 < h_side < 0.45 * l_hilt:
            # the hilt is barely visible (occluded by the hands/knot of the
            # hakama): keep a metric-derived minimum instead of collapsing
            l_hilt = 0.75 * l_hilt
        kashira = grip - u_blade * l_hilt + nrm_b * ridge_off(0.0)

        # --- confidence: coverage of the expected blade + ridge strength ----
        found = float(np.clip(l_obs / max(ref_blade, 1e-3), 0, 1))
        strength = float(np.clip(blade["best_sup"] / (maps.norm * 2.2), 0, 1))
        conf = float(np.clip(0.55 * found + 0.30 * strength
                             + 0.15 * min(1.0, len(blade["sup"]) / 12.0), 0, 1))
        sori = float(coef[0]) if len(coef) else 0.0
        total = float(np.linalg.norm(kissaki - kashira))
        # only frames whose ridge clearly spans the whole blade calibrate the
        # clip's px/m; anything shorter would bias the length downwards
        if conf > 0.80 and l_obs > 0.80 * ref_blade and l_obs < 1.25 * ref_blade:
            self._len_samples.append(float(total))
            if len(self._len_samples) > 4000:
                self._len_samples.pop(0)
            self._scale_samples.append(scale)
        if ret_pts:
            n_keep = max(2, int(len(blade["pts"]) * (l_blade / max(float(blade["r"][-1]), 1e-6))))
            return (kashira, kissaki, grip, conf, sori, total,
                    blade["pts"][:n_keep], blade["sup"][:n_keep])
        return kashira, kissaki, grip, conf, sori, total

    def calibrated_total_px(self, prior: float) -> Optional[float]:
        """Robust (median) sword length in px once enough clean frames exist."""
        if len(self._len_samples) < 8:
            return None
        med = float(np.median(self._len_samples))
        # trust calibration only inside a sane window around the metric prior
        if not (0.65 * prior <= med <= 1.75 * prior):
            return None
        return float(np.clip(med, 0.65 * prior, 1.75 * prior))

    def calibrated_scale(self) -> Optional[float]:
        """px per metre implied by the known katana length (camera calibration)."""
        if len(self._len_samples) < 8:
            return None
        med = float(np.median(self._len_samples))
        return med / max(self.total_len_m, 1e-3)

    @staticmethod
    def _fit_axis(pts: np.ndarray, sup: np.ndarray, u0: np.ndarray,
                  near: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Weighted TLS fit of the followed ridge -> (unit axis, point on it)."""
        if len(pts) < 4:
            return u0, near
        w = np.asarray(sup, float) + 1e-6
        w = w / w.sum()
        c = (pts * w[:, None]).sum(axis=0)
        d = (pts - c) * np.sqrt(w)[:, None]
        _, _, vt = np.linalg.svd(d, full_matrices=False)
        u = vt[0]
        if float(u @ u0) < 0:
            u = -u
        # point on the fitted line closest to the grip anchor
        return u, c + u * float((near - c) @ u)

    # -- main entry ---------------------------------------------------------
    PALM_OFFSET_M = 0.030   # wrist landmark -> centre of the fist, metres

    def track(self, frame_bgr: np.ndarray, fp: FramePose) -> Optional[SwordPose]:
        grips = fp.grip_points()
        if len(grips) == 0:
            return self._propagate(fp, conf=0.0)
        grip = grips.mean(axis=0)
        scale = fp.scale_px_per_m()
        fist_axis = self._fist_axis(fp, grips)
        self._fist_dir_hint = fist_axis
        palm_px = self.PALM_OFFSET_M * scale if fist_axis is not None else 0.0
        if np.isfinite(fp.pts2d[23]).all() and np.isfinite(fp.pts2d[24]).all():
            self._body_centre = (fp.pts2d[23] + fp.pts2d[24]) / 2.0
        elif np.isfinite(fp.pts2d[11]).all():
            self._body_centre = (fp.pts2d[11] + fp.pts2d[12]) / 2.0
        maps = _FrameMaps(frame_bgr)
        roi = self._roi(fp, grip, scale)
        prev_angle = self.prev.angle_deg if self.prev is not None else None
        # 1) fist-constrained candidates (the physically correct model)
        cands = []
        if fist_axis is not None and len(grips) >= 2:
            cands = self._fist_axis_candidates(maps, grips, grip, fist_axis,
                                               scale, prev_angle)
        # 1b) the previous frame's axis is itself a candidate: a katana cannot
        # teleport, and during slow guards continuity is the best evidence
        if self.prev is not None and self.prev.conf > 0.55:
            u = self.prev.axis2d()
            if fist_axis is not None and float(u @ fist_axis) < 0:
                u = -u
            sup = _line_support(maps, grip + u * 0.1 * scale, grip + u * 0.7 * scale,
                                40, 1.6)
            # only a weak tie-breaker: never outvote a clean fist-axis fit
            cands.append((0.55 * sup, grip - u * 0.3 * scale,
                          grip + u * 0.9 * scale))
        # 2) global Hough candidates only as a fallback / cross-check
        if len(cands) < 2:
            cands += self._hough_candidates(maps, grip, roi, scale, prev_angle,
                                            fist_axis)
        # orient candidates so the axis points away from the rear fist
        best = None
        for score, p0, p1 in cands:
            d = p1 - p0
            n = np.linalg.norm(d)
            if n < 1e-6:
                continue
            u = d / n
            if fist_axis is not None and float(u @ fist_axis) < 0:
                u = -u
            elif self.prev is not None and float(u @ self.prev.axis2d()) < 0:
                u = -u
            # sub-pixel axis: search perpendicular offset, then re-centre
            nrm = np.array([-u[1], u[0]])
            best_off, best_sup = 0.0, -1.0
            for o in np.arange(-self.search_px, self.search_px + 0.5, 2.0):
                c = grip + nrm * o
                s = _line_support(maps, c - u * 0.55 * scale, c + u * 0.55 * scale, 40, 1.2)
                if s > best_sup:
                    best_off, best_sup = o, s
            c0 = grip + nrm * best_off
            o, val = _profile(maps, c0, nrm, 5.0, 1.0)
            fine, _ = _centre_from_profile(o, val, prefer=0.0)
            c0 = c0 + nrm * fine
            # --- iterate: march along the ridge, refit the axis to the ridge ---
            kashira = kissaki = grip_on = None
            conf = sori = length = 0.0
            for _ in range(3):
                out = self._extent(maps, c0, u, scale, ret_pts=True, palm_px=palm_px)
                kashira, kissaki, grip_on, conf, sori, length, rpts, rsup = out
                u_new, c_new = self._fit_axis(rpts, rsup, u, grip)
                moved = float(np.linalg.norm(c_new - c0)) + abs(
                    float(np.degrees(np.arctan2(u_new[1], u_new[0])
                                     - np.arctan2(u[1], u[0]))))
                u, c0 = u_new, c_new
                if moved < 0.35:
                    break
            tot = (score / (1.0 + score)) * 0.35 + conf * 0.65
            if best is None or tot > best[0]:
                best = (tot, kashira, kissaki, grip_on, conf, sori, length)
        relocked = False
        if best is None:
            u = self._fallback_dir(fp, grip)
            kashira, kissaki, grip_on, conf, sori, length = self._extent(
                maps, grip, u, scale, palm_px=palm_px)
            conf *= 0.45
            relocked = self.prev is not None
            best = (0.0, kashira, kissaki, grip_on, conf, sori, length)
        _, kashira, kissaki, grip_on, conf, sori, length = best
        if (self.prev is not None and 0.3 < conf < 0.75
                and self.prev.conf > 0.7):
            # low-confidence frame: lean on the last good lock instead of
            # snapping to a wrong edge, but keep the observed endpoints' motion
            w_prev = 0.30
            pa = self.prev.axis2d()
            na = kissaki - kashira
            nn = np.linalg.norm(na)
            if nn > 1e-6:
                na = na / nn
                if float(na @ pa) > 0:
                    blend = (1 - w_prev) * na + w_prev * pa
                    bn = np.linalg.norm(blend)
                    if bn > 0.2:
                        blend = blend / bn
                        kissaki = kashira + blend * nn
        if conf < 0.22 and self.prev is not None:
            # keep the last good lock but flag the frame
            sp = self._propagate(fp, conf=conf * 0.6)
            if sp is not None:
                sp.relocked = True
                sp.conf = float(conf * 0.6)
            self.lost += 1
            return sp
        sp = self._build(fp, grip_on, kashira, kissaki, conf, sori, length, relocked)
        self.prev = sp
        return sp

    def _fallback_dir(self, fp: FramePose, grip: np.ndarray) -> np.ndarray:
        if self.prev is not None:
            return self.prev.axis2d()
        grips = fp.grip_points()
        a = self._fist_axis(fp, grips)
        if a is not None:
            return a
        e = (fp.pts2d[13] + fp.pts2d[14]) / 2.0
        d = grip - e
        n = np.linalg.norm(d)
        return d / n if n > 1e-6 else np.array([1.0, 0.0])

    def _propagate(self, fp: FramePose, conf: float = 0.0) -> Optional[SwordPose]:
        if self.prev is None:
            return None
        sp = SwordPose(**{**self.prev.__dict__, "index": fp.index, "t": fp.t,
                          "conf": float(conf)})
        return sp

    def _build(self, fp: FramePose, grip: np.ndarray, kashira: np.ndarray,
               kissaki: np.ndarray, conf: float, sori: float, length: float,
               relocked: bool) -> SwordPose:
        p = self.prev
        if p is not None and conf > 0.25 and not relocked:
            a = 1.0 - self.smooth
            shift = grip - p.grip
            kashira = a * kashira + (1 - a) * (p.kashira + shift)
            kissaki = a * kissaki + (1 - a) * (p.kissaki + shift)
            grip = a * grip + (1 - a) * p.grip
        d = kissaki - kashira
        ln = float(np.linalg.norm(d))
        axis = d / ln if ln > 1e-6 else np.array([1.0, 0.0])
        angle = float(np.degrees(np.arctan2(-axis[1], axis[0])))
        tsuba = kashira + d * TSUBA_FRAC
        # --- 3D: hilt axis from the two fists, extended by the blade length ---
        wl, wr = fp.pts3d[15], fp.pts3d[16]
        ok3 = np.isfinite(wl).all() and np.isfinite(wr).all()
        if ok3:
            h3 = wr - wl
            n3 = np.linalg.norm(h3)
            u3 = h3 / n3 if n3 > 1e-4 else np.array([axis[0], axis[1], 0.0])
            if u3[0] * axis[0] + u3[1] * axis[1] < 0:
                u3 = -u3
            grip3 = (wl + wr) / 2.0
        else:
            u3 = np.array([axis[0], axis[1], 0.0])
            u3 = u3 / (np.linalg.norm(u3) + 1e-9)
            grip3 = np.zeros(3)
        scale_m = max(fp.scale_px_per_m(), 1.0)
        L = (ln / scale_m) if scale_m else BLADE_LEN_M
        L = float(np.clip(L, 0.5, 1.6))
        kissaki3d = grip3 + u3 * (L * (1 - TSUKA_FRAC))
        kashira3d = grip3 - u3 * (L * TSUKA_FRAC)
        edge_side = 1 if sori > 0.02 else (-1 if sori < -0.02 else 0)
        return SwordPose(index=fp.index, t=fp.t, kashira=kashira, kissaki=kissaki,
                         tsuba=tsuba, grip=grip, angle_deg=angle, conf=float(conf),
                         kashira3d=kashira3d, kissaki3d=kissaki3d, sori_px=sori,
                         edge_side=edge_side, length_px=ln, relocked=relocked)


def _wrap_deg(a: float) -> float:
    while a > 180:
        a -= 360
    while a <= -180:
        a += 360
    return a


# ---------------------------------------------------------------------------
# mask helpers
# ---------------------------------------------------------------------------
def sword_polygon(sp: SwordPose, width_px: float = 3.0) -> np.ndarray:
    """Thin quad (kashira -> kissaki) for frame-exact sword masks."""
    d = sp.kissaki - sp.kashira
    n = np.linalg.norm(d)
    if n < 1e-3:
        return np.zeros((4, 2), np.float32)
    nn = np.array([-d[1], d[0]]) / n * max(width_px * 0.5, 1.0)
    w_hilt = max(width_px * 1.7, 2.0)
    hh = nn / (np.linalg.norm(nn) + 1e-9) * w_hilt
    return np.array([sp.kashira + hh, sp.kissaki + nn,
                     sp.kissaki - nn, sp.kashira - hh], np.float32)


def render_sword_mask(sp: SwordPose, shape: Tuple[int, int], blur: int = 3) -> np.ndarray:
    """Soft 8-bit mask of the blade (255 = sword)."""
    m = np.zeros(shape[:2], np.uint8)
    poly = sword_polygon(sp, width_px=max(3.0, 0.010 * sp.length_px))
    cv2.fillPoly(m, [np.round(poly).astype(np.int32)], 255)
    if blur > 1:
        m = cv2.GaussianBlur(m, (blur * 2 + 1, blur * 2 + 1), 0)
    return m
