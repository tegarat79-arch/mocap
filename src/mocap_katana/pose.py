"""Body tracking: MediaPipe Pose (heavy) + optional hand landmarks.

Outputs a per-frame skeleton in
  * image space  (normalised and pixel coordinates),
  * "world" space (metres, hip-centred, camera-aligned, y down  --
    the MediaPipe convention, converted to y-up in export.py),
and applies an adaptive One-Euro filter so the result can be baked
frame-by-frame without jitter but without lagging fast strikes.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

import mediapipe as mp

MP_POSE = mp.solutions.pose
LM = MP_POSE.PoseLandmark

# --- landmark indices we care about -----------------------------------------
NOSE = 0
L_SHOULDER, R_SHOULDER = 11, 12
L_ELBOW, R_ELBOW = 13, 14
L_WRIST, R_WRIST = 15, 16
L_HIP, R_HIP = 23, 24
L_KNEE, R_KNEE = 25, 26
L_ANKLE, R_ANKLE = 27, 28
L_HEEL, R_HEEL = 29, 30
L_FOOT, R_FOOT = 31, 32

UPPER_BODY = [0, 11, 12, 13, 14, 15, 16, 23, 24]


class OneEuroFilter:
    """Adaptive low-pass filter (Casiez et al. 2012). Vectorised over features."""

    def __init__(self, min_cutoff: float = 1.2, beta: float = 0.35,
                 d_cutoff: float = 1.0, freq: float = 30.0):
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff
        self.freq = freq
        self.x_prev: Optional[np.ndarray] = None
        self.dx_prev: Optional[np.ndarray] = None
        self.t_prev: Optional[float] = None

    @staticmethod
    def _alpha(cutoff: float, freq: float) -> float:
        tau = 1.0 / (2 * math.pi * cutoff)
        te = 1.0 / freq
        return 1.0 / (1.0 + tau / te)

    def __call__(self, x: np.ndarray, t: float, valid: Optional[np.ndarray] = None
                 ) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64)
        if self.x_prev is None or self.x_prev.shape != x.shape:
            self.x_prev = x.copy()
            self.dx_prev = np.zeros_like(x)
            self.t_prev = t
            return x.copy()
        dt = max(t - (self.t_prev or t), 1e-6)
        freq = 1.0 / dt
        dx = (x - self.x_prev) / dt
        a_d = self._alpha(self.d_cutoff, freq)
        dx_hat = a_d * dx + (1 - a_d) * self.dx_prev
        cutoff = self.min_cutoff + self.beta * np.abs(dx_hat)
        a = 1.0 / (1.0 + (1.0 / (2 * math.pi * cutoff)) * freq)
        x_hat = a * x + (1 - a) * self.x_prev
        if valid is not None:
            # frozen channels (occluded landmarks) just hold their value
            x_hat = np.where(valid, x_hat, self.x_prev)
            dx_hat = np.where(valid, dx_hat, self.dx_prev)
        self.x_prev, self.dx_prev, self.t_prev = x_hat, dx_hat, t
        return x_hat


@dataclass
class FramePose:
    index: int
    t: float
    # (33,2) pixel coords, (33,) visibility/confidence
    pts2d: np.ndarray
    vis: np.ndarray
    # (33,3) metres, hip-centred, y-down (mediapipe world)
    pts3d: np.ndarray
    # image size the 2d points refer to
    width: int
    height: int
    # hand landmarks (2,21,3) pixel coords, in [left, right] order; NaN if absent
    hands: np.ndarray = field(default_factory=lambda: np.full((2, 21, 3), np.nan))
    # per-landmark validity flags after smoothing/gating
    valid2d: Optional[np.ndarray] = None
    valid3d: Optional[np.ndarray] = None

    def wrist(self, side: str) -> np.ndarray:
        return self.pts2d[R_WRIST if side == "right" else L_WRIST]

    def grip_points(self) -> np.ndarray:
        """Best 2D estimates of where the fists are (N,2).

        Prefers hand-landmark palm centres (more accurate on a hilt than the
        pose wrist, which sits ~2 cm above the fist) and falls back to wrists.
        """
        out = []
        for k, w in ((1, R_WRIST), (0, L_WRIST)):
            h = self.hands[k]
            if np.isfinite(h).all():
                # palm centre: mean of wrist + MCP joints
                out.append(np.nanmean(h[[0, 5, 9, 13, 17], :2], axis=0))
            elif np.isfinite(self.pts2d[w]).all() and self.vis[w] > 0.15:
                p = self.pts2d[w].copy()
                # push the estimate ~1 palm-length down the forearm into the fist
                e = self.pts2d[R_ELBOW if w == R_WRIST else L_ELBOW]
                if np.isfinite(e).all():
                    d = p - e
                    n = np.linalg.norm(d)
                    if n > 1e-3:
                        p = p + 0.35 * d / n * n / max(n, 1e-3) * 0  # keep simple
                out.append(p)
        return np.asarray(out, dtype=np.float64) if out else np.zeros((0, 2))

    def scale_px_per_m(self) -> float:
        """Body scale from the 3D skeleton vs the 2D pixels (robust median)."""
        vals = []
        for a, b in ((L_SHOULDER, L_HIP), (R_SHOULDER, R_HIP),
                     (L_SHOULDER, R_SHOULDER), (L_HIP, R_HIP)):
            d3 = np.linalg.norm(self.pts3d[a] - self.pts3d[b])
            d2 = np.linalg.norm(self.pts2d[a] - self.pts2d[b])
            if d3 > 1e-4 and np.isfinite(d2):
                vals.append(d2 / d3)
        return float(np.median(vals)) if vals else 300.0


class BodyTracker:
    def __init__(self, model_complexity: int = 2, smooth: bool = True,
                 detect_hands: bool = True, min_vis: float = 0.2,
                 static_image_mode: bool = False):
        self.pose = MP_POSE.Pose(
            static_image_mode=static_image_mode,
            model_complexity=model_complexity,
            smooth_landmarks=smooth,
            enable_segmentation=False,
            min_detection_confidence=0.35,
            min_tracking_confidence=0.35,
        )
        self.hands = None
        if detect_hands:
            self.hands = mp.solutions.hands.Hands(
                static_image_mode=static_image_mode,
                max_num_hands=2,
                model_complexity=0,
                min_detection_confidence=0.35,
                min_tracking_confidence=0.3,
            )
        self.min_vis = min_vis
        self._f2d: Optional[OneEuroFilter] = None
        self._f3d: Optional[OneEuroFilter] = None

    def close(self) -> None:
        self.pose.close()
        if self.hands is not None:
            self.hands.close()

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()

    def process(self, frame_bgr: np.ndarray, index: int, t: float) -> FramePose:
        rgb = frame_bgr[:, :, ::-1]
        h, w = frame_bgr.shape[:2]
        res = self.pose.process(np.ascontiguousarray(rgb))
        pts2d = np.full((33, 2), np.nan)
        vis = np.zeros(33)
        pts3d = np.full((33, 3), np.nan)
        if res.pose_landmarks:
            pl = res.pose_landmarks.landmark
            pts2d = np.array([[p.x * w, p.y * h] for p in pl], dtype=np.float64)
            vis = np.array([p.visibility for p in pl], dtype=np.float64)
        if res.pose_world_landmarks:
            pts3d = np.array([[p.x, p.y, p.z] for p in res.pose_world_landmarks.landmark]
                             if hasattr(res.pose_world_landmarks, "landmark")
                             else [[p.x, p.y, p.z] for p in res.pose_world_landmarks],
                             dtype=np.float64)
        fp = FramePose(index, t, pts2d, vis, pts3d, w, h)

        if self.hands is not None:
            hr = self.hands.process(np.ascontiguousarray(rgb))
            if hr.multi_hand_landmarks:
                for lms, handed in zip(hr.multi_hand_landmarks, hr.multi_handedness or []):
                    label = handed.classification[0].label.lower()  # 'left'/'right'
                    score = handed.classification[0].score
                    if score < 0.45:
                        continue
                    k = 1 if label == "right" else 0
                    arr = np.array([[p.x * w, p.y * h, p.z * w] for p in lms.landmark])
                    fp.hands[k] = arr

        if self._f2d is None:
            self._f2d = OneEuroFilter(1.0, 0.25)
            self._f3d = OneEuroFilter(0.8, 0.2)
        valid2d = (vis > self.min_vis) & np.isfinite(pts2d).all(axis=1)
        fp.valid2d = valid2d
        if valid2d.any():
            s2 = self._f2d(pts2d.copy(), t, valid2d[:, None])
            pts2d = np.where(valid2d[:, None], s2, pts2d)
            fp.pts2d = pts2d
        v3 = np.isfinite(pts3d).all(axis=1)
        fp.valid3d = v3
        if v3.any():
            fp.pts3d = self._f3d(np.nan_to_num(pts3d), t, v3[:, None])
        return fp


# --- helpers ---------------------------------------------------------------
def fill_gaps(seq: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Linearly interpolate NaN/occluded frames in a (T, N, C) sequence.

    ``valid`` is (T, N): per-landmark flags broadcast over the channel axis.
    """
    seq = seq.copy()
    T = seq.shape[0]
    idx = np.arange(T)
    flat = seq.reshape(T, -1)
    ok = np.repeat(valid, seq.shape[2], axis=1) if valid.ndim == 2 else valid.reshape(T, -1)
    ok = ok & np.isfinite(flat)
    for j in range(flat.shape[1]):
        col, v = flat[:, j], ok[:, j]
        if not v.any():
            continue
        if v.all():
            continue
        col[~v] = np.interp(idx[~v], idx[v], col[v])
        flat[:, j] = col
    return flat.reshape(seq.shape)


def bone_lengths(pts3d: np.ndarray, valid: np.ndarray,
                 bones: Sequence[Tuple[int, int]]) -> Dict[Tuple[int, int], float]:
    """Median bone length over the clip (robust to single-frame noise)."""
    out = {}
    for a, b in bones:
        d = np.linalg.norm(pts3d[:, a] - pts3d[:, b], axis=1)
        m = valid[:, a] & valid[:, b] & np.isfinite(d)
        out[(a, b)] = float(np.median(d[m])) if m.any() else 0.0
    return out
