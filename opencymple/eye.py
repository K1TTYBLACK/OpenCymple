"""Eye pipeline: stored ROI quad -> 96x96 crop -> model2 landmarks + 3 expression channels.

Runtime path (cympleface.dll sub_18003f390):
  1. ROI quad for this eye from calibration (sub_18003fb60). Valid -> perspective warp to
     96x96 (sub_1800412a0); otherwise resize the whole frame to 96x96, INTER_CUBIC.
  2. Right eye (index 1): horizontal flip of the crop, so the model always sees a left eye.
  3. model2 -> landmark_output[16] (8 points, 0..1 in the crop), blendshape_output[3].
  4. Right eye: un-mirror (sub_1800409d0): x -> 1 - x for all points, swap pairs (0,1),
     (2,3), (4,5). pt6 / pt7 are single points and are not swapped.

The ROI model (model0) does not run per frame. It runs only for ROI calibration
(sub_180032370, "ROI calibration saved and will be reused at runtime"), see calibrate_roi().
"""
import math
import time
from dataclasses import dataclass

import cv2
import numpy as np

from . import imgproc

LEFT, RIGHT = 0, 1
EYE_NAMES = ("left", "right")
LANDMARK_SWAPS = ((0, 1), (2, 3), (4, 5))
ROI_SWAPS = ((0, 2), (1, 3))


@dataclass
class EyeObservation:
    eye: int
    landmarks: np.ndarray        # (8, 2) float32, image-ordered, normalized in the 96x96 crop
    expression: np.ndarray       # (3,) raw model output: widen, brow_down, brow_in_raise [labels inferred]
    crop: np.ndarray             # 96x96 uint8 crop as seen before the mirror flip
    roi_used: bool
    t: float                     # time.monotonic() of the source frame
    seq: int = -1
    infer_ms: float = 0.0
    pupil_found: bool = True


def is_pupil_found(lm, eye, crop=None):
    """True when pt6 lies inside valid eyelid bounds and (when crop is given) is not occluded."""
    if lm is None or len(lm) < 8:
        return False
    px, py = float(lm[6][0]), float(lm[6][1])
    if not (math.isfinite(px) and math.isfinite(py)) or not (0.0 <= px <= 1.0 and 0.0 <= py <= 1.0):
        return False
    x0, y0 = float(lm[0][0]), float(lm[0][1])
    x1, y1 = float(lm[1][0]), float(lm[1][1])
    if not (math.isfinite(x0) and math.isfinite(y0) and math.isfinite(x1) and math.isfinite(y1)):
        return False
    if max(abs(x0 - x1), abs(y0 - y1)) <= 0.01:
        return False
    if px < min(x0, x1) - 0.02 or px > max(x0, x1) + 0.02:
        return False
    if eye == RIGHT:
        uo, ui, lo, li = float(lm[2][1]), float(lm[3][1]), float(lm[4][1]), float(lm[5][1])
        outer_x, inner_x = x0, x1
    else:
        uo, ui, lo, li = float(lm[3][1]), float(lm[2][1]), float(lm[5][1]), float(lm[4][1])
        outer_x, inner_x = x1, x0
    if not (math.isfinite(uo) and math.isfinite(ui) and math.isfinite(lo) and math.isfinite(li)):
        return False
    if lo <= uo or li <= ui:
        return False
    span_x = inner_x - outer_x
    t = min(max((px - outer_x) / span_x, 0.0), 1.0) if abs(span_x) > 1e-5 else 0.5
    uy = uo * (1.0 - t) + ui * t
    ly = lo * (1.0 - t) + li * t
    if py < uy - 0.005 or py > ly + 0.005:
        return False
    open_ratio = (ly - uy) / max(math.hypot(x1 - x0, y1 - y0), 1e-5)
    if open_ratio < 0.12:
        return False
    if crop is not None and crop.size:
        h, w = crop.shape[:2]
        med = float(np.median(crop))
        if med < 30.0:
            return False
        if open_ratio < 0.20:
            cx = min(max(int(round(px * (w - 1))), 0), w - 1)
            cy = min(max(int(round(py * (h - 1))), 0), h - 1)
            rad = max(2, round(5 * min(h, w) / 96))
            patch = crop[max(0, cy - rad):min(h, cy + rad + 1), max(0, cx - rad):min(w, cx + rad + 1)]
            if float(patch.min()) > 0.55 * med:
                return False
    return True


def unmirror_points(pts, swaps):
    out = np.array(pts, np.float32, copy=True)
    out[:, 0] = 1.0 - out[:, 0]
    for a, b in swaps:
        out[[a, b]] = out[[b, a]]
    return out


def neutral_rescale(x, neutral):
    """Expression channel relative to its captured neutral (sub_1800cf960):
    clamp((clamp(x, 0, 1) - n) / (1 - n), 0, 1)."""
    x = min(max(float(x), 0.0), 1.0)
    d = 1.0 - neutral
    if not np.isfinite(x) or d <= 1e-6:
        return 0.0
    return min(max((x - neutral) / d, 0.0), 1.0)


class EyeTracker:
    def __init__(self, landmark_model, eye, roi_quad=None):
        self.model = landmark_model
        self.eye = eye
        self.set_roi(roi_quad)

    def set_roi(self, quad):
        self.roi_quad = np.asarray(quad, np.float32) if imgproc.quad_valid(quad) else None

    def crop(self, frame):
        if self.roi_quad is not None:
            return imgproc.warp_quad(frame, self.roi_quad), True
        return imgproc.resize_eye_fallback(frame), False

    def process(self, frame, t=None, seq=-1):
        crop, roi_used = self.crop(frame)
        model_in = cv2.flip(crop, 1) if self.eye == RIGHT else crop
        t0 = time.perf_counter()
        out = self.model.run(imgproc.to_tensor(model_in, imgproc.CROP))
        infer_ms = (time.perf_counter() - t0) * 1000.0
        lm = np.asarray(out["landmark_output"], np.float32).reshape(8, 2)
        expr = np.asarray(out["blendshape_output"], np.float32).reshape(-1)[:3]
        if self.eye == RIGHT:
            lm = unmirror_points(lm, LANDMARK_SWAPS)
        found = is_pupil_found(lm, self.eye, crop)
        return EyeObservation(self.eye, lm, expr, crop, roi_used,
                              time.monotonic() if t is None else t, seq, infer_ms, found)


def calibrate_roi(roi_model, frame, eye):
    """One-shot ROI calibration on a raw frame (sub_180032370 -> sub_18004cfe0).
    Right eye: flip the frame, run model0 at 64x64, then un-mirror (x -> 1 - x, swap P0<->P2,
    P1<->P3). Returns a validated 4x2 quad or None."""
    src = cv2.flip(frame, 1) if eye == RIGHT else frame
    out = roi_model.run(imgproc.to_tensor(src, 64))
    quad = imgproc.points_from_output(next(iter(out.values())))
    if eye == RIGHT:
        quad = unmirror_points(quad, ROI_SWAPS)
    return quad if imgproc.quad_valid(quad) else None


def landmark_sanity(obs):
    """Cheap plausibility checks used by tests and the status line (not part of the original)."""
    lm = obs.landmarks
    upper_y = (lm[2, 1] + lm[3, 1]) / 2
    lower_y = (lm[4, 1] + lm[5, 1]) / 2
    return {
        "corner_span": float(np.hypot(*(lm[1] - lm[0]))),
        "lids_ordered": bool(lower_y > upper_y),
        "in_crop": bool(np.all((lm > -0.1) & (lm < 1.1))),
    }
