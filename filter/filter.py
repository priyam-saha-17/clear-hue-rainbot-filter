"""Clear Hue RAINBOT filter (v5): spoiled-well detector, plastic-referenced light correction, learned tone correction,
lightness-weighted colour compression. See README.md."""
import os
import cv2
import numpy as np
import onnxruntime
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
MODELS = os.path.join(HERE, "models")
sys.path.insert(0, HERE)
from wellfeat import features, WELLS  # noqa: E402

_opts = onnxruntime.SessionOptions()
_opts.intra_op_num_threads = 2
_flagger = onnxruntime.InferenceSession(os.path.join(MODELS, "flags.onnx"), _opts, providers=["CPUExecutionProvider"])
FLAG_T = 0.5


def plastic_now(image, wells):
    spots = []
    for row, below in zip("ABC", "BCD"):
        for col in range(1, 6):
            x, y = np.mean([wells[r + str(c)] for r in (row, below) for c in (col, col + 1)], axis=0).astype(int)
            spots.append(image[y - 3:y + 4, x - 3:x + 4].reshape(-1, 3))
    return np.median(np.concatenate(spots), axis=0)


def find_flags(image, info):
    gain = np.array(info["plastic"]) / np.maximum(plastic_now(image, info["wells"]), 1)
    F = features(image, info["wells"], info["radius"], gain)
    p = _flagger.run(None, {_flagger.get_inputs()[0].name: F.astype(np.float32)})[1][:, 1]
    return [w for w, q in zip(WELLS, p) if q > FLAG_T]


def plastic_points(wells):
    """Points on bare plastic: the 15 gaps between four wells and the midpoints between neighbouring wells."""
    pts = []
    for row, below in zip("ABC", "BCD"):
        for col in range(1, 6):
            pts.append(np.mean([wells[r + str(c)] for r in (row, below) for c in (col, col + 1)], axis=0))
    for r in "ABCD":
        for col in range(1, 6):
            pts.append(np.mean([wells[r + str(col)], wells[r + str(col + 1)]], axis=0))
    for row, below in zip("ABC", "BCD"):
        for col in range(1, 7):
            pts.append(np.mean([wells[row + str(col)], wells[below + str(col)]], axis=0))
    return np.array(pts)


def plastic_field(image, info, half=3):
    """Robust per-channel log-gain plane fitted on the plastic: returns a function (x, y) -> gain (3,)."""
    wells = info["wells"]
    pts = plastic_points(wells)
    vals = []
    for x, y in pts.astype(int):
        vals.append(np.median(image[y - half:y + half + 1, x - half:x + half + 1].reshape(-1, 3), axis=0))
    vals = np.maximum(np.array(vals, float), 1)
    ref = np.array(info["plastic"], float)
    lg = np.log(ref / vals)  # wanted log gain at each point
    c = np.array(list(wells.values()), float).mean(0)
    s = 400.0
    A = np.c_[np.ones(len(pts)), (pts[:, 0] - c[0]) / s, (pts[:, 1] - c[1]) / s]
    keep = np.ones(len(pts), bool)
    for _ in range(3):
        coef = np.linalg.lstsq(A[keep], lg[keep], rcond=None)[0]
        res = np.abs(lg - A @ coef).max(1)
        mad = np.median(res[keep]) + 1e-3
        keep = res < max(4 * mad, 0.02)
    return coef, c, s


def apply_field(image, coef, c, s):
    h, w = image.shape[:2]
    xx = (np.arange(w, dtype=np.float32) - c[0]) / s
    yy = (np.arange(h, dtype=np.float32) - c[1]) / s
    out = image.astype(np.float32)
    for k in range(3):
        g = np.exp(coef[0, k] + coef[1, k] * xx[None, :] + coef[2, k] * yy[:, None])
        out[..., k] *= g
    return np.clip(out + 0.5, 0, 255).astype(np.uint8)


PIVOT = np.array([60.0, 0.0, 0.0], np.float32)
SL_DARK, SL_LIGHT = 0.41, 0.64  # lightness squeeze, from dark (L<=30) to light (L>=80)
SC = 0.97


def shrink_lab(img):
    lab = cv2.cvtColor(img.astype(np.float32) / 255.0, cv2.COLOR_RGB2LAB)
    L = lab[..., 0]
    t = np.clip((L - 30.0) / 50.0, 0, 1)
    sl = SL_DARK * (1 - t) + SL_LIGHT * t  # dark colours carry the biggest leftover light error: squeeze them most
    lab[..., 0] = PIVOT[0] + (L - PIVOT[0]) * sl
    lab[..., 1:] *= SC
    rgb = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
    return np.clip(rgb * 255 + 0.5, 0, 255).astype(np.uint8)


def correct(image, info):
    """1) flag spoiled wells, 2) undo the light with a gain + gradient fitted on the white plastic,
    3) fix contrast with the learned tone model, 4) gently compress colours, mostly the lightness of dark ones."""
    flags = find_flags(image, info)
    coef, c, s = plastic_field(image, info)
    out = apply_field(image, coef, c, s)
    out = tone_fix(out, info, coef)
    return shrink_lab(out), flags


_tone = [[onnxruntime.InferenceSession(os.path.join(MODELS, f"tone_b{b}_{k}.onnx"), _opts, providers=["CPUExecutionProvider"])
          for k in range(6)] for b in range(5)]  # 5 bagged models, averaged
LREF = np.log(np.array([226.0, 222.0, 216.0]) / 255.0)


def light_context(img, info, coef):
    """Describes the light after the plastic correction: plate brightness percentiles, plastic colour, the fitted field."""
    ws = np.array(list(info["wells"].values()))
    x0, y0 = ws.min(0) - 60
    x1, y1 = ws.max(0) + 60
    reg = img[max(0, y0):y1:4, max(0, x0):x1:4].reshape(-1, 3).astype(np.float32)
    q = np.percentile(reg, [2, 10, 25, 50, 75, 90], axis=0)
    pts = plastic_points(info["wells"]).astype(int)
    pv = np.median([np.median(img[y - 3:y + 4, x - 3:x + 4].reshape(-1, 3), 0) for x, y in pts], 0)
    return np.r_[np.log(np.maximum(q, 1) / 255.0).ravel(), np.log(np.maximum(pv, 1) / 255.0), coef.ravel()]


def tone_fix(img, info, coef):
    """Per-channel gain and contrast (gamma about the plastic colour), predicted by a ridge model from the light context."""
    f = light_context(img, info, coef)
    x32 = f.astype(np.float32)[None]
    ab = np.mean([[m.run(None, {m.get_inputs()[0].name: x32})[0].ravel()[0] for m in bag] for bag in _tone], axis=0)
    lref = np.log(np.array(info["plastic"], float) / 255.0)
    x = np.log(np.maximum(np.arange(256), 1) / 255.0)
    out = np.empty_like(img)
    for k in range(3):
        b = np.clip(ab[3 + k], 0.6, 1.6)
        lut = np.clip(255 * np.exp(lref[k] + ab[k] + b * (x - lref[k])) + 0.5, 0, 255).astype(np.uint8)
        out[..., k] = lut[img[..., k]]
    return out
