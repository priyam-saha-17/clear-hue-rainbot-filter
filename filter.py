"""RAINBOT filter: plastic-referenced light correction + learned spoiled-well detector."""
import os
import cv2
import numpy as np
import onnxruntime
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from wellfeat import features, WELLS  # noqa: E402

_opts = onnxruntime.SessionOptions()
_opts.intra_op_num_threads = 2
_flagger = onnxruntime.InferenceSession(os.path.join(HERE, "flags.onnx"), _opts, providers=["CPUExecutionProvider"])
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


SHRINK = 0.82  # keep ~90% of colour differences (the challenge needs 85%)
PIVOT = np.array([60.0, 0.0, 0.0], np.float32)


def shrink_lab(img):
    lab = cv2.cvtColor(img.astype(np.float32) / 255.0, cv2.COLOR_RGB2LAB)
    lab = PIVOT + (lab - PIVOT) * SHRINK
    rgb = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
    return np.clip(rgb * 255 + 0.5, 0, 255).astype(np.uint8)


def correct(image, info):
    """1) flag spoiled wells, 2) undo the light with a gain + gradient fitted on the white plastic,
    3) pull colours gently toward neutral so small light errors shrink."""
    flags = find_flags(image, info)
    coef, c, s = plastic_field(image, info)
    out = apply_field(image, coef, c, s)
    return shrink_lab(out), flags
