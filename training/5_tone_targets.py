"""Step 5: training targets for the tone model.

Each liquid gets one canonical colour: its median reading in the unrelit photos (production: within 10 minutes of its
first photo, as the scoring does; the exact target recipe shares the reference wells' colour; stability: per well,
orange only for its first 8 hours). Then, for every relit photo, we fit the per-channel gain a and contrast b
(log c = lref + a + b (log v - lref), lref = the plastic colour) that best maps its wells to their canonical colours,
with the plastic itself as an extra point and a mild pull of b toward 1. Writes work/tone_targets.npz.
"""
import os
from datetime import datetime

import numpy as np
from common import WELLS, WORK, index, photo_limit

d = index()
photos = d["photos"][:photo_limit()]
liq = d["liquids"]
data = np.load(os.path.join(WORK, "tone_data.npz"))
R, X = data["R"].astype(float), data["X"]
S, N = R.shape[:2]
lref = np.log(np.array(d["plastic_rgb"], float) / 255)
LAM = 5.0


def when(t):
    return datetime.fromisoformat(t).replace(tzinfo=None).timestamp()


groups = {}
for i, p in enumerate(photos):
    kind = d["sets"][p["set"]]["kind"]
    for j, w in enumerate(WELLS):
        if w not in p["liquids"] or w in p.get("anomalies", []):
            continue
        lid = p["liquids"][w]
        if kind == "stability":
            if p["set"] == "stability_orange" and p["time"] > "2026-12-11T01:45":
                continue
            key = (p["set"], w)
        else:
            key = lid
            if liq.get(lid, {}).get("is_target_recipe"):
                key = p["set"].split("_")[1] + ":reference"
        groups.setdefault(key, []).append((i, j, p["time"]))
T = np.full((N, 24, 3), np.nan)
for key, lst in groups.items():
    if isinstance(key, str):
        t0 = min(when(t) for *_, t in lst)
        if key.endswith(":reference"):
            sel = [(i, j) for i, j, t in lst if photos[i]["liquids"][WELLS[j]].endswith(":reference")]
        else:
            sel = [(i, j) for i, j, t in lst if (when(t) - t0) / 60 <= 10]
    else:
        sel = [(i, j) for i, j, t in lst]
    if not sel:
        continue
    c = np.median([R[0, i, j] for i, j in sel], axis=0)
    for i, j, t in lst:
        T[i, j] = c


def fit_ab(r, t, pl):
    ab = np.zeros(6)
    for c in range(3):
        v, tt = r[:, c], t[:, c]
        m = ~np.isnan(tt) & (v > 3) & (v < 250) & (tt > 3) & (tt < 250)
        lv = np.r_[np.log(v[m] / 255) - lref[c], pl[c] - lref[c]]
        lt = np.r_[np.log(tt[m] / 255) - lref[c], 0.0]
        w = np.sqrt(np.r_[np.ones(m.sum()), 3.0])
        A = np.r_[np.c_[np.ones_like(lv), lv] * w[:, None], [[0, np.sqrt(LAM)]]]
        y = np.r_[lt * w, np.sqrt(LAM)]
        ab[c], ab[3 + c] = np.linalg.lstsq(A, y, rcond=None)[0]
    return ab


AB = np.array([[fit_ab(R[s, i], T[i], X[s, i, 18:21]) for i in range(N)] for s in range(S)])
np.savez(os.path.join(WORK, "tone_targets.npz"), AB=AB, T=T)
print("targets", AB.shape)
