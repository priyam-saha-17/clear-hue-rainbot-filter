"""Step 2: training data for the spoiled-well detector.

Each photo gets leaderboard-style random light and planted anomalies (the organisers' own generator, at twice the
leaderboard rate), plus the real labelled anomalies. One row of 37 features per well.
Usage: python 2_make_flag_data.py 11,12 flags_train.npz     (the seeds, then the output file in work/)
"""
import os
import sys
from multiprocessing import Pool

import numpy as np
from common import WELLS, WORK, images, index, photo_limit
from scoring import add_anomalies, new_light
from wellfeat import features

d = index()
photos = d["photos"][:photo_limit()]
plastic = np.array(d["plastic_rgb"])


def plastic_now(image, wells):
    spots = []
    for row, below in zip("ABC", "BCD"):
        for col in range(1, 6):
            x, y = np.mean([wells[r + str(c)] for r in (row, below) for c in (col, col + 1)], axis=0).astype(int)
            spots.append(image[y - 3:y + 4, x - 3:x + 4].reshape(-1, 3))
    return np.median(np.concatenate(spots), axis=0)


def job(args):
    i, seed = args
    p = photos[i]
    img = np.asarray(images()[i])
    wells = {w: tuple(p["wells"][w]) for w in WELLS}
    img = new_light(img, np.random.default_rng([seed, i]))
    img, hit = add_anomalies(img, wells, p["radius"], np.random.default_rng([seed, i, 7]), rate=0.12)
    hit |= set(p.get("anomalies", []))
    gain = plastic / np.maximum(plastic_now(img, wells), 1)
    F = features(img, wells, p["radius"], gain)
    return F, np.array([w in hit for w in WELLS])


if __name__ == "__main__":
    seeds = [int(s) for s in sys.argv[1].split(",")]
    with Pool(4) as pool:
        res = pool.map(job, [(i, s) for s in seeds for i in range(len(photos))])
    F = np.concatenate([r[0] for r in res])
    y = np.concatenate([r[1] for r in res])
    np.savez(os.path.join(WORK, sys.argv[2]), F=F, y=y)
    print(F.shape, "spoiled share %.3f" % y.mean())
