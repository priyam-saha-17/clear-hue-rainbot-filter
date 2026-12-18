"""Step 4: data for the tone model. Every photo x every seed: relight it (seed 0 = the photo as it is), apply the
filter's own plastic light correction, then record the 24 well readings and the filter's 30 light-context features.
Usage: python 4_make_tone_data.py 24      (seeds 0..23) -> work/tone_data.npz
"""
import os
import sys
from multiprocessing import Pool

import numpy as np
from common import WELLS, WORK, images, index, load_filter_module, photo_limit
from scoring import info_for, new_light, read_wells

d = index()
photos = d["photos"][:photo_limit()]
f = None


def job(args):
    global f
    if f is None:
        f = load_filter_module()
    i, seed = args
    p = photos[i]
    im = np.asarray(images()[i])
    if seed > 0:
        im = new_light(im, np.random.default_rng([seed] + [ord(c) for c in p["id"]]))
    info = info_for(p, d["plastic_rgb"])
    coef, c, s = f.plastic_field(im, info)
    out = f.apply_field(im, coef, c, s)
    r = read_wells(out, {w: tuple(p["wells"][w]) for w in WELLS}, p["radius"])
    return np.array([r[w] for w in WELLS]), f.light_context(out, info, coef)


if __name__ == "__main__":
    n_seeds = int(sys.argv[1])
    with Pool(4) as pool:
        res = pool.map(job, [(i, s) for s in range(n_seeds) for i in range(len(photos))], chunksize=4)
    R = np.array([r[0] for r in res]).reshape(n_seeds, len(photos), 24, 3)
    X = np.array([r[1] for r in res]).reshape(n_seeds, len(photos), -1)
    np.savez(os.path.join(WORK, "tone_data.npz"), R=R, X=X)
    print("readings", R.shape, "features", X.shape)
