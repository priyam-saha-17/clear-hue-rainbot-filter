"""Step 6: train the tone model (5 bagged sets of 6 gradient-boosted regressors, one per gain/contrast output, each on a
random 70% of the rows) and export models/tone_b{bag}_{output}.onnx.
"""
import os

import numpy as np
from common import MODELS, WORK
from sklearn.ensemble import HistGradientBoostingRegressor
from skl2onnx import to_onnx

X = np.load(os.path.join(WORK, "tone_data.npz"))["X"]
AB = np.load(os.path.join(WORK, "tone_targets.npz"))["AB"]
Xtr = X.reshape(-1, X.shape[-1]).astype(np.float32)
Ytr = AB.reshape(-1, 6)
params = dict(max_iter=300, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=40)
rng = np.random.default_rng(0)
os.makedirs(MODELS, exist_ok=True)
for b in range(5):
    idx = rng.choice(len(Xtr), int(0.7 * len(Xtr)), replace=False)
    for k in range(6):
        m = HistGradientBoostingRegressor(**params, random_state=b).fit(Xtr[idx], Ytr[idx, k])
        open(os.path.join(MODELS, f"tone_b{b}_{k}.onnx"), "wb").write(to_onnx(m, Xtr[:2], target_opset=17).SerializeToString())
print("wrote 30 tone models to", MODELS)
