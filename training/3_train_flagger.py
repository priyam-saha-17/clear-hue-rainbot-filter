"""Step 3: train the spoiled-well classifier, report precision/recall on a held-out round, export models/flags.onnx.
Usage: python 3_train_flagger.py flags_train.npz flags_val.npz
"""
import os
import sys

import numpy as np
from common import MODELS, WORK
from sklearn.ensemble import HistGradientBoostingClassifier
from skl2onnx import to_onnx

tr = np.load(os.path.join(WORK, sys.argv[1]))
va = np.load(os.path.join(WORK, sys.argv[2]))
m = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.08, max_leaf_nodes=31, l2_regularization=1.0)
m.fit(tr["F"], tr["y"])
p = m.predict_proba(va["F"])[:, 1] > 0.5
y = va["y"]
tp, fp, fn = (p & y).sum(), (p & ~y).sum(), (~p & y).sum()
print("validation precision %.4f recall %.4f" % (tp / max(tp + fp, 1), tp / max(tp + fn, 1)))
os.makedirs(MODELS, exist_ok=True)
onx = to_onnx(m, tr["F"][:2].astype(np.float32), options={id(m): {"zipmap": False}}, target_opset=17)
open(os.path.join(MODELS, "flags.onnx"), "wb").write(onx.SerializeToString())
print("wrote", os.path.join(MODELS, "flags.onnx"))
