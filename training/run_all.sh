#!/bin/bash
# Rebuild every model the filter uses. Takes about 15 minutes on 4 CPU cores.
# Needs: numpy, pillow, opencv-python-headless, onnxruntime, scikit-learn, skl2onnx, and CHALLENGE_REPO (see common.py).
set -e
cd "$(dirname "$0")"
python 1_cache_images.py
python 2_make_flag_data.py 11,12 flags_train.npz
python 2_make_flag_data.py 99 flags_val.npz
python 3_train_flagger.py flags_train.npz flags_val.npz
python 4_make_tone_data.py 24
python 5_tone_targets.py
python 6_train_tone_model.py
