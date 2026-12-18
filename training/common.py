"""Shared paths and helpers for the training pipeline.

Set CHALLENGE_REPO to your clone of https://github.com/souhilsid/SDL-Filter-Challenge (default: ../../SDL-Filter-Challenge
next to this repo). Intermediate files go to WORK_DIR (default: training/work). Trained models are written to MODELS_DIR
(default: filter/models), which is what the filter loads.
"""
import importlib.util
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
CHALLENGE = os.path.abspath(os.environ.get("CHALLENGE_REPO", os.path.join(REPO, "..", "SDL-Filter-Challenge")))
WORK = os.path.abspath(os.environ.get("WORK_DIR", os.path.join(HERE, "work")))
MODELS = os.path.abspath(os.environ.get("MODELS_DIR", os.path.join(REPO, "filter", "models")))
FILTER_DIR = os.path.join(REPO, "filter")
os.makedirs(WORK, exist_ok=True)
sys.path.insert(0, CHALLENGE)  # the organisers' scoring.py (new_light, add_anomalies, ...)
sys.path.insert(0, FILTER_DIR)  # wellfeat.py

WELLS = [f"{r}{c}" for r in "ABCD" for c in range(1, 7)]


def index():
    return json.load(open(os.path.join(CHALLENGE, "data", "index.json"), encoding="utf-8"))


def images():
    """All challenge photos as one memory-mapped array (built by 1_cache_images.py)."""
    return np.load(os.path.join(WORK, "imgs.npy"), mmap_mode="r")


def photo_limit():
    """LIMIT=n uses only the first n photos: for a quick smoke test of the pipeline."""
    n = int(os.environ.get("LIMIT", "0"))
    return n if n > 0 else None


def load_filter_module():
    """The filter itself, so training uses exactly the same light correction and features as the upload."""
    spec = importlib.util.spec_from_file_location("clearhue_filter", os.path.join(FILTER_DIR, "filter.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod
