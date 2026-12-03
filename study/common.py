"""Shared helpers: config, seeding, windowing/normalization (must match the backend)."""
import json
import os
import random
import subprocess
from glob import glob

import numpy as np


def load_config(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def seed_everything(seed):
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def git_commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=os.path.dirname(__file__),
                                       stderr=subprocess.DEVNULL, text=True).strip()
    except Exception:
        return None


def window_params(cfg, fs):
    win = int(round(cfg["window"]["seconds"] * fs))
    stride = int(round(cfg["window"]["stride_seconds"] * fs))
    return win, stride


def window_zscore(windows):
    """Per-window, per-channel z-score over time.

    Identical to backend word_haku_api/music_ai/eeg_preprocess.py::_window_zscore.
    """
    mean = windows.mean(axis=-1, keepdims=True)
    std = windows.std(axis=-1, keepdims=True)
    return (windows - mean) / (std + 1e-6)


def load_prepared(prepared_dir):
    subjects = []
    for p in sorted(glob(os.path.join(prepared_dir, "sample_*.npz"))):
        z = np.load(p, allow_pickle=False)
        subjects.append({"subject": int(z["subject"]), "data": z["data"], "labels": z["labels"],
                         "fs": int(z["fs"]), "channels": [str(c) for c in z["channels"]]})
    if not subjects:
        raise SystemExit(f"no prepared npz in {prepared_dir}; run prepare_data.py first")
    subjects.sort(key=lambda s: s["subject"])
    return subjects


def make_windows(subjects, win, stride, normalization):
    """Slice every trial into windows.

    Returns X (N, C, win) float32, Y (N, 2) int, and per-window ids:
    subject, trial (globally unique), position (window index within its trial).
    """
    X, Y, subj, trial, pos = [], [], [], [], []
    for s in subjects:
        data, labels = s["data"], s["labels"]
        for t in range(data.shape[0]):
            starts = range(0, data.shape[-1] - win + 1, stride)
            for k, st in enumerate(starts):
                X.append(data[t, :, st:st + win])
                Y.append(labels[t])
                subj.append(s["subject"])
                trial.append(s["subject"] * 1000 + t)
                pos.append(k)
    X = np.stack(X).astype(np.float32)
    if normalization == "window_zscore":
        X = window_zscore(X).astype(np.float32)
    elif normalization != "none":
        raise ValueError(f"unsupported normalization for training: {normalization}")
    Y = (np.asarray(Y) >= 0.5).astype(np.int64)
    return X, Y, np.asarray(subj), np.asarray(trial), np.asarray(pos)


def backend_preprocess_json(cfg, fs):
    """preprocess.json for backend eeg_preprocess.PreprocessConfig."""
    win, stride = window_params(cfg, fs)
    return {
        "name": cfg["name"],
        "input_fs": 256,
        "input_channels": ["TP9", "AF7", "AF8", "TP10"],
        "model_channels": cfg["data"]["channels"],
        "model_fs": fs,
        "window_samples": win,
        "window_stride": stride,
        "bandpass": cfg["data"]["bandpass"],
        "normalization": cfg["normalization"],
        "notes": "Exported by study/train.py",
    }
