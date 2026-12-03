#!/usr/bin/env python3
"""Check that the backend's realtime preprocessing reproduces the training pipeline.

Same exported model, same MEEG trials, two input paths:
  offline : study pipeline (band-pass on the whole 1-min trial at 1000 Hz -> 256 Hz -> windows)
  realtime: simulated Muse stream (1000 Hz -> 256 Hz, unfiltered, Muse channel order)
            pushed every 0.5 s with timestamps exactly like RealtimeEmotion.tsx into the
            backend's EEGStream (word_haku_api/music_ai/eeg_stream.py: buffer, filter
            context, lag) configured by the exported preprocess.json
If realtime accuracy is far below offline, preprocessing differs between training and serving
(e.g. band-pass edge effects on short chunks) and must be fixed before trusting live estimates.

Note: the exported model was trained on all subjects, so both numbers are optimistic;
only their difference matters here.

Usage:
  python check_parity.py --config configs/mamba_256hz_2s.json \
      --export-dir <run>/export/Mamba_Bi --subjects 1 2 3 --label Valence
"""
import argparse
import importlib.util
import json
import os
import sys
from fractions import Fraction

import numpy as np
import torch
from scipy.signal import resample_poly

from common import load_config, make_windows, window_params
from models import build_model
from prepare_data import load_meeg_subject, prepare_subject

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
LABEL_INDEX = {"Valence": 0, "Arousal": 1}
SEND_INTERVAL_S = 0.5  # RealtimeEmotion.tsx SEND_INTERVAL_MS


def _load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def load_backend_stream(preprocess_path, preprocess_json):
    """Load backend eeg_preprocess + eeg_stream (same directory) as plain modules."""
    os.environ["EEG_PREPROCESS_CONFIG"] = preprocess_json
    os.environ.pop("EEG_RECORD_DIR", None)  # never record during the check
    pre = _load_module("eeg_preprocess", preprocess_path)
    stream_mod = _load_module("eeg_stream", os.path.join(os.path.dirname(preprocess_path), "eeg_stream.py"))
    return stream_mod, pre.get_preprocess_config(reload=True)


@torch.no_grad()
def proba(model, windows):
    x = torch.from_numpy(np.ascontiguousarray(windows, dtype=np.float32)).to(DEVICE)
    return torch.softmax(model(x).float(), dim=1)[:, 1].cpu().numpy()


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--export-dir", required=True)
    ap.add_argument("--label", choices=list(LABEL_INDEX), default="Valence")
    ap.add_argument("--subjects", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--raw-dir")
    ap.add_argument("--backend-preprocess",
                    default=os.path.join(here, "..", "backend", "word_haku_api", "music_ai", "eeg_preprocess.py"))
    args = ap.parse_args()

    cfg = load_config(args.config)
    d = cfg["data"]
    raw_dir = args.raw_dir or d["raw_dir"]
    pre_json = os.path.join(args.export_dir, "preprocess.json")
    be_stream, be_cfg = load_backend_stream(args.backend_preprocess, pre_json)
    print(f"backend config: {be_cfg.name} window={be_cfg.window_samples}@{be_cfg.model_fs}Hz "
          f"bandpass={be_cfg.bandpass} norm={be_cfg.normalization} "
          f"context={be_cfg.context_seconds}s lag={be_cfg.lag_seconds}s")

    fs = d["target_fs"]
    win, stride = window_params(cfg, fs)
    with open(os.path.join(args.export_dir, "training_meta.json"), encoding="utf-8") as f:
        meta = json.load(f)
    model = build_model(meta["model"], len(d["channels"]), win, cfg["d_model"], fs).to(DEVICE)
    model.load_state_dict(torch.load(os.path.join(args.export_dir, meta["labels"][args.label]["file"]),
                                     map_location=DEVICE))
    model.eval()

    li = LABEL_INDEX[args.label]
    ratio = Fraction(fs, d["source_fs"])
    muse_idx = [d["meeg_index"][ch] for ch in ["TP9", "AF7", "AF8", "TP10"]]
    step = int(round(be_cfg.input_fs * SEND_INTERVAL_S))
    period_ms = 1000.0 / be_cfg.input_fs

    off_correct = off_total = rt_correct = rt_total = 0
    trial_rows = []
    for sub in args.subjects:
        data, labels = load_meeg_subject(os.path.join(raw_dir, f"sample_{sub}.dat"))
        # offline (training) path
        prep = {"subject": sub, "data": prepare_subject(data, d), "labels": labels}
        X, Y, _, trial, _ = make_windows([prep], win, stride, cfg["normalization"])
        p_off = proba(model, X)
        y_off = Y[:, li]
        off_correct += int(((p_off >= 0.5) == y_off).sum())
        off_total += len(y_off)
        # realtime path: unfiltered Muse-rate stream, pushed like the frontend, in uV
        # (MEEG is in mV; muse-js emits uV)
        muse = resample_poly(data[:, muse_idx, :].astype(np.float64), ratio.numerator, ratio.denominator, axis=-1) * 1000.0
        for t in range(muse.shape[0]):
            y = int(labels[t, li] >= 0.5)
            stream = be_stream.EEGStream(be_cfg)
            ts_all = 1e6 + np.arange(muse.shape[-1]) * period_ms
            probs = []
            for s in range(0, muse.shape[-1], step):
                stream.push(muse[t, :, s:s + step], ts_all[s:s + step])
                w = stream.windows()
                if w is not None:
                    probs.append(float(proba(model, w).mean()))
            probs = np.array(probs)
            rt_correct += int(((probs >= 0.5) == y).sum())
            rt_total += len(probs)
            trial_rows.append((sub, t, y, float(p_off[trial == sub * 1000 + t].mean()), float(probs.mean())))
        print(f"subject {sub}: done")

    off_acc, rt_acc = off_correct / off_total, rt_correct / rt_total
    tr = np.array([(r[3], r[4]) for r in trial_rows])
    corr = float(np.corrcoef(tr[:, 0], tr[:, 1])[0, 1]) if len(tr) > 2 else float("nan")
    print(f"\n[{args.label}] offline window acc = {off_acc:.3f}  ({off_total} windows)")
    print(f"[{args.label}] realtime stream acc = {rt_acc:.3f}  ({rt_total} estimates, one per {SEND_INTERVAL_S}s push)")
    print(f"per-trial mean probability correlation offline vs realtime: r = {corr:.3f}")
    print("OK: paths agree" if abs(off_acc - rt_acc) < 0.03 and corr > 0.9 else
          "MISMATCH: realtime preprocessing differs from training; inspect before using live estimates")


if __name__ == "__main__":
    main()
