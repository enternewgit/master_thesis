#!/usr/bin/env python3
"""MEEG raw (sample_N.dat, 1000 Hz, 32ch) -> Muse-compatible prepared data.

For each subject:
  1. pick the configured channels (default: the 4 MEEG channels nearest to the
     Muse electrodes, in Muse order (TP9, AF7, AF8, TP10) <- (T7, AF3, AF4, T8);
     configs/paper_32ch_4s.json keeps all 32)
  2. zero-phase Butterworth band-pass (default 1-50 Hz) at 1000 Hz
  3. resample 1000 Hz -> 256 Hz (Muse native rate), polyphase
and save <prepared_dir>/sample_N.npz with data (trials, 4, T) float32,
labels (trials, 2) [valence, arousal] as distributed (already binary), fs, channels.

The MEEG release is raw: 59900 samples per 1-min trial = 1000 Hz, no filtering
(the AT-DGNN reference code filters/downsamples it in its own prepare step).

Usage:
  python prepare_data.py --config configs/mamba_256hz_2s.json
"""
import argparse
import glob
import json
import os
import pickle
import re
from fractions import Fraction

import numpy as np
from scipy.signal import butter, resample_poly, sosfiltfilt

from common import load_config


def load_meeg_subject(path):
    with open(path, "rb") as f:
        obj = pickle.load(f, encoding="latin1")
    return np.asarray(obj["data"]), np.asarray(obj["labels"])


def prepare_subject(data, cfg_data):
    idx = [cfg_data["meeg_index"][ch] for ch in cfg_data["channels"]]
    x = data[:, idx, :].astype(np.float64)
    sos = butter(cfg_data["filter_order"], cfg_data["bandpass"], btype="band",
                 fs=cfg_data["source_fs"], output="sos")
    x = sosfiltfilt(sos, x, axis=-1)
    ratio = Fraction(cfg_data["target_fs"], cfg_data["source_fs"])
    x = resample_poly(x, ratio.numerator, ratio.denominator, axis=-1)
    return x.astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--raw-dir")
    ap.add_argument("--prepared-dir")
    args = ap.parse_args()
    cfg = load_config(args.config)
    d = cfg["data"]
    raw_dir = args.raw_dir or d["raw_dir"]
    out_dir = args.prepared_dir or d["prepared_dir"]
    os.makedirs(out_dir, exist_ok=True)

    paths = sorted(glob.glob(os.path.join(raw_dir, "sample_*.dat")),
                   key=lambda p: int(re.findall(r"sample_(\d+)", p)[0]))
    if not paths:
        raise SystemExit(f"no sample_*.dat in {raw_dir}")

    report = []
    for p in paths:
        sub = int(re.findall(r"sample_(\d+)", p)[0])
        data, labels = load_meeg_subject(p)
        n_trials, n_ch, n_samples = data.shape
        if n_ch != 32:
            raise SystemExit(f"{p}: expected 32 channels, got {n_ch}")
        approx_fs = n_samples / 60.0
        if abs(approx_fs - d["source_fs"]) > 0.05 * d["source_fs"]:
            print(f"WARNING {p}: {n_samples} samples per trial ~ {approx_fs:.0f} Hz for a 1-min clip, "
                  f"but source_fs={d['source_fs']}")
        x = prepare_subject(data, d)
        out = os.path.join(out_dir, f"sample_{sub}.npz")
        np.savez_compressed(out, data=x, labels=labels.astype(np.int64), fs=d["target_fs"],
                            channels=np.array(d["channels"]), subject=sub)
        report.append({"subject": sub, "trials": n_trials, "raw_samples": n_samples,
                       "prepared_samples": int(x.shape[-1]), "labels": labels.tolist()})
        print(f"subject {sub:2d}: {data.shape} -> {x.shape}")

    manifest = {
        "source": os.path.abspath(raw_dir),
        "channels": d["channels"],
        "meeg_channels": [d.get("meeg_name", {}).get(ch, ch) for ch in d["channels"]],
        "meeg_index": [d["meeg_index"][ch] for ch in d["channels"]],
        "source_fs": d["source_fs"], "target_fs": d["target_fs"],
        "bandpass": d["bandpass"], "filter": f"butter order {d['filter_order']} sosfiltfilt (zero-phase)",
        "resample": "scipy.signal.resample_poly",
        "subjects": report,
    }
    with open(os.path.join(out_dir, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    print(f"saved {len(report)} subjects to {out_dir}")


if __name__ == "__main__":
    main()
