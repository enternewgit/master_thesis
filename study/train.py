#!/usr/bin/env python3
"""Cross-subject training/evaluation + export of a backend-ready model.

Pipeline (per model x label):
  outer: GroupKFold over the CV unit (--cv / cfg.cv.mode)
    subject: test subjects never seen in training (deployment condition: a new user)
    trial  : test trials held out, other trials of the same subjects train the model
             (the AT-DGNN paper's "trial-wise" protocol; optimistic for a new user)
    inner: validation split on the same unit -> Optuna HPO (lr, batch size)
    retrain with best params + early stopping on the same validation split
    evaluate on test subjects:
      - window-level accuracy / macro-F1 (what one realtime window gets)
      - trial-level accuracy (mean probability over the whole 1-min trial)
      - vote-N curve: accuracy when N consecutive windows are averaged
        (use it to choose the realtime smoothing length)
  final: retrain on all subjects (median HPO result, subject-held-out early stopping)
         and export to <run>/export/<model>/ for the backend
         (only for cv=subject with the 4 Muse channels; other runs are for comparison).

Results are appended fold by fold, so a disconnected Colab run resumes where it stopped.

Usage:
  python train.py --config configs/mamba_256hz_2s.json
  python train.py --config configs/mamba_256hz_2s.json --window-seconds 4 --stride-seconds 2
  python train.py --config ... --quick        # smoke test: few folds/epochs
  python train.py --config configs/paper_32ch_4s.json   # paper protocol (32ch, trial-wise, 4 s)
  python train.py --config configs/mamba_256hz_2s.json --cv trial --window-seconds 4 --stride-seconds 4
"""
import argparse
import copy
import json
import os
import time
from datetime import datetime

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import GroupKFold, GroupShuffleSplit

from common import (backend_preprocess_json, git_commit, load_config, load_prepared, make_windows,
                    seed_everything, window_params)
from models import build_model

LABEL_INDEX = {"Valence": 0, "Arousal": 1}
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ---------------------------------------------------------------- training
def train_model(model, Xtr, ytr, Xval, yval, lr, bs, max_epochs, patience):
    """Adam + CE, early stopping on validation window accuracy. Tensors live on DEVICE."""
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    crit = nn.CrossEntropyLoss()
    use_amp = DEVICE.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    best = (-1.0, None, 0)  # acc, state, epoch
    bad = 0
    n = len(ytr)
    for epoch in range(1, max_epochs + 1):
        model.train()
        perm = torch.randperm(n, device=DEVICE)
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=DEVICE.type, enabled=use_amp):
                loss = crit(model(Xtr[idx]), ytr[idx])
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
        acc = accuracy_score(yval.cpu().numpy(), (predict_proba(model, Xval) >= 0.5).astype(int))
        if acc > best[0]:
            best = (acc, copy.deepcopy(model.state_dict()), epoch)
            bad = 0
        else:
            bad += 1
            if bad >= patience:
                break
    return best


@torch.no_grad()
def predict_proba(model, X, bs=1024):
    model.eval()
    out = []
    for i in range(0, len(X), bs):
        with torch.autocast(device_type=DEVICE.type, enabled=DEVICE.type == "cuda"):
            logits = model(X[i:i + bs])
        out.append(torch.softmax(logits.float(), dim=1)[:, 1].cpu())
    return torch.cat(out).numpy()


# ---------------------------------------------------------------- metrics
def vote_metrics(prob, y, trial, pos, vote_n):
    """Accuracy when N consecutive windows of a trial are averaged (non-overlapping groups)."""
    df = pd.DataFrame({"p": prob, "y": y, "trial": trial, "pos": pos}).sort_values(["trial", "pos"])
    curve = {}
    for n in vote_n:
        preds, trues = [], []
        for _, g in df.groupby("trial"):
            p = g["p"].to_numpy()
            for s in range(0, len(p) - n + 1, n):
                preds.append(int(p[s:s + n].mean() >= 0.5))
                trues.append(int(g["y"].iloc[0]))
        curve[n] = accuracy_score(trues, preds) if trues else np.nan
    tr = df.groupby("trial").agg(p=("p", "mean"), y=("y", "first"))
    trial_pred = (tr["p"] >= 0.5).astype(int)
    return curve, accuracy_score(tr["y"], trial_pred), f1_score(tr["y"], trial_pred, average="macro")


def group_split(groups, frac, seed):
    gss = GroupShuffleSplit(n_splits=1, test_size=frac, random_state=seed)
    return next(gss.split(np.zeros(len(groups)), groups=groups))


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--prepared-dir")
    ap.add_argument("--output-dir")
    ap.add_argument("--run-name", help="default: <config name>-<window>s")
    ap.add_argument("--window-seconds", type=float)
    ap.add_argument("--stride-seconds", type=float)
    ap.add_argument("--models", nargs="+")
    ap.add_argument("--labels", nargs="+", choices=list(LABEL_INDEX))
    ap.add_argument("--outer-folds", type=int)
    ap.add_argument("--cv", choices=["subject", "trial"], help="CV unit (default: cfg.cv.mode, else subject)")
    ap.add_argument("--hpo-trials", type=int)
    ap.add_argument("--max-epochs", type=int)
    ap.add_argument("--skip-final", action="store_true", help="only cross-validate, do not export")
    ap.add_argument("--quick", action="store_true", help="smoke test: 2 folds, 1 HPO trial, 2 epochs")
    args = ap.parse_args()

    cfg = load_config(args.config)
    if args.window_seconds:
        cfg["window"]["seconds"] = args.window_seconds
    if args.stride_seconds:
        cfg["window"]["stride_seconds"] = args.stride_seconds
    if args.models:
        cfg["models"] = args.models
    if args.labels:
        cfg["labels"] = args.labels
    if args.outer_folds:
        cfg["cv"]["outer_folds"] = args.outer_folds
    if args.cv:
        cfg["cv"]["mode"] = args.cv
    cfg["cv"].setdefault("mode", "subject")
    if args.hpo_trials:
        cfg["hpo"]["trials"] = args.hpo_trials
    if args.max_epochs:
        cfg["train"]["max_epochs"] = args.max_epochs
    if args.quick:
        cfg["cv"]["outer_folds"] = 2
        cfg["hpo"].update(trials=1, epochs=1)
        cfg["train"].update(max_epochs=2, patience=1)

    seed_everything(cfg["seed"])
    subjects = load_prepared(args.prepared_dir or cfg["data"]["prepared_dir"])
    fs = subjects[0]["fs"]
    if subjects[0]["channels"] != cfg["data"]["channels"]:
        raise SystemExit(f"prepared channels {subjects[0]['channels']} != config {cfg['data']['channels']}")
    win, stride = window_params(cfg, fs)
    X_np, Y_np, subj, trial, pos = make_windows(subjects, win, stride, cfg["normalization"])
    n_ch = X_np.shape[1]

    cv_mode = cfg["cv"]["mode"]
    run_name = args.run_name or (f"{cfg['name']}-{cfg['window']['seconds']:g}s"
                                 + ("" if cv_mode == "subject" else f"-cv{cv_mode}"))
    run_dir = os.path.join(args.output_dir or cfg["output_dir"], run_name)
    os.makedirs(run_dir, exist_ok=True)
    with open(os.path.join(run_dir, "config_used.json"), "w", encoding="utf-8") as f:
        json.dump(cfg, f, ensure_ascii=False, indent=2)
    print(f"[data] {len(subjects)} subjects, {n_ch} channels, {len(X_np)} windows of {win} samples "
          f"({cfg['window']['seconds']}s @ {fs}Hz, stride {stride}), cv={cv_mode}, device={DEVICE}")
    cv_groups = subj if cv_mode == "subject" else trial

    X = torch.from_numpy(X_np).to(DEVICE)
    folds_csv = os.path.join(run_dir, "folds.csv")
    folds = pd.read_csv(folds_csv) if os.path.exists(folds_csv) else pd.DataFrame()

    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    for label in cfg["labels"]:
        y_all = torch.from_numpy(Y_np[:, LABEL_INDEX[label]]).to(DEVICE)
        y_np = Y_np[:, LABEL_INDEX[label]]
        for m_name in cfg["models"]:
            gkf = GroupKFold(n_splits=cfg["cv"]["outer_folds"])
            for fold, (trv, te) in enumerate(gkf.split(X_np, y_np, groups=cv_groups)):
                done = (not folds.empty) and ((folds["model"] == m_name) & (folds["label"] == label)
                                              & (folds["fold"] == fold)).any()
                if done:
                    continue
                t0 = time.time()
                i_tr, i_va = group_split(cv_groups[trv], cfg["cv"]["inner_val_fraction"], cfg["seed"] + fold)
                tr, va = trv[i_tr], trv[i_va]

                def objective(trial_):
                    lr = trial_.suggest_float("lr", *cfg["hpo"]["lr"], log=True)
                    bs = trial_.suggest_categorical("batch_size", cfg["hpo"]["batch_size"])
                    model = build_model(m_name, n_ch, win, cfg["d_model"], fs).to(DEVICE)
                    acc, _, _ = train_model(model, X[tr], y_all[tr], X[va], y_all[va], lr, bs,
                                            cfg["hpo"]["epochs"], cfg["hpo"]["epochs"])
                    return acc

                study = optuna.create_study(direction="maximize",
                                            sampler=optuna.samplers.TPESampler(seed=cfg["seed"] + fold))
                study.optimize(objective, n_trials=cfg["hpo"]["trials"])
                lr, bs = study.best_params["lr"], study.best_params["batch_size"]

                model = build_model(m_name, n_ch, win, cfg["d_model"], fs).to(DEVICE)
                val_acc, state, best_epoch = train_model(model, X[tr], y_all[tr], X[va], y_all[va], lr, bs,
                                                         cfg["train"]["max_epochs"], cfg["train"]["patience"])
                model.load_state_dict(state)
                prob = predict_proba(model, X[te])
                pred = (prob >= 0.5).astype(int)
                curve, trial_acc, trial_f1 = vote_metrics(prob, y_np[te], trial[te], pos[te], cfg["vote_n"])
                tn, fp, fn, tp = confusion_matrix(y_np[te], pred, labels=[0, 1]).ravel()
                row = {
                    "model": m_name, "label": label, "fold": fold, "cv": cv_mode,
                    "test_subjects": " ".join(map(str, sorted(set(subj[te])))),
                    "test_trials": int(len(set(trial[te]))),
                    "window_acc": accuracy_score(y_np[te], pred),
                    "window_bal_acc": balanced_accuracy_score(y_np[te], pred),
                    "window_f1": f1_score(y_np[te], pred, average="macro"),
                    "trial_acc": trial_acc, "trial_f1": trial_f1,
                    "val_acc": val_acc, "best_epoch": best_epoch, "lr": lr, "batch_size": bs,
                    "tn": tn, "fp": fp, "fn": fn, "tp": tp, "seconds": round(time.time() - t0, 1),
                }
                row.update({f"vote{n}_acc": v for n, v in curve.items()})
                folds = pd.concat([folds, pd.DataFrame([row])], ignore_index=True)
                folds.to_csv(folds_csv, index=False)
                print(f"[{m_name} {label} fold {fold}] window_acc={row['window_acc']:.3f} "
                      f"trial_acc={trial_acc:.3f} vote={ {n: round(v, 3) for n, v in curve.items()} }")
                del model
                torch.cuda.empty_cache()

    # summary: mean/std over folds
    metric_cols = [c for c in folds.columns if c.endswith("_acc") or c.endswith("_f1")]
    summary = folds.groupby(["model", "label"])[metric_cols].agg(["mean", "std"])
    summary.columns = [f"{a}_{b}" for a, b in summary.columns]
    summary.to_csv(os.path.join(run_dir, "summary.csv"))
    print(summary.filter(like="_mean").round(3).to_string())

    if args.skip_final:
        return
    muse_4ch = cfg["data"]["channels"] == ["TP9", "AF7", "AF8", "TP10"]
    if cv_mode != "subject" or not muse_4ch:
        print(f"[export] skipped: cv={cv_mode}, channels={n_ch} (backend needs cv=subject and the 4 Muse channels); "
              "this run is for comparison only")
        return
    export_final(cfg, args, folds, X, Y_np, subj, n_ch, win, fs, run_dir)


def export_final(cfg, args, folds, X, Y_np, subj, n_ch, win, fs, run_dir):
    """Train on all subjects with the median CV hyperparameters and export for the backend."""
    for m_name in cfg["models"]:
        out_dir = os.path.join(run_dir, "export", m_name)
        os.makedirs(out_dir, exist_ok=True)
        meta = {"created_at": datetime.now().isoformat(timespec="seconds"), "git_commit": git_commit(),
                "model": m_name, "config": cfg, "labels": {}}
        for label in cfg["labels"]:
            f = folds[(folds["model"] == m_name) & (folds["label"] == label)]
            lr = float(np.exp(np.median(np.log(f["lr"]))))
            bs = int(f["batch_size"].mode().iloc[0])
            y_all = torch.from_numpy(Y_np[:, LABEL_INDEX[label]]).to(DEVICE)
            i_tr, i_va = group_split(subj, cfg["cv"]["inner_val_fraction"], cfg["seed"])
            seed_everything(cfg["seed"])
            model = build_model(m_name, n_ch, win, cfg["d_model"], fs).to(DEVICE)
            val_acc, state, best_epoch = train_model(model, X[i_tr], y_all[i_tr], X[i_va], y_all[i_va], lr, bs,
                                                     cfg["train"]["max_epochs"], cfg["train"]["patience"])
            fname = f"prod_{m_name}_4ch_{label}.pth"
            torch.save({k: v.cpu() for k, v in state.items()}, os.path.join(out_dir, fname))
            cv_cols = [c for c in f.columns if c.endswith("_acc") or c.endswith("_f1")]
            meta["labels"][label] = {
                "file": fname, "lr": lr, "batch_size": bs, "best_epoch": best_epoch, "final_val_acc": val_acc,
                "cv_mean": {c: float(f[c].mean()) for c in cv_cols},
                "cv_std": {c: float(f[c].std()) for c in cv_cols},
            }
            print(f"[export] {m_name} {label}: {fname} (val_acc={val_acc:.3f})")
        with open(os.path.join(out_dir, "preprocess.json"), "w", encoding="utf-8") as fp:
            json.dump(backend_preprocess_json(cfg, fs), fp, ensure_ascii=False, indent=2)
        with open(os.path.join(out_dir, "training_meta.json"), "w", encoding="utf-8") as fp:
            json.dump(meta, fp, ensure_ascii=False, indent=2, default=str)
        if m_name != "Mamba_Bi":
            print(f"[export] note: backend currently loads only Mamba_Bi; {m_name} export is for comparison")
        print(f"[export] -> {out_dir}")


if __name__ == "__main__":
    main()
