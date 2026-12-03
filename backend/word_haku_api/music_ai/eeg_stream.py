"""Server-side EEG stream: buffering, gap detection, raw recording, and windows for inference.

One EEGStream per /eeg_emotion/ws connection. The browser sends every new Muse
sample exactly once, with its muse-js timestamp; the stream

  * drops samples already received (timestamp <= last) and records gaps where the
    timestamps jump (lost BLE packets), resetting the filter context after a gap;
  * appends raw samples (microvolts, Muse channel order, before any filtering) to
    disk via EEGRecorder, so recordings can be re-analysed later with other models;
  * builds model windows from its own buffer: it filters a few seconds of history
    (cfg.context_seconds) and takes the windows ending cfg.lag_seconds before the
    newest sample, so the band-pass edge transient does not reach the model.
"""
from __future__ import annotations

import json
import math
import os
import uuid
from datetime import datetime, timedelta, timezone
from typing import List, Optional

import numpy as np

try:
    from .eeg_preprocess import PreprocessConfig, slice_windows, to_model_domain, _window_zscore
except ImportError:  # loaded as a plain module (study/check_parity.py)
    from eeg_preprocess import PreprocessConfig, slice_windows, to_model_domain, _window_zscore

JST = timezone(timedelta(hours=9))
# A timestamp step larger than this many sample periods counts as lost samples.
GAP_TOLERANCE_PERIODS = 1.5


def _now_iso() -> str:
    return datetime.now(JST).isoformat(timespec="milliseconds")


class EEGRecorder:
    """Append-only raw recording of one stream.

    <root>/<recording_id>/
      raw.f32         float32, time-major (n_samples x n_channels), microvolts as received
      timestamps.f64  float64 muse-js timestamp (ms) per sample
      events.jsonl    one JSON per line: chunk arrivals, gaps, open/close
      meta.json       channels, fs, dtype, preprocess config, sample count
    Read back with: np.fromfile("raw.f32", np.float32).reshape(-1, n_channels)
    """

    def __init__(self, root: str, cfg: PreprocessConfig, extra_meta: Optional[dict] = None):
        self.recording_id = f"{datetime.now(JST):%Y%m%d-%H%M%S}-{uuid.uuid4().hex[:6]}"
        self.dir = os.path.join(root, self.recording_id)
        os.makedirs(self.dir, exist_ok=True)
        self._raw = open(os.path.join(self.dir, "raw.f32"), "ab")
        self._ts = open(os.path.join(self.dir, "timestamps.f64"), "ab")
        self._events = open(os.path.join(self.dir, "events.jsonl"), "a", encoding="utf-8")
        self.n_samples = 0
        self.meta = {
            "recording_id": self.recording_id,
            "created_at": _now_iso(),
            "channels": list(cfg.input_channels),
            "fs": cfg.input_fs,
            "unit": "uV (muse-js)",
            "raw_dtype": "float32", "raw_layout": "time-major (n_samples, n_channels)",
            "timestamps_dtype": "float64 (muse-js ms)",
            "preprocess": cfg.to_dict(),
            **(extra_meta or {}),
        }
        self._write_meta()
        self.event("open")

    def _write_meta(self):
        with open(os.path.join(self.dir, "meta.json"), "w", encoding="utf-8") as f:
            json.dump({**self.meta, "n_samples": self.n_samples}, f, ensure_ascii=False, indent=2)

    def event(self, type_: str, **fields):
        self._events.write(json.dumps({"type": type_, "server_time": _now_iso(), **fields}) + "\n")
        self._events.flush()

    def append(self, samples: np.ndarray, timestamps: np.ndarray):
        self._raw.write(np.ascontiguousarray(samples.T, dtype=np.float32).tobytes())
        self._ts.write(np.ascontiguousarray(timestamps, dtype=np.float64).tobytes())
        self._raw.flush()
        self._ts.flush()
        self.n_samples += samples.shape[1]

    def close(self):
        self.event("close", n_samples=self.n_samples)
        self.meta["closed_at"] = _now_iso()
        self._write_meta()
        for f in (self._raw, self._ts, self._events):
            f.close()


def open_recorder(cfg: PreprocessConfig, extra_meta: Optional[dict] = None) -> Optional[EEGRecorder]:
    """Recorder under $EEG_RECORD_DIR, or None (recording disabled / not writable)."""
    root = os.getenv("EEG_RECORD_DIR")
    if not root:
        return None
    try:
        return EEGRecorder(root, cfg, extra_meta)
    except OSError as e:
        print(f"[eeg_stream] recording disabled ({root}): {e}")
        return None


class EEGStream:
    def __init__(self, cfg: PreprocessConfig, recorder: Optional[EEGRecorder] = None):
        self.cfg = cfg
        self.recorder = recorder
        self.n_ch = len(cfg.input_channels)
        self.period_ms = 1000.0 / cfg.input_fs
        self.context_in = int(math.ceil(cfg.context_seconds * cfg.input_fs))
        self.lag_in = int(math.ceil(cfg.lag_seconds * cfg.input_fs))
        # input samples needed before the first window can be produced
        self.need = self.context_in + self.lag_in + cfg.min_input_samples
        self.buf = np.zeros((self.n_ch, 0), dtype=np.float64)
        self.last_ts: Optional[float] = None
        self.first_ts: Optional[float] = None
        # end of the newest window returned by windows(): muse-js ms and sample index in the recording
        self.window_end_ts: Optional[float] = None
        self.window_end_sample: Optional[int] = None
        self.pending_new = 0       # samples received since the last windows() call
        self.total = 0
        self.gaps: List[dict] = []

    @property
    def ready(self) -> bool:
        return self.buf.shape[1] >= self.need

    def push(self, samples, timestamps) -> int:
        """Add a chunk (channels x n, n timestamps). Returns the number of new samples kept."""
        x = np.asarray(samples, dtype=np.float64)
        ts = np.asarray(timestamps, dtype=np.float64)
        if x.ndim != 2 or x.shape[0] != self.n_ch:
            raise ValueError(f"samples must be ({self.n_ch} channels x n), got {x.shape}")
        if ts.ndim != 1 or ts.shape[0] != x.shape[1]:
            raise ValueError(f"timestamps must have one entry per sample ({x.shape[1]}), got {ts.shape}")
        if not np.isfinite(ts).all():
            raise ValueError("timestamps contain non-finite values")
        # muse-js marks a missing electrode reading as NaN; keep the stream finite.
        x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)

        if self.last_ts is not None:
            keep = ts > self.last_ts + 1e-6
            x, ts = x[:, keep], ts[keep]
        if ts.size == 0:
            return 0

        if np.any(np.diff(ts) <= 0):
            order = np.argsort(ts, kind="stable")
            ts, x = ts[order], x[:, order]
            uniq = np.concatenate([[True], np.diff(ts) > 1e-6])
            ts, x = ts[uniq], x[:, uniq]

        # Gaps: timestamp jumps between the previous chunk and this one, or inside this one.
        prev = np.concatenate([[self.last_ts], ts[:-1]]) if self.last_ts is not None else np.concatenate([[ts[0]], ts[:-1]])
        steps = ts - prev
        last_gap_at = None
        for i in np.nonzero(steps > GAP_TOLERANCE_PERIODS * self.period_ms)[0]:
            gap = {"after_ts": float(prev[i]), "next_ts": float(ts[i]),
                   "missing_samples": int(round(steps[i] / self.period_ms)) - 1, "at_sample": self.total + int(i)}
            self.gaps.append(gap)
            if self.recorder:
                self.recorder.event("gap", **gap)
            last_gap_at = int(i)

        if self.recorder:
            self.recorder.append(x, ts)
            self.recorder.event("chunk", first_ts=float(ts[0]), last_ts=float(ts[-1]), n=int(ts.size))
        if last_gap_at is not None:
            # Filter context across a discontinuity would be wrong: keep only what follows the last gap.
            self.buf = x[:, last_gap_at:]
            self.pending_new = 0
            new_after_gap = x.shape[1] - last_gap_at
        else:
            self.buf = np.concatenate([self.buf, x], axis=1)
            new_after_gap = x.shape[1]
        keep_len = self.need + 4 * self.cfg.input_fs  # bounded memory
        if self.buf.shape[1] > keep_len:
            self.buf = self.buf[:, -keep_len:]
        if self.first_ts is None:
            self.first_ts = float(ts[0])
        self.last_ts = float(ts[-1])
        self.total += ts.size
        self.pending_new += new_after_gap
        return int(ts.size)

    def windows(self) -> Optional[np.ndarray]:
        """Model windows covering the samples received since the last call, or None if warming up.

        Returns (k, channels, window_samples) float32, k >= 1: the windows whose ends
        fall within the newly covered span, ending lag_seconds before the newest sample.
        """
        if not self.ready or self.pending_new == 0:
            return None
        cfg = self.cfg
        new_in = min(self.pending_new, self.buf.shape[1] - self.need + cfg.min_input_samples)
        span = self.context_in + self.lag_in + cfg.min_input_samples + max(new_in - 1, 0)
        chunk = self.buf[:, -min(span, self.buf.shape[1]):]
        x = to_model_domain(chunk, cfg)
        lag_model = int(round(self.lag_in * cfg.model_fs / cfg.input_fs))
        if lag_model:
            x = x[:, :-lag_model]
        all_w = slice_windows(x, cfg.window_samples, cfg.window_stride)
        new_model = new_in * cfg.model_fs / float(cfg.input_fs)
        k = max(1, min(len(all_w), int(math.ceil(new_model / cfg.window_stride))))
        w = all_w[-k:]
        if cfg.normalization == "window_zscore":
            w = _window_zscore(w)
        self.pending_new = 0
        self.window_end_ts = self.last_ts - self.lag_in * self.period_ms
        self.window_end_sample = self.total - self.lag_in
        return w.astype(np.float32)

    def status(self) -> dict:
        return {
            "ready": self.ready,
            "buffered_seconds": round(self.buf.shape[1] / self.cfg.input_fs, 2),
            "need_seconds": round(self.need / self.cfg.input_fs, 2),
            "total_samples": self.total,
            "gaps": len(self.gaps),
            "recording_id": self.recorder.recording_id if self.recorder else None,
        }

    def close(self):
        if self.recorder:
            self.recorder.close()
            self.recorder = None
