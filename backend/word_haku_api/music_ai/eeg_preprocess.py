"""EEG preprocessing shared by every inference path (/eeg_emotion/*, /experiment/feedback).

All conversion from the raw Muse stream to model input happens here, driven by a
single `PreprocessConfig`, so that inference reproduces the conditions the
weights were trained under. When the model is retrained, put a
`preprocess.json` next to the weights (EMOTION_MODEL_DIR) or point
EEG_PREPROCESS_CONFIG at one, instead of editing code.

Pipeline (input is channels x time at `input_fs`, channel order `input_channels`,
in microvolts as muse-js emits):
  0. scale by `input_scale` to the training data's unit
  1. reorder channels to `model_channels`
  2. optional band-pass (`bandpass`, Hz) at `input_fs`
  3. resample to `model_fs`
  4. slice windows of `window_samples` (aligned to the most recent sample)
  5. optional per-window z-score (`normalization == "window_zscore"`);
     `"stats"` leaves normalization to EmotionModel's training-set stats
"""
from __future__ import annotations

import json
import math
import os
from dataclasses import asdict, dataclass, field
from fractions import Fraction
from typing import List, Optional, Tuple

import numpy as np

# Muse S2 native stream (muse-js): 256 Hz, channels TP9, AF7, AF8, TP10.
MUSE_INPUT_FS = 256
MUSE_CHANNELS = ("TP9", "AF7", "AF8", "TP10")


@dataclass(frozen=True)
class PreprocessConfig:
    name: str
    input_fs: int = MUSE_INPUT_FS
    input_channels: Tuple[str, ...] = MUSE_CHANNELS
    # Model input channel order, expressed with the Muse electrodes that feed each slot.
    model_channels: Tuple[str, ...] = MUSE_CHANNELS
    model_fs: int = MUSE_INPUT_FS
    window_samples: int = 512
    window_stride: int = 512
    bandpass: Optional[Tuple[float, float]] = None
    normalization: str = "window_zscore"  # "stats" | "window_zscore" | "none"
    # Multiplier from muse-js microvolts to the training data's unit. Matters only
    # when normalization == "stats" (window_zscore is scale-invariant).
    input_scale: float = 1.0
    # Streaming (EEGStream) only. Training filtered whole 1-min trials with a
    # zero-phase filter, so every window had signal on both sides. Live data has no
    # future, so the stream filters `filter_context_seconds` of history and infers
    # on the window ending `filter_lag_seconds` before the newest sample, away from
    # the filter's edge transient. None -> 4.0 s / 1.0 s with a band-pass, 0 without.
    filter_context_seconds: Optional[float] = None
    filter_lag_seconds: Optional[float] = None
    notes: str = field(default="", compare=False)

    @property
    def window_seconds(self) -> float:
        return self.window_samples / float(self.model_fs)

    @property
    def min_input_samples(self) -> int:
        """Fewest input-rate samples that yield one full model window."""
        return int(math.ceil(self.window_samples * self.input_fs / float(self.model_fs)))

    @property
    def context_seconds(self) -> float:
        if self.filter_context_seconds is not None:
            return float(self.filter_context_seconds)
        return 4.0 if self.bandpass is not None else 0.0

    @property
    def lag_seconds(self) -> float:
        if self.filter_lag_seconds is not None:
            return float(self.filter_lag_seconds)
        return 1.0 if self.bandpass is not None else 0.0

    def to_dict(self) -> dict:
        d = asdict(self)
        d["window_seconds"] = self.window_seconds
        d["min_input_samples"] = self.min_input_samples
        d["context_seconds"] = self.context_seconds
        d["lag_seconds"] = self.lag_seconds
        return d


# Conditions the current prod_Mamba_Bi_4ch_* weights were trained under:
# MEEG sample_N.dat is raw 1000 Hz (59900 samples per 1-min trial), the 4CH files
# keep channels in the order AF3, AF4, T7, T8 with no filtering/downsampling, and
# training sliced 100-sample windows (= 0.1 s at 1000 Hz) with stride 100 and
# normalized with training-set per-channel mean/std (the *_stats.joblib files).
# AF3/AF4/T7/T8 are fed by the nearest Muse electrodes AF7/AF8/TP9/TP10.
# The *_stats.joblib (mean ~0, std ~0.01) show MEEG values are in millivolts
# (std 0.01 mV = 10 uV), while muse-js emits microvolts -> input_scale 1e-3.
LEGACY_MEEG_RAW1000 = PreprocessConfig(
    name="meeg-raw1000-af3af4t7t8-0.1s",
    model_channels=("AF7", "AF8", "TP9", "TP10"),
    model_fs=1000,
    window_samples=100,
    window_stride=100,
    bandpass=None,
    normalization="stats",
    input_scale=1e-3,
    notes="Matches current prod weights (trained on unfiltered 1000 Hz MEEG in mV, 0.1 s windows).",
)

DEFAULT_CONFIG = LEGACY_MEEG_RAW1000

_cached: Optional[PreprocessConfig] = None


def _config_from_dict(d: dict) -> PreprocessConfig:
    kwargs = {k: d[k] for k in PreprocessConfig.__dataclass_fields__ if k in d}
    for key in ("input_channels", "model_channels"):
        if key in kwargs:
            kwargs[key] = tuple(kwargs[key])
    if kwargs.get("bandpass") is not None:
        kwargs["bandpass"] = tuple(float(f) for f in kwargs["bandpass"])
    kwargs.setdefault("name", "custom")
    cfg = PreprocessConfig(**kwargs)
    validate_config(cfg)
    return cfg


def validate_config(cfg: PreprocessConfig) -> None:
    missing = [ch for ch in cfg.model_channels if ch not in cfg.input_channels]
    if missing:
        raise ValueError(f"model_channels {missing} not present in input_channels {cfg.input_channels}")
    if cfg.normalization not in ("stats", "window_zscore", "none"):
        raise ValueError(f"unknown normalization: {cfg.normalization!r}")
    if cfg.window_samples <= 0 or cfg.window_stride <= 0:
        raise ValueError("window_samples and window_stride must be positive")
    if cfg.context_seconds < 0 or cfg.lag_seconds < 0:
        raise ValueError("filter_context_seconds and filter_lag_seconds must be >= 0")
    if cfg.bandpass is not None:
        lo, hi = cfg.bandpass
        if not (0 < lo < hi < cfg.input_fs / 2):
            raise ValueError(f"bandpass {cfg.bandpass} must satisfy 0 < low < high < input_fs/2")


def _config_path() -> Optional[str]:
    explicit = os.getenv("EEG_PREPROCESS_CONFIG")
    if explicit:
        return explicit
    model_dir = os.getenv("EMOTION_MODEL_DIR")
    if model_dir:
        candidate = os.path.join(model_dir, "preprocess.json")
        if os.path.isfile(candidate):
            return candidate
    return None


def get_preprocess_config(reload: bool = False) -> PreprocessConfig:
    """Config from EEG_PREPROCESS_CONFIG / $EMOTION_MODEL_DIR/preprocess.json, else DEFAULT_CONFIG."""
    global _cached
    if _cached is not None and not reload:
        return _cached
    path = _config_path()
    if path:
        with open(path, "r", encoding="utf-8") as f:
            _cached = _config_from_dict(json.load(f))
        print(f"[eeg_preprocess] loaded config '{_cached.name}' from {path}")
    else:
        _cached = DEFAULT_CONFIG
        print(f"[eeg_preprocess] using built-in config '{_cached.name}'")
    return _cached


def _channel_indices(cfg: PreprocessConfig) -> List[int]:
    return [cfg.input_channels.index(ch) for ch in cfg.model_channels]


def _bandpass(x: np.ndarray, fs: int, band: Tuple[float, float]) -> np.ndarray:
    from scipy.signal import butter, sosfiltfilt

    sos = butter(4, band, btype="band", fs=fs, output="sos")
    # sosfiltfilt needs more samples than its default padlen; shorten padding for short chunks.
    padlen = min(3 * (2 * len(sos) + 1), x.shape[-1] - 1)
    return sosfiltfilt(sos, x, axis=-1, padlen=max(padlen, 0))


def _resample(x: np.ndarray, src_fs: int, dst_fs: int) -> np.ndarray:
    """Resample (channels, time). Upsampling uses linear interpolation (no edge
    ringing on short chunks); downsampling uses polyphase filtering (anti-aliased)."""
    if src_fs == dst_fs:
        return x
    n_src = x.shape[-1]
    n_dst = int(round(n_src * dst_fs / float(src_fs)))
    if n_dst <= 0:
        return x[..., :0]
    if dst_fs > src_fs:
        t_src = np.arange(n_src) / float(src_fs)
        t_dst = np.arange(n_dst) / float(dst_fs)
        return np.stack([np.interp(t_dst, t_src, ch) for ch in x], axis=0)
    from scipy.signal import resample_poly

    ratio = Fraction(dst_fs, src_fs).limit_denominator(1000)
    return resample_poly(x, ratio.numerator, ratio.denominator, axis=-1)


def to_model_domain(samples: np.ndarray, cfg: Optional[PreprocessConfig] = None) -> np.ndarray:
    """(input channels, time @ input_fs) -> (model channels, time @ model_fs)."""
    cfg = cfg or get_preprocess_config()
    x = np.asarray(samples, dtype=np.float64)
    if x.ndim != 2:
        raise ValueError("samples must be a 2D array (channels x time)")
    if x.shape[0] != len(cfg.input_channels):
        raise ValueError(f"expected {len(cfg.input_channels)} input channels {cfg.input_channels}, got {x.shape[0]}")
    x = x[_channel_indices(cfg), :] * cfg.input_scale
    if cfg.bandpass is not None:
        x = _bandpass(x, cfg.input_fs, cfg.bandpass)
    return _resample(x, cfg.input_fs, cfg.model_fs)


def slice_windows(x: np.ndarray, window: int, stride: int) -> np.ndarray:
    """(channels, time) -> (n, channels, window), windows aligned to the latest sample."""
    total = x.shape[-1]
    if total < window:
        raise ValueError(f"not enough samples ({total}) for one window of {window}")
    starts = list(range(total - window, -1, -stride))[::-1]
    return np.stack([x[:, s:s + window] for s in starts], axis=0)


def _window_zscore(windows: np.ndarray) -> np.ndarray:
    mean = windows.mean(axis=-1, keepdims=True)
    std = windows.std(axis=-1, keepdims=True)
    return (windows - mean) / (std + 1e-6)


def prepare_windows(samples: np.ndarray, cfg: Optional[PreprocessConfig] = None,
                    stride: Optional[int] = None) -> np.ndarray:
    """Raw Muse chunk (channels x time @ input_fs) -> model-ready windows (n, channels, window_samples).

    `stride` is in model-rate samples; defaults to cfg.window_stride (the training stride).
    """
    cfg = cfg or get_preprocess_config()
    x = to_model_domain(samples, cfg)
    windows = slice_windows(x, cfg.window_samples, stride or cfg.window_stride)
    if cfg.normalization == "window_zscore":
        windows = _window_zscore(windows)
    return windows.astype(np.float32)
