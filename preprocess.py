"""Reference-clip preprocessing: resample to mono @ target rate, trim leading/
trailing silence, loudness-normalize. Output is a clean WAV ready for XTTS
conditioning.

Kept dependency-light: silence trimming uses librosa (energy-based) rather than a
neural VAD, which is adequate for short reference clips. Loudness normalization
uses pyloudnorm when available and falls back to peak normalization otherwise.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

from .config import AudioConfig


@dataclass
class ClipInfo:
    """Result of preprocessing one clip."""
    path: Path
    sample_rate: int
    duration_s: float
    peak: float
    loudness_lufs: float | None  # None if pyloudnorm unavailable


def _normalize_loudness(y: np.ndarray, sr: int, target_lufs: float) -> tuple[np.ndarray, float | None]:
    """Loudness-normalize to target LUFS; fall back to peak normalization."""
    try:
        import pyloudnorm as pyln

        meter = pyln.Meter(sr)
        loudness = float(meter.integrated_loudness(y))
        if np.isfinite(loudness):
            y = pyln.normalize.loudness(y, loudness, target_lufs)
        # guard against clipping introduced by the gain change
        peak = float(np.max(np.abs(y))) if y.size else 0.0
        if peak > 1.0:
            y = y / peak
        return y.astype(np.float32), loudness
    except Exception:
        peak = float(np.max(np.abs(y))) if y.size else 0.0
        if peak > 0:
            y = 0.95 * y / peak
        return y.astype(np.float32), None


def preprocess_clip(in_path: str | Path, out_path: str | Path, cfg: AudioConfig) -> ClipInfo:
    """Load, mono-resample, trim silence, loudness-normalize, write WAV."""
    in_path, out_path = Path(in_path), Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    y, sr = librosa.load(str(in_path), sr=cfg.sample_rate, mono=True)
    if y.size == 0:
        raise ValueError(f"Empty/undecodable audio: {in_path}")

    y, _ = librosa.effects.trim(y, top_db=cfg.trim_top_db)

    # Cap excessively long clips (keep the leading portion).
    max_samples = int(cfg.max_duration_s * sr)
    if y.size > max_samples:
        y = y[:max_samples]

    y, loudness = _normalize_loudness(y, sr, cfg.target_lufs)

    sf.write(str(out_path), y, sr, subtype="PCM_16")
    return ClipInfo(
        path=out_path,
        sample_rate=sr,
        duration_s=round(y.size / sr, 3),
        peak=round(float(np.max(np.abs(y))) if y.size else 0.0, 4),
        loudness_lufs=round(loudness, 2) if loudness is not None else None,
    )
