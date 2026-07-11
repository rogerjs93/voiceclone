"""Prosody / cadence feature extraction.

Honest scope: for arbitrary (non-matching) text we can only compare *distributional*
prosody — pitch statistics, energy, speaking rate, pause ratio — not a time-aligned
contour. That is enough to penalize a clone that is, e.g., far too fast or flat.

Uses librosa only (pyin for f0) to stay dependency-light; pyworld is optional and not
required here.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import librosa
import numpy as np


@dataclass
class ProsodyFeatures:
    f0_mean: float        # mean voiced pitch (Hz)
    f0_std: float         # pitch variation (Hz)
    f0_range: float       # voiced p95 - p5 (Hz)
    voiced_ratio: float   # fraction of frames that are voiced
    energy_mean: float    # mean RMS
    energy_std: float     # RMS variation
    pause_ratio: float    # fraction of low-energy ("pause") frames
    speaking_rate: float  # voiced frames per second (rough rate proxy)

    def as_dict(self) -> dict:
        return asdict(self)


def extract_prosody(y: np.ndarray, sr: int) -> ProsodyFeatures:
    """Extract distributional prosody features from a mono signal."""
    if y.size == 0:
        return ProsodyFeatures(0, 0, 0, 0, 0, 0, 1.0, 0)

    duration = y.size / sr
    hop = 256

    # Pitch via probabilistic YIN (voiced/unvoiced + f0).
    try:
        f0, voiced_flag, _ = librosa.pyin(
            y, sr=sr, fmin=65, fmax=400, hop_length=hop
        )
    except Exception:
        f0 = np.full(1, np.nan)
        voiced_flag = np.zeros(1, dtype=bool)

    voiced = f0[~np.isnan(f0)] if f0 is not None else np.array([])
    voiced_ratio = float(np.mean(voiced_flag)) if voiced_flag.size else 0.0
    if voiced.size:
        f0_mean = float(np.mean(voiced))
        f0_std = float(np.std(voiced))
        f0_range = float(np.percentile(voiced, 95) - np.percentile(voiced, 5))
    else:
        f0_mean = f0_std = f0_range = 0.0

    # Energy.
    rms = librosa.feature.rms(y=y, hop_length=hop)[0]
    energy_mean = float(np.mean(rms)) if rms.size else 0.0
    energy_std = float(np.std(rms)) if rms.size else 0.0

    # Pause ratio: frames well below the median energy.
    thresh = 0.15 * (np.median(rms) if rms.size else 0.0)
    pause_ratio = float(np.mean(rms < thresh)) if rms.size else 1.0

    # Rough speaking-rate proxy: voiced frames per second.
    voiced_frames = int(np.sum(voiced_flag)) if voiced_flag.size else 0
    speaking_rate = voiced_frames / duration if duration > 0 else 0.0

    return ProsodyFeatures(
        f0_mean=round(f0_mean, 2),
        f0_std=round(f0_std, 2),
        f0_range=round(f0_range, 2),
        voiced_ratio=round(voiced_ratio, 3),
        energy_mean=round(energy_mean, 5),
        energy_std=round(energy_std, 5),
        pause_ratio=round(pause_ratio, 3),
        speaking_rate=round(speaking_rate, 2),
    )


def extract_prosody_file(path: str, sr: int = 24000) -> ProsodyFeatures:
    y, _sr = librosa.load(path, sr=sr, mono=True)
    return extract_prosody(y, sr)


def prosody_distance(a: ProsodyFeatures, b: ProsodyFeatures) -> float:
    """Normalized prosody distance in [0, 1] (0 = identical).

    Each component is a relative difference clipped to [0, 1], then averaged.
    Pitch and rate dominate perceived cadence, so they carry more weight.
    """
    def rel(x: float, y: float, scale: float) -> float:
        return min(abs(x - y) / scale, 1.0)

    comps = [
        (rel(a.f0_mean, b.f0_mean, 80.0), 0.30),       # ~80Hz spans a lot of pitch
        (rel(a.f0_std, b.f0_std, 40.0), 0.15),
        (rel(a.speaking_rate, b.speaking_rate, 40.0), 0.25),
        (rel(a.pause_ratio, b.pause_ratio, 0.5), 0.15),
        (rel(a.voiced_ratio, b.voiced_ratio, 0.5), 0.15),
    ]
    return float(sum(d * w for d, w in comps))
