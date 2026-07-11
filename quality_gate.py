"""Quality gate for reference clips.

A clip only improves a clone if it is clean. This module computes cheap, robust
acceptability signals (duration, clipping, SNR estimate, speech ratio) and returns a
usability score plus accept/reject with human-readable reasons. It does NOT decide
whether the clip helps the *clone* — that is the selector's job (it actually measures
generation quality with/without the clip).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import librosa
import numpy as np

from .config import AudioConfig


@dataclass
class QualityReport:
    accept: bool
    score: float            # usability in [0, 1]
    duration_s: float
    snr_db: float
    clipping_pct: float
    speech_ratio: float
    reasons: list[str] = field(default_factory=list)

    def summary(self) -> str:
        verdict = "OK" if self.accept else "REJECT"
        s = (f"[{verdict}] score={self.score:.2f} dur={self.duration_s:.1f}s "
             f"snr={self.snr_db:.1f}dB clip={self.clipping_pct:.2f}% "
             f"speech={self.speech_ratio:.0%}")
        if self.reasons:
            s += "  (" + "; ".join(self.reasons) + ")"
        return s


# Acceptance thresholds (kept here, near the logic they govern).
_MIN_SNR_DB = 12.0
_MAX_CLIP_PCT = 1.0          # percent of samples at/over full scale
_MIN_SPEECH_RATIO = 0.4


def assess_clip(path: str, cfg: AudioConfig) -> QualityReport:
    y, sr = librosa.load(str(path), sr=cfg.sample_rate, mono=True)
    reasons: list[str] = []

    if y.size == 0:
        return QualityReport(False, 0.0, 0.0, 0.0, 100.0, 0.0, ["empty audio"])

    duration = y.size / sr

    # Clipping.
    clipping_pct = 100.0 * float(np.mean(np.abs(y) >= 0.99))

    # Frame energies for SNR + speech ratio.
    rms = librosa.feature.rms(y=y, hop_length=256)[0]
    rms = rms[rms > 0]
    if rms.size:
        noise = float(np.percentile(rms, 10))
        signal = float(np.percentile(rms, 90))
        snr_db = 20.0 * np.log10(signal / noise) if noise > 0 else 60.0
        speech_thresh = 0.15 * np.median(rms)
        speech_ratio = float(np.mean(rms > speech_thresh))
    else:
        snr_db, speech_ratio = 0.0, 0.0

    # Verdict.
    if duration < cfg.min_duration_s:
        reasons.append(f"too short (<{cfg.min_duration_s}s)")
    if clipping_pct > _MAX_CLIP_PCT:
        reasons.append(f"clipping {clipping_pct:.1f}%")
    if snr_db < _MIN_SNR_DB:
        reasons.append(f"low SNR ({snr_db:.1f}dB)")
    if speech_ratio < _MIN_SPEECH_RATIO:
        reasons.append(f"little speech ({speech_ratio:.0%})")
    accept = not reasons

    # Usability score: blend normalized sub-signals (only meaningful when accepted,
    # but always reported).
    snr_n = float(np.clip((snr_db - _MIN_SNR_DB) / 25.0, 0.0, 1.0))
    clip_n = float(np.clip(1.0 - clipping_pct / _MAX_CLIP_PCT, 0.0, 1.0))
    speech_n = float(np.clip(speech_ratio, 0.0, 1.0))
    score = round(0.5 * snr_n + 0.2 * clip_n + 0.3 * speech_n, 3)

    return QualityReport(
        accept=accept,
        score=score,
        duration_s=round(duration, 2),
        snr_db=round(snr_db, 1),
        clipping_pct=round(clipping_pct, 3),
        speech_ratio=round(speech_ratio, 3),
        reasons=reasons,
    )
