"""Reconstruction distance — the per-audio error signal for the Level-1 optimizer.

Each reference clip is turned into its *own* ground truth: we ASR-transcribe it, ask the
clone to speak that same transcript, and measure how close the clone's rendering is to the
real clip. Because the words match, this is a genuine reconstruction error (not just a
distributional comparison), and it can be time-aligned.

Two terms (both higher = better, in [0,1]):
  - speaker term : cosine(synth, reference) identity match
  - mel term     : 1 - normalized DTW cost between log-mel spectrograms (timbre + how
                   phonemes are realized; DTW absorbs timing differences)

The mel scale is calibrated per-run from the baseline so the two terms are comparable.
F0/cadence is a planned third term (the words align, so a true contour DTW is possible).
"""
from __future__ import annotations

import librosa
import numpy as np

from .speaker import SpeakerEncoder, cosine


def log_mel(path: str, sr: int = 22050, n_mels: int = 80) -> np.ndarray:
    y, _ = librosa.load(path, sr=sr, mono=True)
    if y.size == 0:
        return np.zeros((1, n_mels), dtype=np.float32)
    S = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=n_mels, hop_length=256)
    return librosa.power_to_db(S + 1e-10).T.astype(np.float32)   # [T, n_mels]


def mel_dtw_cost(mel_a: np.ndarray, mel_b: np.ndarray) -> float:
    """Average per-step DTW cost between two log-mel sequences ([T, n_mels])."""
    if len(mel_a) < 2 or len(mel_b) < 2:
        return float("inf")
    D, wp = librosa.sequence.dtw(X=mel_a.T, Y=mel_b.T, metric="euclidean")
    return float(D[-1, -1] / max(len(wp), 1))


class ReconScorer:
    """Caches reference features so each candidate eval only processes the synth side."""

    def __init__(self, speaker: SpeakerEncoder, sr: int = 22050,
                 alpha: float = 0.6, beta: float = 0.4):
        self.speaker = speaker
        self.sr = sr
        self.alpha = alpha            # speaker-identity weight
        self.beta = beta              # mel-reconstruction weight
        self.mel_scale = 1.0          # calibrated from baseline (set_mel_scale)
        self._ref_embed: dict[str, np.ndarray] = {}
        self._ref_mel: dict[str, np.ndarray] = {}

    def prepare_reference(self, ref_path: str) -> None:
        self._ref_embed[ref_path] = self.speaker.embed_file(ref_path)
        self._ref_mel[ref_path] = log_mel(ref_path, self.sr)

    def raw(self, synth_path: str, ref_path: str) -> tuple[float, float]:
        """(speaker_cosine, mel_dtw_cost) for one synth/reference pair."""
        spk_cos = cosine(self.speaker.embed_file(synth_path), self._ref_embed[ref_path])
        mel_cost = mel_dtw_cost(log_mel(synth_path, self.sr), self._ref_mel[ref_path])
        return spk_cos, mel_cost

    def set_mel_scale(self, baseline_mel_costs: list[float]) -> None:
        """Calibrate so the baseline mel term sits near 0.5 (comparable to speaker term)."""
        finite = [c for c in baseline_mel_costs if np.isfinite(c)]
        self.mel_scale = max(2.0 * float(np.mean(finite)), 1e-6) if finite else 1.0

    def score(self, spk_cos: float, mel_cost: float) -> float:
        spk_term = (spk_cos + 1.0) / 2.0
        mel_term = max(0.0, 1.0 - min(mel_cost / self.mel_scale, 1.0)) if np.isfinite(mel_cost) else 0.0
        return self.alpha * spk_term + self.beta * mel_term
