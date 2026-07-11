"""Speaker-identity embeddings.

Default backend is Resemblyzer (lightweight, CPU, 256-d L2-normalized embeddings).
Embeddings drive two things:
  - the critic's primary metric (cosine between generated audio and reference centroid),
  - enrollment outlier detection (a new clip far from the centroid is likely a
    different speaker or too noisy).

The heavy import is deferred so the package imports without the model installed.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity, robust to non-normalized inputs."""
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na == 0 or nb == 0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def centroid(embeddings: list[np.ndarray]) -> np.ndarray:
    """Mean embedding, L2-renormalized. Represents the voice's identity."""
    if not embeddings:
        raise ValueError("No embeddings to average.")
    m = np.mean(np.stack(embeddings), axis=0)
    n = np.linalg.norm(m)
    return m / n if n > 0 else m


class SpeakerEncoder:
    """Wraps Resemblyzer's VoiceEncoder (lazy-loaded)."""

    def __init__(self, device: str = "cpu"):
        self.device = device
        self._encoder = None

    def _ensure(self):
        if self._encoder is None:
            from resemblyzer import VoiceEncoder

            self._encoder = VoiceEncoder(device=self.device)
        return self._encoder

    def embed_file(self, path: str | Path) -> np.ndarray:
        from resemblyzer import preprocess_wav

        enc = self._ensure()
        wav = preprocess_wav(str(path))
        return enc.embed_utterance(wav)

    def embed_files(self, paths: list[str | Path]) -> list[np.ndarray]:
        return [self.embed_file(p) for p in paths]

    def centroid_of(self, paths: list[str | Path]) -> np.ndarray:
        return centroid(self.embed_files(paths))
