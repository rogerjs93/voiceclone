"""The critic: turn a generated clip into a single quality score.

Composite = weighted sum of three sub-metrics (weights in config.CriticWeights):
  - speaker similarity   : cosine(generated embedding, reference centroid)   [higher=better]
  - intelligibility      : 1 - WER(ASR(generated), target text)              [higher=better]
  - prosody match        : 1 - prosody_distance(generated, reference)        [higher=better]

If a sub-metric can't be computed (e.g. no reference prosody supplied), its weight is
redistributed across the remaining metrics so the composite stays in [0, 1].
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .config import Config
from .prosody import ProsodyFeatures, extract_prosody_file, prosody_distance
from .speaker import SpeakerEncoder, cosine
from .text_metrics import wer


class ASR:
    """Lazy faster-whisper transcriber (CPU/int8 by default to spare VRAM)."""

    def __init__(self, model_size: str = "base", device: str = "cpu", compute_type: str = "int8"):
        self.model_size = model_size
        self.device = device
        self.compute_type = compute_type
        self._model = None

    def _ensure(self):
        if self._model is None:
            from faster_whisper import WhisperModel

            self._model = WhisperModel(
                self.model_size, device=self.device, compute_type=self.compute_type
            )
        return self._model

    def transcribe(self, path: str, language: str | None = None) -> str:
        model = self._ensure()
        segments, _info = model.transcribe(str(path), language=language, beam_size=1)
        return " ".join(seg.text for seg in segments).strip()


@dataclass
class CriticScore:
    composite: float
    speaker_sim: float
    wer: float | None
    intelligibility: float | None
    prosody_dist: float | None
    transcript: str | None

    def summary(self) -> str:
        parts = [f"composite={self.composite:.3f}", f"speaker={self.speaker_sim:.3f}"]
        if self.intelligibility is not None:
            parts.append(f"intel={self.intelligibility:.3f} (wer={self.wer:.2f})")
        if self.prosody_dist is not None:
            parts.append(f"prosody={1 - self.prosody_dist:.3f}")
        return "  ".join(parts)


class Critic:
    def __init__(self, config: Config, speaker_encoder: SpeakerEncoder | None = None,
                 asr: ASR | None = None):
        self.config = config
        self.speaker = speaker_encoder or SpeakerEncoder(device=config.speaker_device)
        self.asr = asr or ASR(
            model_size=config.asr_model,
            device=config.asr_device,
            compute_type=config.asr_compute_type,
        )

    def score(
        self,
        generated_wav: str,
        text: str | None,
        reference_centroid: np.ndarray,
        reference_prosody: ProsodyFeatures | None = None,
        language: str | None = None,
    ) -> CriticScore:
        w = self.config.critic
        components: list[tuple[float, float]] = []  # (value in [0,1], weight)

        # Speaker similarity (always available). Map cosine [-1,1] -> [0,1].
        gen_embed = self.speaker.embed_file(generated_wav)
        speaker_sim = cosine(gen_embed, reference_centroid)
        components.append(((speaker_sim + 1.0) / 2.0, w.speaker))

        # Intelligibility (needs target text).
        transcript = wer_val = intel = None
        if text:
            transcript = self.asr.transcribe(generated_wav, language=language)
            wer_val = wer(text, transcript)
            intel = max(0.0, 1.0 - wer_val)
            components.append((intel, w.intelligibility))

        # Prosody match (needs a reference exemplar).
        prosody_dist = None
        if reference_prosody is not None:
            gen_prosody = extract_prosody_file(generated_wav, sr=self.config.audio.sample_rate)
            prosody_dist = prosody_distance(gen_prosody, reference_prosody)
            components.append((1.0 - prosody_dist, w.prosody))

        total_w = sum(weight for _, weight in components) or 1.0
        composite = sum(val * weight for val, weight in components) / total_w

        return CriticScore(
            composite=round(composite, 4),
            speaker_sim=round(speaker_sim, 4),
            wer=round(wer_val, 4) if wer_val is not None else None,
            intelligibility=round(intel, 4) if intel is not None else None,
            prosody_dist=round(prosody_dist, 4) if prosody_dist is not None else None,
            transcript=transcript,
        )
