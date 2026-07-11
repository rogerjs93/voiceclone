"""Generation feedback loop (the critic-in-the-loop optimizer).

Realizes the diagram's "generate -> compare -> adjust -> regenerate" as a small
black-box search over XTTS inference parameters (no model retraining): generate a few
candidates, score each with the critic, keep the best. Candidate count is kept small to
fit a 4GB card.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .config import Config, OUTPUTS_DIR
from .critic import Critic, CriticScore
from .generate import XTTSGenerator
from .library import Library
from .prosody import extract_prosody_file
from .speaker import SpeakerEncoder, centroid

# Small, hardware-friendly search space layered on top of the configured defaults.
_SEARCH_SPACE = {
    "temperature": [0.65, 0.75, 0.85],
    "repetition_penalty": [2.0, 5.0],
}


@dataclass
class Candidate:
    params: dict
    out_path: Path
    score: CriticScore

    def summary(self) -> str:
        p = ", ".join(f"{k}={v}" for k, v in self.params.items())
        return f"[{self.score.composite:.3f}] {p}  ({self.score.summary()})"


@dataclass
class OptimizeResult:
    best: Candidate
    baseline: Candidate
    candidates: list[Candidate]

    def improved(self) -> bool:
        return self.best.score.composite >= self.baseline.score.composite


def _param_grid(max_candidates: int) -> list[dict]:
    keys = list(_SEARCH_SPACE)
    combos = [dict(zip(keys, vals)) for vals in itertools.product(*_SEARCH_SPACE.values())]
    return combos[:max_candidates]


class Optimizer:
    def __init__(self, config: Config, library: Library,
                 generator: XTTSGenerator | None = None,
                 critic: Critic | None = None,
                 speaker_encoder: SpeakerEncoder | None = None):
        self.cfg = config
        self.lib = library
        self.speaker = speaker_encoder or SpeakerEncoder(device=config.speaker_device)
        self.generator = generator or XTTSGenerator(config)
        self.critic = critic or Critic(config, speaker_encoder=self.speaker)

    def optimize(self, voice_id: str, text: str, max_candidates: int = 4,
                 language: str | None = None) -> OptimizeResult:
        ref_paths = self.lib.active_paths(voice_id)
        if not ref_paths:
            raise ValueError(f"No active reference clips for voice '{voice_id}'.")
        language = language or self.cfg.xtts.language

        cset = centroid(self.speaker.embed_files(ref_paths))
        try:
            ref_prosody = extract_prosody_file(ref_paths[0], sr=self.cfg.audio.sample_rate)
        except Exception:
            ref_prosody = None
        refs = [Path(p) for p in ref_paths]

        def run(params: dict, tag: str) -> Candidate:
            out = OUTPUTS_DIR / f"_opt_{voice_id}_{tag}.wav"
            self.generator.synthesize(
                text=text, speaker_wavs=refs, out_path=out,
                language=language, param_overrides=params,
            )
            score = self.critic.score(
                generated_wav=str(out), text=text, reference_centroid=cset,
                reference_prosody=ref_prosody, language=language,
            )
            return Candidate(params=params, out_path=out, score=score)

        # Baseline = configured defaults.
        baseline = run({}, "baseline")
        candidates = [baseline]
        for i, params in enumerate(_param_grid(max_candidates)):
            candidates.append(run(params, f"c{i}"))

        best = max(candidates, key=lambda c: c.score.composite)
        return OptimizeResult(best=best, baseline=baseline, candidates=candidates)
