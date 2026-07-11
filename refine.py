"""Level-1 reconstruction optimizer — *true* per-audio improvement on a frozen model.

Idea (see reconstruct.py): each reference clip becomes its own ground truth via its ASR
transcript. We then search, gradient-free, for the **per-clip conditioning weights** and a
few **inference params** that minimize the reconstruction error across all clips — i.e. the
recipe that best reproduces the speaker's own recordings. The result is persisted as a
per-voice "recipe" that `synth` then uses.

This fits a 4GB card because it is forward-passes only (no backprop): each candidate eval is
one short synthesis per clip. Cost scales as (1 + budget) * n_clips syntheses, so keep the
budget modest.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .config import Config, OUTPUTS_DIR, RECIPES_DIR
from .critic import ASR, Critic
from .generate import XTTSGenerator
from .library import Library
from .prosody import extract_prosody_file
from .reconstruct import ReconScorer
from .speaker import SpeakerEncoder, centroid

_MAX_CLIPS = 6            # cap clips considered (bounds per-eval cost)
_GPT_COND_LEN = 6


def recipe_path(voice_id: str) -> Path:
    return RECIPES_DIR / f"{voice_id}.json"


def load_recipe(voice_id: str) -> dict | None:
    p = recipe_path(voice_id)
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return None


@dataclass
class RefineResult:
    voice_id: str
    n_clips: int
    baseline_obj: float
    best_obj: float
    weights: dict          # filename -> weight
    params: dict
    recipe_file: str
    critic_before: float | None = None
    critic_after: float | None = None
    progression: list[float] = field(default_factory=list)

    def summary(self) -> str:
        s = (f"{self.voice_id}: reconstruction {self.baseline_obj:.4f} -> "
             f"{self.best_obj:.4f} over {self.n_clips} clip(s)")
        if self.critic_before is not None and self.critic_after is not None:
            s += f"  |  critic {self.critic_before:.3f} -> {self.critic_after:.3f}"
        wt = ", ".join(f"{fn}={w:.2f}" for fn, w in self.weights.items())
        s += f"\n  weights: {wt}\n  params:  {self.params}\n  saved:   {self.recipe_file}"
        return s


class Refiner:
    def __init__(self, config: Config, library: Library,
                 generator: XTTSGenerator | None = None,
                 speaker_encoder: SpeakerEncoder | None = None,
                 asr: ASR | None = None):
        self.cfg = config
        self.lib = library
        self.speaker = speaker_encoder or SpeakerEncoder(device=config.speaker_device)
        self.gen = generator or XTTSGenerator(config)
        self.asr = asr or ASR(model_size=config.asr_model, device=config.asr_device,
                              compute_type=config.asr_compute_type)

    # --- param helpers -------------------------------------------------------
    def _base_params(self) -> dict:
        x = self.cfg.xtts
        return {"temperature": x.temperature,
                "repetition_penalty": x.repetition_penalty,
                "speed": x.speed}

    @staticmethod
    def _perturb(weights: np.ndarray, params: dict, rng) -> tuple[np.ndarray, dict]:
        w = weights * np.exp(rng.normal(0, 0.4, size=weights.shape))
        w = w / w.sum()
        p = {
            "temperature": float(np.clip(params["temperature"] + rng.normal(0, 0.07), 0.5, 0.9)),
            "repetition_penalty": float(np.clip(
                params["repetition_penalty"] * np.exp(rng.normal(0, 0.2)), 2.0, 10.0)),
            "speed": float(np.clip(params["speed"] + rng.normal(0, 0.04), 0.9, 1.1)),
        }
        return w, p

    # --- main ----------------------------------------------------------------
    def refine(self, voice_id: str, budget: int = 6, val_text: str | None = None,
               language: str | None = None, seed: int = 0) -> RefineResult:
        language = language or self.cfg.xtts.language
        rng = np.random.default_rng(seed)

        rows = self.lib.clips(voice_id, active_only=True) or self.lib.clips(voice_id)
        rows = sorted(rows, key=lambda r: r.usability, reverse=True)[:_MAX_CLIPS]
        if not rows:
            raise ValueError(f"No clips for voice '{voice_id}'.")
        paths = [r.path for r in rows]
        names = [r.filename for r in rows]
        n = len(paths)

        # Precompute per-clip latents, transcripts, and reference features.
        latents = [self.gen.clip_conditioning(p, gpt_cond_len=_GPT_COND_LEN) for p in paths]
        transcripts = [self.asr.transcribe(p, language=language) for p in paths]
        scorer = ReconScorer(self.speaker)
        for p in paths:
            scorer.prepare_reference(p)

        def evaluate(weights: np.ndarray, params: dict) -> tuple[float, list[float]]:
            """Synthesize each clip's transcript from weighted conditioning; return
            (mean reconstruction score, per-clip mel costs)."""
            gpt, spk = self.gen.combine_conditioning(latents, weights)
            spk_coses, mel_costs = [], []
            for i in range(n):
                if not transcripts[i]:
                    continue
                tmp = OUTPUTS_DIR / f"_rec_{voice_id}_{i}.wav"
                self.gen.synthesize_from_conditioning(
                    transcripts[i], gpt, spk, tmp, language=language, param_overrides=params)
                sc, mc = scorer.raw(str(tmp), paths[i])
                spk_coses.append(sc)
                mel_costs.append(mc)
            if not mel_costs:
                return 0.0, []
            score = float(np.mean([scorer.score(sc, mc)
                                   for sc, mc in zip(spk_coses, mel_costs)]))
            return score, mel_costs

        # Baseline: uniform weights + default params (calibrates the mel scale first).
        w_uniform = np.ones(n) / n
        base_params = self._base_params()
        _, base_mel = evaluate(w_uniform, base_params)
        scorer.set_mel_scale(base_mel)
        base_obj, _ = evaluate(w_uniform, base_params)

        best_w, best_p, best_obj = w_uniform.copy(), dict(base_params), base_obj
        progression = [base_obj]
        for _ in range(max(0, budget)):
            cw, cp = self._perturb(best_w, best_p, rng)
            obj, _ = evaluate(cw, cp)
            if obj > best_obj:
                best_w, best_p, best_obj = cw, cp, obj
            progression.append(best_obj)

        weights = {names[i]: round(float(best_w[i]), 4) for i in range(n)}
        params = {k: round(v, 4) for k, v in best_p.items()}

        # Persist recipe.
        RECIPES_DIR.mkdir(parents=True, exist_ok=True)
        recipe = {
            "voice_id": voice_id, "clips": names, "paths": paths,
            "weights": [round(float(x), 6) for x in best_w], "params": params,
            "language": language, "baseline_obj": round(base_obj, 6),
            "best_obj": round(best_obj, 6), "created": time.time(),
        }
        rp = recipe_path(voice_id)
        rp.write_text(json.dumps(recipe, indent=2), encoding="utf-8")

        # Human-readable check: validation sentence, uniform vs best recipe, via the critic.
        critic_before = critic_after = None
        try:
            val_text = val_text or self.cfg.validation_sentence
            cset = self.lib.centroid(voice_id)
            if cset is None:
                cset = centroid(self.speaker.embed_files(paths))
            try:
                ref_prosody = extract_prosody_file(paths[0], sr=self.cfg.audio.sample_rate)
            except Exception:
                ref_prosody = None
            critic = Critic(self.cfg, speaker_encoder=self.speaker, asr=self.asr)
            before = OUTPUTS_DIR / f"_refine_{voice_id}_before.wav"
            after = OUTPUTS_DIR / f"_refine_{voice_id}_after.wav"
            self.gen.synthesize_weighted(val_text, paths, w_uniform, before,
                                         language=language, param_overrides=base_params)
            self.gen.synthesize_weighted(val_text, paths, best_w, after,
                                         language=language, param_overrides=best_p)
            critic_before = critic.score(str(before), val_text, cset,
                                         reference_prosody=ref_prosody, language=language).composite
            critic_after = critic.score(str(after), val_text, cset,
                                        reference_prosody=ref_prosody, language=language).composite
        except Exception:
            pass

        return RefineResult(
            voice_id=voice_id, n_clips=n, baseline_obj=round(base_obj, 4),
            best_obj=round(best_obj, 4), weights=weights, params=params,
            recipe_file=str(rp), critic_before=critic_before, critic_after=critic_after,
            progression=[round(x, 4) for x in progression],
        )
