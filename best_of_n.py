"""Best-of-N reward-guided selection for Piper voices.

Generate N candidates for a line by varying prosody params (pace / expressiveness /
cadence) and, for multi-style voices, style. Rank them with the critic (speaker similarity
+ intelligibility) to surface the strong ones; the human makes the final call on
cadence/accent (which the critic can't measure) and the winning settings are saved as the
voice's preferred defaults. This is the realistic, 4GB-friendly form of "use the similarity
tool + my judgment to improve the output" — no GRPO/policy-gradient needed.
"""
from __future__ import annotations

import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path

from .config import DATA_DIR, OUTPUTS_DIR
from .critic import Critic
from .piper_engine import PiperEngine, dataset_sample_clips
from .speaker import SpeakerEncoder, centroid


@dataclass
class Candidate:
    idx: int
    path: str
    params: dict          # length_scale / noise_scale / noise_w_scale (+ style)
    speaker_sim: float
    wer: float | None
    composite: float


def prefs_path(voice_id: str) -> Path:
    return DATA_DIR / "piper" / voice_id / "preferred.json"


def load_prefs(voice_id: str) -> dict | None:
    p = prefs_path(voice_id)
    if p.exists():
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            return None
    return None


def save_prefs(voice_id: str, params: dict) -> str:
    prefs_path(voice_id).parent.mkdir(parents=True, exist_ok=True)
    prefs_path(voice_id).write_text(json.dumps(params, indent=2), encoding="utf-8")
    return str(prefs_path(voice_id))


# Param space to sample candidates from (Piper SynthesisConfig knobs).
_LENGTH = [0.9, 1.0, 1.1]        # pace
_NOISE = [0.5, 0.667, 0.8]       # expressiveness
_NOISE_W = [0.6, 0.8, 1.0]       # cadence variation


def _sample_params(n: int, styles: list[str], seed: int) -> list[dict]:
    rng = random.Random(seed)
    combos = []
    for i in range(n):
        p = {"length_scale": rng.choice(_LENGTH),
             "noise_scale": rng.choice(_NOISE),
             "noise_w_scale": rng.choice(_NOISE_W)}
        if styles:
            p["style"] = styles[i % len(styles)] if i < len(styles) else rng.choice(styles)
        combos.append(p)
    return combos


def generate_candidates(voice_id: str, text: str, n: int = 6, config=None,
                        speaker: SpeakerEncoder | None = None,
                        critic: Critic | None = None, seed: int = 0) -> list[Candidate]:
    from .config import load_config

    cfg = config or load_config()
    engine = PiperEngine.for_voice(voice_id)
    if engine is None:
        raise ValueError(f"No trained Piper voice for '{voice_id}'.")
    spk = speaker or SpeakerEncoder(device=cfg.speaker_device)
    crit = critic or Critic(cfg, speaker_encoder=spk)

    refs = dataset_sample_clips(voice_id, k=8)
    cset = centroid(spk.embed_files(refs)) if refs else None

    combos = _sample_params(n, engine.styles, seed)
    cands: list[Candidate] = []
    for i, p in enumerate(combos):
        out = OUTPUTS_DIR / f"_bon_{voice_id}_{i}.wav"
        engine.synthesize(text, out, style=p.get("style"),
                          length_scale=p["length_scale"], noise_scale=p["noise_scale"],
                          noise_w_scale=p["noise_w_scale"])
        if cset is not None:
            score = crit.score(str(out), text=text, reference_centroid=cset,
                               language=cfg.xtts.language)
            cands.append(Candidate(i, str(out), p, score.speaker_sim, score.wer,
                                   score.composite))
        else:
            cands.append(Candidate(i, str(out), p, 0.0, None, 0.0))
    cands.sort(key=lambda c: -c.composite)
    return cands
