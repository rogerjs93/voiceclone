"""Natural intra-sentence prosodic contour.

Derived from analysis of Osvaldo's real speech (scratchpad/prosody_arc.py): a strong energy
emphasis at the sentence START, a calmer flat MIDDLE, and a milder emphasis near the END —
the arc is energy-dominant (pitch is nearly flat), so we apply it as a gain envelope over
the synthesized audio. This imposes the speaker's natural delivery arc with no chunk-
boundary artifacts. `strength` scales it: 0 = off, 1 = full measured arc.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import soundfile as sf

# Measured-Osvaldo defaults (scratchpad/prosody_arc.py). analyze_contour() fits these per
# voice and writes data/piper/<voice>/contour.json; load_params() reads that when present.
DEFAULT_PARAMS = {"a_start": 0.20, "pos_start": 0.04, "a_end": 0.10, "pos_end": 0.95,
                  "a_mid": -0.03}


def load_params(voice_id: str | None) -> dict:
    """Per-voice contour params from data/piper/<voice>/contour.json, else the defaults."""
    if voice_id:
        from .config import DATA_DIR
        f = DATA_DIR / "piper" / voice_id / "contour.json"
        if f.exists():
            try:
                p = dict(DEFAULT_PARAMS)
                p.update(json.load(open(f, encoding="utf-8")))
                return p
            except Exception:
                pass
    return dict(DEFAULT_PARAMS)


def contour_envelope(n: int, strength: float = 0.6, params: dict | None = None) -> np.ndarray:
    p = params or DEFAULT_PARAMS
    pos = np.linspace(0.0, 1.0, n)
    e = np.ones(n)
    e += p["a_start"] * np.exp(-(((pos - p["pos_start"]) / 0.05) ** 2))   # emphatic start
    e += p["a_end"] * np.exp(-(((pos - p["pos_end"]) / 0.05) ** 2))       # milder emphatic end
    e += p["a_mid"] * np.exp(-(((pos - 0.50) / 0.28) ** 2))               # calmer middle
    return 1.0 + strength * (e - 1.0)


def apply_contour(in_wav: str | Path, out_wav: str | Path | None = None,
                  strength: float = 0.6, params: dict | None = None) -> Path:
    y, sr = sf.read(str(in_wav))
    if y.ndim > 1:
        y = y.mean(axis=1)
    y = y * contour_envelope(len(y), strength, params)
    peak = float(np.max(np.abs(y))) or 1.0
    if peak > 0.99:
        y = y / peak * 0.99
    out = Path(out_wav or in_wav)
    sf.write(str(out), y.astype(np.float32), sr)
    return out
