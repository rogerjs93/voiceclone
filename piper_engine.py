"""Piper inference engine — synthesize from a fine-tuned Piper voice (.onnx).

A trained voice lives at data/piper/<voice_id>/voice/<name>.onnx (+ .onnx.json). Inference
is light (onnxruntime + espeakbridge), so it runs in the main venv alongside XTTS. This is
the engine for the locally-fine-tuned voices; XTTS remains the zero-shot engine.
"""
from __future__ import annotations

import wave
from pathlib import Path

from .config import DATA_DIR


def piper_voice_dir(voice_id: str) -> Path:
    return DATA_DIR / "piper" / voice_id / "voice"


def find_piper_voice(voice_id: str) -> tuple[Path, Path | None] | None:
    """Return (onnx_path, config_path) for a trained voice, or None if absent.

    Prefers a non-test export; falls back to the most recent .onnx.
    """
    d = piper_voice_dir(voice_id)
    if not d.exists():
        return None
    onnxs = sorted(d.glob("*.onnx"))
    if not onnxs:
        return None
    preferred = [o for o in onnxs if "test" not in o.stem] or onnxs
    onnx = preferred[-1]
    cfg = onnx.with_suffix(".onnx.json")
    return onnx, (cfg if cfg.exists() else None)


def dataset_sample_clips(voice_id: str, k: int = 8) -> list[Path]:
    """A few of the speaker's real clips (the Piper training set) — used as the
    XTTS reference and the critic's ground truth when comparing engines."""
    wav_dir = DATA_DIR / "piper" / voice_id / "dataset" / "wav"
    if not wav_dir.exists():
        return []
    clips = sorted(wav_dir.glob("*.wav"))
    if not clips:
        return []
    step = max(1, len(clips) // k)
    return clips[::step][:k]


class PiperEngine:
    def __init__(self, onnx_path: str | Path, config_path: str | Path | None = None,
                 use_cuda: bool = False, voice_id: str | None = None):
        from piper import PiperVoice

        self.voice_id = voice_id
        self.voice = PiperVoice.load(
            str(onnx_path), str(config_path) if config_path else None, use_cuda=use_cuda
        )

    @property
    def styles(self) -> list[str]:
        """Available delivery styles (empty for a single-style voice). These are the
        'speakers' of a multi-style model — the 'warm parameter' at synthesis time."""
        m = getattr(self.voice.config, "speaker_id_map", None) or {}
        return list(m.keys())

    def synthesize(self, text: str, out_path: str | Path, style: str | None = None,
                   length_scale: float | None = None, noise_scale: float | None = None,
                   noise_w_scale: float | None = None, contour: float | None = None) -> Path:
        """length_scale = pace (higher = slower), noise_scale = expressiveness,
        noise_w_scale = cadence/duration variation. `contour` (0-1) applies the speaker's
        natural intra-sentence energy arc (emphatic edges, calm middle)."""
        from piper import SynthesisConfig

        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        kw = {}
        m = getattr(self.voice.config, "speaker_id_map", None) or {}
        if m:  # multi-style voice — pick the requested style (or the first as default)
            kw["speaker_id"] = m.get(style, next(iter(m.values())))
        if length_scale is not None:
            kw["length_scale"] = length_scale
        if noise_scale is not None:
            kw["noise_scale"] = noise_scale
        if noise_w_scale is not None:
            kw["noise_w_scale"] = noise_w_scale
        syn_config = SynthesisConfig(**kw) if kw else None
        with wave.open(str(out_path), "wb") as wf:
            self.voice.synthesize_wav(text, wf, syn_config=syn_config)
        if contour:
            from .contour import apply_contour, load_params
            apply_contour(out_path, strength=contour, params=load_params(self.voice_id))
        return out_path

    @classmethod
    def for_voice(cls, voice_id: str, use_cuda: bool = False) -> "PiperEngine | None":
        found = find_piper_voice(voice_id)
        if found is None:
            return None
        onnx, cfg = found
        return cls(onnx, cfg, use_cuda=use_cuda, voice_id=voice_id)
