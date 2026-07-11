"""XTTS-v2 generation wrapper.

Responsibilities:
  - Lazy-load the model on the chosen device (auto -> cuda if available else cpu).
  - Accept *multiple* reference wavs; XTTS averages their conditioning latents,
    which is exactly how "add clips one-by-one to improve quality" works.
  - Survive a 4GB card: catch CUDA OOM and transparently reload on CPU so a
    generation request always completes (slower, but it finishes).

The heavy `TTS` import is deferred to load time so the rest of the package (and the
unit tests) can be imported without the model stack installed.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from .config import Config, XTTSConfig

# XTTS inference kwargs we forward from XTTSConfig to tts_to_file.
_INFERENCE_KEYS = (
    "temperature",
    "length_penalty",
    "repetition_penalty",
    "top_k",
    "top_p",
    "speed",
)


def _resolve_device(requested: str) -> str:
    if requested == "cpu":
        return "cpu"
    try:
        import torch

        if requested in ("auto", "cuda") and torch.cuda.is_available():
            return "cuda"
    except Exception:
        pass
    return "cpu"


def _is_oom(exc: Exception) -> bool:
    """True if the exception is a CUDA out-of-memory error."""
    try:
        import torch

        if isinstance(exc, torch.cuda.OutOfMemoryError):  # type: ignore[attr-defined]
            return True
    except Exception:
        pass
    return "out of memory" in str(exc).lower()


@dataclass
class SynthesisResult:
    out_path: Path
    device: str          # device the synthesis actually ran on
    fell_back: bool      # True if we dropped from cuda to cpu


class XTTSGenerator:
    def __init__(self, config: Config):
        self.config = config
        self._tts = None
        self._device: str | None = None

    # --- model lifecycle -----------------------------------------------------
    def load(self, device: str | None = None) -> str:
        """(Re)load the model on `device` (or the configured one). Returns device."""
        # Auto-accept the Coqui Public Model License so the XTTS download does not block
        # on an interactive prompt in non-interactive runs. (CPML is non-commercial; see
        # README.) Set before importing TTS.
        os.environ.setdefault("COQUI_TOS_AGREED", "1")
        from TTS.api import TTS  # heavy import, deferred

        target = _resolve_device(device or self.config.device)
        # Free any previously loaded model before switching devices.
        self.unload()
        xc = self.config.xtts
        if xc.model_path:
            # Local fine-tune checkpoint (e.g. LatAm Spanish). Same architecture,
            # so the whole pipeline runs unchanged on these weights.
            cfg_path = xc.config_path or str(Path(xc.model_path) / "config.json")
            tts = TTS(model_path=xc.model_path, config_path=cfg_path)
        else:
            tts = TTS(xc.model_name)
        try:
            tts.to(target)
        except Exception as exc:  # GPU init itself can OOM on a 4GB card
            if target == "cuda" and _is_oom(exc):
                tts.to("cpu")
                target = "cpu"
            else:
                raise
        self._tts = tts
        self._device = target
        return target

    def unload(self) -> None:
        self._tts = None
        self._device = None
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    @property
    def device(self) -> str | None:
        return self._device

    # --- synthesis -----------------------------------------------------------
    def _inference_kwargs(self, overrides: dict | None) -> dict:
        xtts: XTTSConfig = self.config.xtts
        kwargs = {k: getattr(xtts, k) for k in _INFERENCE_KEYS}
        if overrides:
            kwargs.update({k: v for k, v in overrides.items() if k in _INFERENCE_KEYS})
        return kwargs

    def synthesize(
        self,
        text: str,
        speaker_wavs: list[str | Path],
        out_path: str | Path,
        language: str | None = None,
        param_overrides: dict | None = None,
    ) -> SynthesisResult:
        """Generate speech for `text` conditioned on `speaker_wavs`.

        On CUDA OOM mid-synthesis, reload on CPU and retry once.
        """
        if not speaker_wavs:
            raise ValueError("At least one reference wav is required.")
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        speaker_wav = [str(p) for p in speaker_wavs]
        language = language or self.config.xtts.language
        kwargs = self._inference_kwargs(param_overrides)

        if self._tts is None:
            self.load()
        fell_back = False

        try:
            self._tts.tts_to_file(
                text=text,
                speaker_wav=speaker_wav,
                language=language,
                file_path=str(out_path),
                **kwargs,
            )
        except Exception as exc:
            if self._device == "cuda" and _is_oom(exc):
                fell_back = True
                self.load("cpu")
                self._tts.tts_to_file(
                    text=text,
                    speaker_wav=speaker_wav,
                    language=language,
                    file_path=str(out_path),
                    **kwargs,
                )
            else:
                raise

        return SynthesisResult(out_path=out_path, device=self._device, fell_back=fell_back)

    # --- low-level conditioning (Level-1 reconstruction optimizer) ------------
    # These expose XTTS's per-clip conditioning latents so they can be combined with
    # *continuous per-clip weights* (rather than the default uniform average). This is
    # what lets the reconstruction optimizer give each audio a learned contribution.
    def _model(self):
        if self._tts is None:
            self.load()
        return self._tts.synthesizer.tts_model

    @property
    def output_sr(self) -> int:
        if self._tts is None:
            self.load()
        return self._tts.synthesizer.output_sample_rate

    def clip_conditioning(self, clip_path: str | Path, gpt_cond_len: int = 6):
        """Per-clip (gpt_cond_latent [1,T,1024], speaker_embedding [1,512,1]) tensors."""
        m = self._model()
        return m.get_conditioning_latents(
            [str(clip_path)], gpt_cond_len=gpt_cond_len, load_sr=22050
        )

    @staticmethod
    def combine_conditioning(latents: list, weights):
        """Weighted-combine per-clip latents. GPT latents are truncated to the common
        (shortest) time length before weighting; speaker embeddings are fixed-shape."""
        import torch

        gpts = [g for g, _ in latents]
        spks = [s for _, s in latents]
        dev = gpts[0].device
        w = torch.as_tensor(list(weights), dtype=torch.float32, device=dev)
        w = w / w.sum().clamp_min(1e-8)
        t_min = min(g.shape[1] for g in gpts)
        gpt = sum(w[i] * gpts[i][:, :t_min, :] for i in range(len(gpts)))
        spk = sum(w[i] * spks[i] for i in range(len(spks)))
        return gpt, spk

    def synthesize_from_conditioning(
        self, text: str, gpt, spk, out_path: str | Path,
        language: str | None = None, param_overrides: dict | None = None,
    ) -> Path:
        import numpy as np
        import soundfile as sf

        m = self._model()
        language = language or self.config.xtts.language
        kwargs = self._inference_kwargs(param_overrides)
        out = m.inference(text, language, gpt, spk, **kwargs)
        wav = np.asarray(out["wav"], dtype=np.float32)
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(out_path), wav, self.output_sr)
        return out_path

    def synthesize_weighted(
        self, text: str, clip_paths: list[str | Path], weights, out_path: str | Path,
        language: str | None = None, param_overrides: dict | None = None,
        gpt_cond_len: int = 6,
    ) -> Path:
        """Convenience: build per-clip latents, weight-combine, synthesize."""
        latents = [self.clip_conditioning(p, gpt_cond_len=gpt_cond_len) for p in clip_paths]
        gpt, spk = self.combine_conditioning(latents, weights)
        return self.synthesize_from_conditioning(
            text, gpt, spk, out_path, language=language, param_overrides=param_overrides
        )
