"""Central, structured configuration for the pipeline.

Everything tunable lives here so behaviour is config-driven rather than scattered
through the code. Defaults are chosen for a 4GB GTX 1050 Ti:
  - XTTS runs on GPU (FP16) with automatic CPU fallback on OOM.
  - The evaluators (ASR, speaker embedding) run on CPU to avoid VRAM contention.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

# --- Project paths -----------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
REFERENCES_DIR = DATA_DIR / "references"   # data/references/<voice_id>/*.wav
OUTPUTS_DIR = DATA_DIR / "outputs"
RECIPES_DIR = DATA_DIR / "recipes"         # per-voice learned conditioning recipes
LIBRARY_DB = DATA_DIR / "library.db"
CONFIG_FILE = PROJECT_ROOT / "voiceclone.json"   # optional persistent overrides


@dataclass
class AudioConfig:
    """Reference-clip preprocessing targets."""
    sample_rate: int = 24000          # XTTS conditioning/output rate
    trim_top_db: float = 30.0         # silence-trim threshold (librosa)
    target_lufs: float = -23.0        # loudness-normalization target
    min_duration_s: float = 1.0       # clips shorter than this are rejected
    max_duration_s: float = 20.0      # clips longer than this are trimmed/flagged


@dataclass
class XTTSConfig:
    """XTTS-v2 model + inference parameters (the searchable knobs in Phase 4)."""
    model_name: str = "tts_models/multilingual/multi-dataset/xtts_v2"
    # Optional local fine-tune checkpoint (e.g. a Latin-American Spanish XTTS).
    # When model_path is set it OVERRIDES model_name. config_path defaults to
    # <model_path>/config.json. The whole pipeline + self-improvement loop run
    # unchanged on the fine-tuned weights.
    model_path: str | None = None
    config_path: str | None = None
    language: str = "en"
    use_fp16: bool = True
    temperature: float = 0.75
    length_penalty: float = 1.0
    repetition_penalty: float = 5.0
    top_k: int = 50
    top_p: float = 0.85
    speed: float = 1.0


@dataclass
class CriticWeights:
    """Composite-score weights. Must sum to ~1.0; speaker fidelity dominates."""
    speaker: float = 0.6          # cosine(generated, reference centroid)
    intelligibility: float = 0.3  # 1 - normalized WER from ASR
    prosody: float = 0.1          # 1 - normalized prosody distance


@dataclass
class Config:
    # Device policy
    device: str = "auto"          # auto | cuda | cpu  (for XTTS generation)
    asr_device: str = "cpu"       # keep ASR off the GPU
    speaker_device: str = "cpu"   # speaker embedding is tiny — CPU is fine

    # Evaluator models
    asr_model: str = "base"       # faster-whisper size: tiny|base|small|...
    asr_compute_type: str = "int8"

    # Fixed sentence used to compare reference sets during enrollment/optimization
    validation_sentence: str = "The quick brown fox jumps over the lazy dog, and then it rested."

    audio: AudioConfig = field(default_factory=AudioConfig)
    xtts: XTTSConfig = field(default_factory=XTTSConfig)
    critic: CriticWeights = field(default_factory=CriticWeights)

    # --- helpers -------------------------------------------------------------
    def ensure_dirs(self) -> None:
        for d in (DATA_DIR, REFERENCES_DIR, OUTPUTS_DIR, RECIPES_DIR):
            d.mkdir(parents=True, exist_ok=True)

    def to_json(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")

    @classmethod
    def from_json(cls, path: str | Path) -> "Config":
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(
            **{
                **{k: v for k, v in raw.items()
                   if k not in ("audio", "xtts", "critic")},
                "audio": AudioConfig(**raw.get("audio", {})),
                "xtts": XTTSConfig(**raw.get("xtts", {})),
                "critic": CriticWeights(**raw.get("critic", {})),
            }
        )


def load_config(path: str | Path | None = None) -> Config:
    """Load config from JSON, else defaults. Ensures data dirs.

    If no path is given, an optional ``voiceclone.json`` at the project root is
    used when present — so selecting a fine-tuned engine (e.g. LatAm Spanish)
    persists across both the CLI and the UI without code changes.
    """
    if path is None and CONFIG_FILE.exists():
        path = CONFIG_FILE
    cfg = Config.from_json(path) if path and Path(path).exists() else Config()
    cfg.ensure_dirs()
    return cfg
