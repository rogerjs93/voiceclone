"""Phase A — build a Piper/VITS fine-tuning dataset from a folder of clean clips.

Input: a directory of single-speaker utterance wavs (e.g. voicecleaner output).
Output: data/piper/<voice>/dataset/ with
  - wav/<name>.wav  : resampled to 22050 Hz mono, lightly trimmed + peak-normalized
  - metadata.csv    : "<name>.wav|<transcript>" per line, UTF-8 (piper1-gpl format)

The clips are already utterance-sized, so no VAD splitting is needed — we only resample,
tidy, and transcribe. Transcription reuses faster-whisper via critic.ASR.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

from .config import DATA_DIR
from .critic import ASR

PIPER_SR = 22050   # Piper "medium" voices are 22.05 kHz


@dataclass
class DatasetResult:
    voice_id: str
    dataset_dir: str
    metadata_csv: str
    kept: int
    skipped: int
    total_minutes: float
    skipped_examples: list[str] = field(default_factory=list)

    def summary(self) -> str:
        s = (f"{self.voice_id}: kept {self.kept} clip(s) ({self.total_minutes:.1f} min), "
             f"skipped {self.skipped}\n  dataset: {self.dataset_dir}\n  csv:     {self.metadata_csv}")
        if self.skipped_examples:
            s += "\n  e.g. skipped: " + "; ".join(self.skipped_examples)
        return s


def _clean_text(t: str) -> str:
    """Collapse whitespace and strip characters that would break the CSV."""
    t = t.replace("|", " ").replace("\n", " ").replace("\r", " ")
    return re.sub(r"\s+", " ", t).strip()


def build_dataset(
    voice_id: str,
    source_dir: str | Path,
    asr: ASR,
    language: str = "es",
    sample_rate: int = PIPER_SR,
    min_dur: float = 1.0,
    max_dur: float = 15.0,
    trim_db: float = 30.0,
    limit: int | None = None,
) -> DatasetResult:
    src = Path(source_dir)
    files = sorted(src.glob("*.wav"))
    if limit:
        files = files[:limit]

    out_dir = DATA_DIR / "piper" / voice_id / "dataset"
    wav_dir = out_dir / "wav"
    wav_dir.mkdir(parents=True, exist_ok=True)

    rows: list[tuple[str, str]] = []
    kept = skipped = 0
    secs = 0.0
    skip_ex: list[str] = []

    for f in files:
        y, _ = librosa.load(str(f), sr=sample_rate, mono=True)
        dur = y.size / sample_rate
        if dur < min_dur or dur > max_dur:
            skipped += 1
            if len(skip_ex) < 5:
                skip_ex.append(f"{f.name}: dur {dur:.1f}s out of [{min_dur},{max_dur}]")
            continue

        trimmed, _ = librosa.effects.trim(y, top_db=trim_db)
        if trimmed.size:
            y = trimmed
        peak = float(np.max(np.abs(y))) or 1.0
        y = (y / peak) * 0.95

        name = f"{f.stem}.wav"
        dest = wav_dir / name
        sf.write(str(dest), y, sample_rate)

        text = _clean_text(asr.transcribe(str(dest), language=language))
        if len(text) < 3:
            dest.unlink(missing_ok=True)
            skipped += 1
            if len(skip_ex) < 5:
                skip_ex.append(f"{f.name}: empty/short transcript")
            continue

        rows.append((name, text))
        kept += 1
        secs += y.size / sample_rate

    meta = out_dir / "metadata.csv"
    with open(meta, "w", encoding="utf-8", newline="") as fh:
        for name, text in rows:
            fh.write(f"{name}|{text}\n")

    return DatasetResult(
        voice_id=voice_id, dataset_dir=str(out_dir), metadata_csv=str(meta),
        kept=kept, skipped=skipped, total_minutes=round(secs / 60.0, 2),
        skipped_examples=skip_ex,
    )
