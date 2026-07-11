"""One-command voice pipeline: a raw audio folder -> a training-ready multi-style dataset.

Turns "any amount of audio files" (short clips OR long recordings, any common format) into a
cleaned, deduped, style-labeled, contour-analyzed Piper dataset. It applies the **auto + flag**
policy: every threshold decision runs end-to-end without pausing, but borderline clips are
STAGED into review folders (never silently deleted) so they can be pruned and the pipeline
re-run. Stages mirror PIPELINE.md (see it for the rationale behind each choice).

    from voiceclone.auto_pipeline import PipelineConfig, run
    run(PipelineConfig(voice_id="spk_es_new", source_dir=r"...\raw"))

The heavy transcription pass caches per source file, so re-runs are cheap. Nothing here
touches the GPU except Whisper (device configurable; falls back to CPU) and optional Demucs.
"""
from __future__ import annotations

import gc
import json
import re
import shutil
from dataclasses import dataclass, field
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

from .config import DATA_DIR

PIPER_SR = 22050                       # Piper "medium" voices are 22.05 kHz
AUDIO_EXTS = (".wav", ".mp3", ".ogg", ".opus", ".flac", ".m4a", ".aac", ".wma", ".mp4")
NGRAM = 6                              # 6-word verbatim match = strong shared-content evidence
_NONWORD = re.compile(r"[^a-záéíóúñü ]")
# Explicit music / non-speech markers Whisper emits on musical/applause/laughter segments.
MUSIC_RE = re.compile(
    r"[♪♫♬\U0001F3B5\U0001F3B6]"
    r"|\[(?:m[úu]sica|music|aplausos|applause|risas|laughter|canto|singing|instrumental)\]"
    r"|\((?:m[úu]sica|music)\)", re.I)


# --------------------------------------------------------------------------- config

@dataclass
class PipelineConfig:
    voice_id: str
    source_dir: str
    language: str = "es"
    whisper_model: str = "medium"      # large-v3 OOMs on 4GB over a full run; medium is safe
    whisper_device: str = "cuda"       # falls back to CPU automatically
    styles: tuple[str, ...] = ("calm", "neutral", "emphatic")
    speaker_thr: float | None = None   # None = data-driven (robust lower fence)
    min_dur: float = 1.5
    max_dur: float = 15.0
    dedup: bool = True                 # intro-aware cross-file dedup
    use_demucs: bool = False           # OFF by default — it teaches the model its artifacts
    trim_db: float = 30.0


@dataclass
class StageResult:
    stage: str
    kept: int = 0
    flagged: int = 0
    dropped: int = 0
    minutes: float = 0.0
    notes: list[str] = field(default_factory=list)

    def line(self) -> str:
        bits = [f"[{self.stage}] kept={self.kept}"]
        if self.flagged:
            bits.append(f"flagged={self.flagged}")
        if self.dropped:
            bits.append(f"dropped={self.dropped}")
        if self.minutes:
            bits.append(f"{self.minutes:.1f}min")
        s = "  ".join(bits)
        return s + ("\n    " + "\n    ".join(self.notes) if self.notes else "")


def paths(voice_id: str) -> dict[str, Path]:
    root = DATA_DIR / "piper" / voice_id
    dset = root / "dataset"
    return {
        "root": root, "dataset": dset, "wav": dset / "wav",
        "metadata": dset / "metadata.csv", "metadata_all": dset / "metadata_all.csv",
        "cache": dset / "_asr_cache", "review_speaker": dset / "_review_speaker",
        "review_music": dset / "_review_music", "labels": root / "style_labels.json",
        "style_csv": root / "metadata_style.csv", "contour": root / "contour.json",
    }


# --------------------------------------------------------------------------- helpers

def _clean(t: str) -> str:
    return re.sub(r"\s+", " ", t.replace("|", " ").replace("\n", " ").replace("\r", " ")).strip()


def _grams(text: str) -> set[tuple]:
    w = _NONWORD.sub(" ", text.lower()).split()
    return set(tuple(w[i:i + NGRAM]) for i in range(len(w) - NGRAM + 1))


def _nwords(text: str) -> int:
    return len(_NONWORD.sub(" ", text.lower()).split())


def _source_files(source_dir: str | Path) -> list[Path]:
    src = Path(source_dir)
    return sorted(p for p in src.rglob("*") if p.suffix.lower() in AUDIO_EXTS)


def _slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")[:26]


# --------------------------------------------------------------------------- stage 1: ingest

def _load_whisper(cfg: PipelineConfig):
    from faster_whisper import WhisperModel
    try:
        m = WhisperModel(cfg.whisper_model, device=cfg.whisper_device, compute_type="int8")
        return m, cfg.whisper_device
    except Exception:
        return WhisperModel(cfg.whisper_model, device="cpu", compute_type="int8"), "cpu"


def _transcribe_cached(cfg: PipelineConfig, files: list[Path], log=print) -> dict[str, list]:
    """Whisper-transcribe each file to [start, end, text, no_speech, comp_ratio] segments,
    cached to _asr_cache/<name>.json. Returns {file_key: segments}."""
    p = paths(cfg.voice_id)
    p["cache"].mkdir(parents=True, exist_ok=True)
    todo = [f for f in files if not (p["cache"] / (f.stem + ".json")).exists()]
    if todo:
        model, dev = _load_whisper(cfg)
        log(f"  Whisper {cfg.whisper_model} on {dev}: transcribing {len(todo)} file(s)")
        for f in todo:
            segs, _ = model.transcribe(str(f), language=cfg.language, beam_size=5)
            data = [[float(s.start), float(s.end), s.text,
                     float(s.no_speech_prob), float(s.compression_ratio)] for s in segs]
            json.dump(data, open(p["cache"] / (f.stem + ".json"), "w", encoding="utf-8"),
                      ensure_ascii=False)
            log(f"    {f.name}: {len(data)} segs")
        del model
        gc.collect()
        try:
            import torch
            torch.cuda.empty_cache()
        except Exception:
            pass
    out = {}
    for f in files:
        cf = p["cache"] / (f.stem + ".json")
        if cf.exists():
            out[str(f)] = json.load(open(cf, encoding="utf-8"))
    return out


def ingest(cfg: PipelineConfig, log=print) -> StageResult:
    """Transcribe -> quality-drop (garbage/music-marker) -> intro-aware dedup -> cut into
    utterance clips -> resample 22050 mono + peak-normalize -> metadata.csv."""
    p = paths(cfg.voice_id)
    p["wav"].mkdir(parents=True, exist_ok=True)
    files = _source_files(cfg.source_dir)
    if not files:
        raise FileNotFoundError(f"no audio files under {cfg.source_dir}")
    log(f"stage 1 ingest: {len(files)} source file(s)")
    segmap = _transcribe_cached(cfg, files, log)

    corpus: set[tuple] = set()
    rows: list[tuple[str, str]] = []
    dropped = dups = 0
    secs = 0.0
    for f in files:
        segs = segmap.get(str(f)) or []
        if not segs:
            continue
        dur = segs[-1][1]
        # intro-aware dedup: sample body segments (skip intro <20s / outro last 3s)
        if cfg.dedup and corpus:
            body = [(a, b, t) for a, b, t, _, _ in segs
                    if a > 20 and b < dur - 3 and _nwords(t) >= NGRAM]
            if len(body) < 3:
                body = [(a, b, t) for a, b, t, _, _ in segs if _nwords(t) >= NGRAM]
            k = min(24, len(body))
            sampled = ([body[round(i * (len(body) - 1) / max(1, k - 1))] for i in range(k)]
                       if body else [])
            matched = sum(1 for _, _, t in sampled
                          if (g := _grams(t)) and len(g & corpus) / len(g) >= 0.4)
            frac = matched / len(sampled) if sampled else 0.0
            if frac >= 0.55:
                dups += 1
                log(f"  SKIP dup {frac:3.0%}  {f.name[:48]}")
                continue
        y, _ = librosa.load(str(f), sr=PIPER_SR, mono=True)
        slug = _slug(f.stem)
        added = 0
        for si, (a, b, t, nsp, cr) in enumerate(segs):
            if not (cfg.min_dur <= (b - a) <= cfg.max_dur):
                continue
            raw = t
            if MUSIC_RE.search(raw):
                dropped += 1
                continue
            txt = _clean(raw)
            if len(txt) < 5 or cr > 3.0:        # empty or repetition-loop hallucination
                dropped += 1
                continue
            cg = _grams(txt)
            if cfg.dedup and cg and corpus and len(cg & corpus) / len(cg) > 0.6:
                dups += 1
                continue
            name = f"ep_{slug}_{si:04d}.wav"
            seg = y[int(a * PIPER_SR):int(b * PIPER_SR)]
            tr, _ = librosa.effects.trim(seg, top_db=cfg.trim_db)
            if tr.size:
                seg = tr
            pk = float(np.max(np.abs(seg))) or 1.0
            sf.write(str(p["wav"] / name), (seg / pk) * 0.95, PIPER_SR)
            rows.append((name, txt))
            corpus |= cg
            secs += seg.size / PIPER_SR
            added += 1
        log(f"  ADD {f.name[:48]}  +{added} clips")

    if cfg.use_demucs:
        _demucs_dataset(cfg, [n for n, _ in rows], log)

    with open(p["metadata"], "w", encoding="utf-8") as fh:
        fh.writelines(f"{n}|{t}\n" for n, t in rows)
    shutil.copy(p["metadata"], p["metadata_all"])
    return StageResult("ingest", kept=len(rows), dropped=dropped, minutes=secs / 60.0,
                       notes=[f"deduped {dups}"] if dups else [])


def _demucs_dataset(cfg: PipelineConfig, names: list[str], log=print) -> None:
    """Optional htdemucs vocal separation over the freshly written clips (uses the piper venv)."""
    import os
    import subprocess
    p = paths(cfg.voice_id)
    piper_py = DATA_DIR.parent / "piper1-gpl" / ".venv" / "Scripts" / "python.exe"
    tmp = p["dataset"] / "_demucs_tmp"
    tmp.mkdir(exist_ok=True)
    files = [str(p["wav"] / n) for n in names if (p["wav"] / n).exists()]
    log(f"  demucs: separating vocals on {len(files)} clips")
    for i in range(0, len(files), 120):
        subprocess.run([str(piper_py), "-m", "demucs", "--two-stems=vocals", "-d", "cuda",
                        "--segment", "5", "-o", str(tmp)] + files[i:i + 120],
                       cwd=str(DATA_DIR.parent), capture_output=True)
    for n in names:
        voc = tmp / "htdemucs" / Path(n).stem / "vocals.wav"
        if voc.exists():
            yy, _ = librosa.load(str(voc), sr=PIPER_SR, mono=True)
            pk = float(np.max(np.abs(yy))) or 1.0
            sf.write(str(p["wav"] / n), (yy / pk) * 0.95, PIPER_SR)
    shutil.rmtree(tmp, ignore_errors=True)


# --------------------------------------------------------------------------- stage 2: speaker prune

def prune_speakers(cfg: PipelineConfig, log=print) -> StageResult:
    """Robust speaker-consistency prune. Builds a centroid from the trusted majority, scores
    every clip, EXCLUDES clips below the (auto or given) threshold from metadata.csv, and
    STAGES them (cosine-prefixed) into _review_speaker/ for optional manual reinstatement.
    metadata_all.csv retains everything."""
    from .speaker import SpeakerEncoder, centroid, cosine
    p = paths(cfg.voice_id)
    rows = [ln.rstrip("\n").split("|", 1) for ln in open(p["metadata_all"], encoding="utf-8")
            if "|" in ln]
    names = [n for n, _ in rows]
    txt = dict(rows)
    if len(names) < 8:
        log("  too few clips to prune reliably — keeping all")
        return StageResult("prune_speakers", kept=len(names))

    enc = SpeakerEncoder()
    emb = {n: enc.embed_file(str(p["wav"] / n)) for n in names if (p["wav"] / n).exists()}
    names = [n for n in names if n in emb]
    # robust centroid: drop the bottom 15% vs an all-clip centroid, recompute from the rest
    c0 = centroid(list(emb.values()))
    s0 = {n: cosine(emb[n], c0) for n in names}
    cut = float(np.percentile(list(s0.values()), 15))
    trusted = [emb[n] for n in names if s0[n] >= cut] or list(emb.values())
    c1 = centroid(trusted)
    score = {n: cosine(emb[n], c1) for n in names}
    vals = np.array(list(score.values()))
    # Auto threshold = the relative lower fence, but capped by an absolute floor so a tight,
    # clean single-speaker set is NOT over-pruned (a real bug otherwise: the bottom ~10%
    # gets flagged even when every clip is the target). Only clips that are both relative
    # outliers AND absolutely suspicious (< ABS_FLOOR) are flagged.
    ABS_FLOOR = 0.75
    thr = cfg.speaker_thr if cfg.speaker_thr is not None \
        else min(float(vals.mean() - 1.28 * vals.std()), ABS_FLOOR)

    flagged = sorted([n for n in names if score[n] < thr], key=lambda n: score[n])
    kept = [n for n in names if score[n] >= thr]

    shutil.rmtree(p["review_speaker"], ignore_errors=True)
    p["review_speaker"].mkdir(parents=True, exist_ok=True)
    for n in flagged:
        shutil.copy(str(p["wav"] / n), str(p["review_speaker"] / f"{score[n]:.2f}_{n}"))
    (p["dataset"] / "flagged_speaker.txt").write_text(
        "\n".join(f"{score[n]:.3f}\t{n}\t{txt.get(n, '')[:80]}" for n in flagged),
        encoding="utf-8")
    with open(p["metadata"], "w", encoding="utf-8") as fh:
        fh.writelines(f"{n}|{txt[n]}\n" for n in kept)
    return StageResult("prune_speakers", kept=len(kept), flagged=len(flagged),
                       notes=[f"thr={thr:.3f} (mean={vals.mean():.3f})",
                              f"staged in {p['review_speaker'].name}/ (excluded, reinstatable)"])


# --------------------------------------------------------------------------- stage 3: style labels

def label_styles(cfg: PipelineConfig, log=print) -> StageResult:
    """KMeans over per-clip energy/pitch/brightness -> style_labels.json (clusters ordered
    low->high energy = styles[0]..styles[-1])."""
    from sklearn.cluster import KMeans
    from sklearn.preprocessing import StandardScaler
    p = paths(cfg.voice_id)
    names = [ln.split("|", 1)[0] for ln in open(p["metadata"], encoding="utf-8") if "|" in ln]
    feats, keep = [], []
    for n in names:
        w = p["wav"] / n
        if not w.exists():
            continue
        y, sr = librosa.load(str(w), sr=16000, mono=True)
        if y.size < 1600:
            continue
        rms = librosa.feature.rms(y=y)[0]
        cen = librosa.feature.spectral_centroid(y=y, sr=sr)[0]
        try:
            f0 = librosa.yin(y, fmin=70, fmax=400, sr=sr)
            f0 = f0[np.isfinite(f0)]
            rng = float(np.percentile(f0, 95) - np.percentile(f0, 5)) if f0.size > 5 else 0.0
            std = float(np.std(f0)) if f0.size else 0.0
        except Exception:
            rng = std = 0.0
        feats.append([rms.mean(), rms.std(), np.percentile(rms, 95), cen.mean(), rng, std])
        keep.append(n)
    K = len(cfg.styles)
    X = np.array(feats)
    if len(keep) < K:
        json.dump({n: cfg.styles[0] for n in keep}, open(p["labels"], "w"))
        return StageResult("label_styles", kept=len(keep), notes=["too few clips; all one style"])
    lab = KMeans(n_clusters=K, n_init=10, random_state=0).fit(
        StandardScaler().fit_transform(X)).labels_
    order = list(np.argsort([X[lab == c, 0].mean() for c in range(K)]))
    remap = {old: new for new, old in enumerate(order)}
    styled = {keep[i]: cfg.styles[remap[lab[i]]] for i in range(len(keep))}
    json.dump(styled, open(p["labels"], "w"))
    counts = {s: sum(1 for v in styled.values() if v == s) for s in cfg.styles}
    return StageResult("label_styles", kept=len(keep),
                       notes=[", ".join(f"{s}={counts[s]}" for s in cfg.styles)])


# --------------------------------------------------------------------------- stage 4: contour

def analyze_contour(cfg: PipelineConfig, log=print) -> StageResult:
    """Measure the speaker's intra-sentence energy arc over clips >3s and save voice-adaptive
    contour params to contour.json (consumed by voiceclone.contour)."""
    p = paths(cfg.voice_id)
    names = [ln.split("|", 1)[0] for ln in open(p["metadata"], encoding="utf-8") if "|" in ln]
    NB = 40
    contours = []
    for n in names:
        w = p["wav"] / n
        if not w.exists():
            continue
        y, sr = librosa.load(str(w), sr=16000, mono=True)
        yt, _ = librosa.effects.trim(y, top_db=30)
        if yt.size > sr * 0.8:
            y = yt
        if y.size < sr * 3.0:
            continue
        rms = librosa.feature.rms(y=y, hop_length=256)[0]
        rms = rms / (rms.mean() + 1e-8)
        contours.append(np.interp(np.linspace(0, len(rms) - 1, NB), np.arange(len(rms)), rms))
        if len(contours) >= 900:
            break
    if len(contours) < 20:
        return StageResult("analyze_contour", kept=len(contours),
                           notes=["too few long clips; using default contour"])
    E = np.array(contours).mean(0)
    seg = lambda i, j: float(E[i:j].mean())
    params = {
        "a_start": round(seg(0, 3) - 1.0, 3), "pos_start": 0.04,
        "a_end": round(seg(37, 40) - 1.0, 3), "pos_end": 0.95,
        "a_mid": round(seg(16, 24) - 1.0, 3), "n_clips": len(contours),
    }
    json.dump(params, open(p["contour"], "w"), indent=2)
    return StageResult("analyze_contour", kept=len(contours),
                       notes=[f"start=+{params['a_start']:.2f} end=+{params['a_end']:.2f} "
                              f"mid={params['a_mid']:+.2f} -> {p['contour'].name}"])


# --------------------------------------------------------------------------- stage 5: style csv

def build_style_csv(cfg: PipelineConfig, log=print) -> StageResult:
    """Emit the multi-style training CSV wav|style|text (only clips with a transcript + label)."""
    p = paths(cfg.voice_id)
    labels = json.load(open(p["labels"], encoding="utf-8")) if p["labels"].exists() else {}
    rows, counts = [], {}
    for ln in open(p["metadata"], encoding="utf-8"):
        if "|" not in ln:
            continue
        name, text = ln.rstrip("\n").split("|", 1)
        if not (p["wav"] / name).exists():
            continue
        style = labels.get(name)
        if not style:
            continue
        rows.append(f"{name}|{style}|{text}")
        counts[style] = counts.get(style, 0) + 1
    p["style_csv"].write_text("\n".join(rows) + "\n", encoding="utf-8")
    return StageResult("build_style_csv", kept=len(rows),
                       notes=[", ".join(f"{s}={c}" for s, c in sorted(counts.items()))])


# --------------------------------------------------------------------------- orchestrator

def run(cfg: PipelineConfig, log=print) -> list[StageResult]:
    """Run stages 1-5 (data prep). Training + quality-sweep are launched separately
    (piper_train_ctl / the training UI) because they run for hours."""
    results = []
    for fn in (ingest, prune_speakers, label_styles, analyze_contour, build_style_csv):
        r = fn(cfg, log)
        results.append(r)
        log(r.line())
    log(f"\nDATASET READY: {paths(cfg.voice_id)['dataset']}")
    log("  next: train (multi-style) via piper_train_ctl / the Train stage, then quality-sweep.")
    return results
