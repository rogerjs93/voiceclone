"""Enrollment selector — decides whether a newly added clip joins the *active*
reference set, using measured generation quality rather than heuristics alone.

Procedure for each new clip:
  1. Preprocess into the voice's reference dir.
  2. Quality gate (reject clipped / noisy / too-short / non-speech clips outright).
  3. Embed; flag clips far from the current centroid as likely wrong-speaker/noisy.
  4. If an active set already exists, synthesize a fixed validation sentence with and
     without the candidate, score both with the critic, and keep the clip active only
     if it does not hurt the composite score (within a small epsilon).

This is what makes "add clips one-by-one to improve quality" a measured guarantee, not
a hope.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .config import Config, OUTPUTS_DIR, REFERENCES_DIR
from .critic import Critic
from .generate import XTTSGenerator
from .library import Library
from .preprocess import preprocess_clip
from .prosody import extract_prosody_file
from .quality_gate import assess_clip
from .speaker import SpeakerEncoder, centroid, cosine

# A new clip whose embedding is below this cosine to the existing centroid is treated
# as a probable different-speaker / very noisy clip.
_OUTLIER_COS = 0.55
# Allow tiny regressions (noise in the metric) before excluding a clip.
_KEEP_EPSILON = 0.005


# Greedy curation considers at most this many stored clips and keeps at most this many
# active, to bound the O(n^2) synthesis cost on a 4GB card.
_MAX_CONSIDER = 12
_MAX_ACTIVE = 8
# Only add a clip during curation if it improves the composite by at least this much.
_IMPROVE_EPSILON = 0.002


@dataclass
class CurationResult:
    voice_id: str
    selected: list[str]          # filenames kept active, in selection order
    excluded: list[str]          # filenames considered but left inactive
    score_progression: list[float]   # validation composite after each addition

    def summary(self) -> str:
        prog = " -> ".join(f"{s:.3f}" for s in self.score_progression)
        s = (f"{self.voice_id}: {len(self.selected)} active "
             f"(score {prog or 'n/a'})")
        if self.selected:
            s += "\n  active:   " + ", ".join(self.selected)
        if self.excluded:
            s += "\n  excluded: " + ", ".join(self.excluded)
        return s


@dataclass
class EnrollmentResult:
    filename: str
    accepted_to_library: bool   # passed the quality gate and was stored
    active: bool                # included in the conditioning set
    usability: float
    centroid_cosine: float | None    # similarity of new clip to prior centroid
    score_before: float | None       # composite with prior active set
    score_after: float | None        # composite with candidate included
    reasons: list[str]

    def summary(self) -> str:
        state = "ACTIVE" if self.active else ("stored-inactive" if self.accepted_to_library else "REJECTED")
        s = f"{self.filename}: {state} (usability={self.usability:.2f}"
        if self.centroid_cosine is not None:
            s += f", centroid_cos={self.centroid_cosine:.2f}"
        if self.score_before is not None and self.score_after is not None:
            s += f", score {self.score_before:.3f}->{self.score_after:.3f}"
        s += ")"
        if self.reasons:
            s += "  [" + "; ".join(self.reasons) + "]"
        return s


class Selector:
    def __init__(self, config: Config, library: Library,
                 generator: XTTSGenerator | None = None,
                 critic: Critic | None = None,
                 speaker_encoder: SpeakerEncoder | None = None):
        self.cfg = config
        self.lib = library
        self.speaker = speaker_encoder or SpeakerEncoder(device=config.speaker_device)
        # Generator/critic are lazy: only built when a comparison is actually needed.
        self._generator = generator
        self._critic = critic

    def _gen(self) -> XTTSGenerator:
        if self._generator is None:
            self._generator = XTTSGenerator(self.cfg)
        return self._generator

    def _crit(self) -> Critic:
        if self._critic is None:
            self._critic = Critic(self.cfg, speaker_encoder=self.speaker)
        return self._critic

    def _score_set(self, voice_id: str, ref_paths: list[str], tag: str) -> float:
        """Synthesize the validation sentence with `ref_paths` and score it."""
        embeds = self.speaker.embed_files(ref_paths)
        cset = centroid(embeds)
        try:
            ref_prosody = extract_prosody_file(ref_paths[0], sr=self.cfg.audio.sample_rate)
        except Exception:
            ref_prosody = None
        out = OUTPUTS_DIR / f"_val_{voice_id}_{tag}.wav"
        self._gen().synthesize(
            text=self.cfg.validation_sentence,
            speaker_wavs=[Path(p) for p in ref_paths],
            out_path=out,
        )
        score = self._crit().score(
            generated_wav=str(out),
            text=self.cfg.validation_sentence,
            reference_centroid=cset,
            reference_prosody=ref_prosody,
            language=self.cfg.xtts.language,
        )
        return score.composite

    def curate_active_set(self, voice_id: str) -> CurationResult:
        """Re-pick the active reference set greedily to maximize the validation score.

        Forward selection: seed with the single best-scoring clip, then keep adding the
        clip that most improves the validation composite, stopping when no remaining clip
        helps (or caps are hit). This turns "more audio" into "the best *combination* of
        audio", which is where extra clips actually raise cloning quality.
        """
        rows = self.lib.clips(voice_id, active_only=False)
        # Prefer higher-usability clips when capping how many we consider.
        rows = sorted(rows, key=lambda r: r.usability, reverse=True)[:_MAX_CONSIDER]
        pool = {r.filename: r.path for r in rows}
        if len(pool) <= 1:
            for fn in pool:
                self.lib.set_active(voice_id, fn, True)
            return CurationResult(voice_id, list(pool), [], [])

        remaining = dict(pool)
        # Seed: best single clip.
        single = {fn: self._score_set(voice_id, [p], f"c_{i}")
                  for i, (fn, p) in enumerate(remaining.items())}
        seed_fn = max(single, key=single.get)
        selected = [seed_fn]
        best = single[seed_fn]
        progression = [best]
        del remaining[seed_fn]

        step = 0
        while remaining and len(selected) < _MAX_ACTIVE:
            step += 1
            trials = {
                fn: self._score_set(
                    voice_id, [pool[s] for s in selected] + [p], f"s{step}_{i}")
                for i, (fn, p) in enumerate(remaining.items())
            }
            cand = max(trials, key=trials.get)
            if trials[cand] < best + _IMPROVE_EPSILON:
                break  # nothing left helps
            selected.append(cand)
            best = trials[cand]
            progression.append(best)
            del remaining[cand]

        excluded = [fn for fn in pool if fn not in selected]
        for fn in selected:
            self.lib.set_active(voice_id, fn, True)
        for fn in excluded:
            self.lib.set_active(voice_id, fn, False)
        return CurationResult(voice_id, selected, excluded, progression)

    def enroll(self, voice_id: str, raw_clip: str | Path,
               evaluate: bool = True) -> EnrollmentResult:
        raw_clip = Path(raw_clip)
        voice_dir = REFERENCES_DIR / voice_id
        voice_dir.mkdir(parents=True, exist_ok=True)
        dest = voice_dir / f"{raw_clip.stem}.wav"

        # 1) preprocess
        info = preprocess_clip(raw_clip, dest, self.cfg.audio)

        # 2) quality gate
        report = assess_clip(str(dest), self.cfg.audio)
        if not report.accept:
            dest.unlink(missing_ok=True)
            return EnrollmentResult(
                filename=dest.name, accepted_to_library=False, active=False,
                usability=report.score, centroid_cosine=None,
                score_before=None, score_after=None, reasons=report.reasons,
            )

        # 3) embed + outlier check against current active centroid
        embed = self.speaker.embed_file(dest)
        prior_centroid = self.lib.centroid(voice_id, active_only=True)
        centroid_cos = cosine(embed, prior_centroid) if prior_centroid is not None else None
        reasons: list[str] = []
        is_outlier = centroid_cos is not None and centroid_cos < _OUTLIER_COS
        if is_outlier:
            reasons.append(f"outlier (centroid_cos={centroid_cos:.2f})")

        active_paths = self.lib.active_paths(voice_id)
        score_before = score_after = None
        active = True

        if not active_paths:
            # First clip: accept (it defines the voice).
            active = True
        elif is_outlier:
            active = False  # don't let a likely wrong-speaker clip pollute conditioning
        elif evaluate:
            # 4) measured keep/exclude
            score_before = self._score_set(voice_id, active_paths, "before")
            score_after = self._score_set(voice_id, active_paths + [str(dest)], "after")
            active = score_after >= score_before - _KEEP_EPSILON
            if not active:
                reasons.append("did not improve validation score")

        self.lib.add_clip(
            voice_id=voice_id, path=dest, duration_s=info.duration_s,
            usability=report.score, snr_db=report.snr_db, embedding=embed, active=active,
        )
        return EnrollmentResult(
            filename=dest.name, accepted_to_library=True, active=active,
            usability=report.score, centroid_cosine=centroid_cos,
            score_before=score_before, score_after=score_after, reasons=reasons,
        )
