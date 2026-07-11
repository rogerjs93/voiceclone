"""Gradio UI for the voiceclone pipeline.

Run:  .venv/Scripts/python.exe -m voiceclone.app

Heavy models (XTTS, speaker encoder, ASR) are loaded once and shared across all tabs
so the 4GB card isn't reloaded on every action. Generation is serialized by Gradio's
queue, which suits a single-GPU box.
"""
from __future__ import annotations

import os
import shutil
from pathlib import Path

import gradio as gr

from .config import DATA_DIR, OUTPUTS_DIR, REFERENCES_DIR, load_config
from .critic import Critic
from .generate import XTTSGenerator
from .library import Library
from .optimize import Optimizer
from .piper_engine import find_piper_voice
from .prosody import extract_prosody_file
from .selector import Selector
from .speaker import SpeakerEncoder, centroid

# The two cloning modes the UI offers.
ENGINE_FAST = "⚡ Fast — XTTS (zero-shot, seconds of audio)"
ENGINE_STUDIO = "🎓 Studio — Piper (fine-tuned, minutes of audio)"

# Audio container formats accepted by the uploader. Decoding is handled by
# librosa/soundfile (libsndfile) with an audioread fallback, so anything ffmpeg/
# libsndfile can read works; these are the common ones we advertise in the picker.
SUPPORTED_AUDIO = [".wav", ".ogg", ".oga", ".opus", ".flac", ".mp3", ".m4a", ".aac", ".wma", ".webm"]

# --- shared, lazily-initialized components -----------------------------------
_cfg = load_config()
_speaker = SpeakerEncoder(device=_cfg.speaker_device)
_generator = XTTSGenerator(_cfg)
_critic = Critic(_cfg, speaker_encoder=_speaker)


def _voices() -> list[str]:
    with Library() as lib:
        return lib.voices()


def _refresh_voices():
    return gr.update(choices=_voices())


def _piper_voice_ids() -> list[str]:
    """Voice ids that have a trained + exported Piper model (Studio mode)."""
    base = DATA_DIR / "piper"
    if not base.exists():
        return []
    return [d.name for d in sorted(base.iterdir())
            if d.is_dir() and not d.name.startswith("_") and find_piper_voice(d.name)]


def _ckpt_choices(voice_id: str):
    from .piper_train_ctl import available_checkpoints
    return available_checkpoints((voice_id or "spk_es").strip())


def do_load_ckpt(voice_id: str, ckpt_path: str):
    from .piper_train_ctl import export_checkpoint
    return export_checkpoint((voice_id or "").strip(), ckpt_path)


def refresh_ckpt(voice_id: str):
    return gr.update(choices=_ckpt_choices(voice_id))


def _studio_hint() -> str:
    ids = _piper_voice_ids()
    if ids:
        return "🎓 **Studio voices ready:** " + ", ".join(f"`{v}`" for v in ids)
    return ("🎓 **No Studio (fine-tuned) voices yet.** Build one with a few minutes of "
            "audio — see `PIPER_TRAINING.md`. (Restart the app after exporting to list it.)")


def _active_refs(lib: Library, voice_id: str) -> list[Path]:
    paths = [Path(p) for p in lib.active_paths(voice_id)]
    if paths:
        return paths
    folder = REFERENCES_DIR / voice_id
    return sorted(folder.glob("*.wav")) if folder.exists() else []


# --- actions -----------------------------------------------------------------
def do_enroll(voice_id: str, files: list[str] | None, do_eval: bool):
    voice_id = (voice_id or "").strip()
    if not voice_id:
        return "⚠️ Enter a voice name first.", _clip_table(voice_id), _refresh_voices()
    if not files:
        return "⚠️ Drop one or more audio files first.", _clip_table(voice_id), _refresh_voices()

    lines = [f"### Enrolling into **{voice_id}**"]
    with Library() as lib:
        selector = Selector(_cfg, lib, generator=_generator, critic=_critic,
                            speaker_encoder=_speaker)
        for f in files:
            try:
                res = selector.enroll(voice_id, f, evaluate=do_eval)
                icon = "✅" if res.active else ("🟡" if res.accepted_to_library else "❌")
                lines.append(f"{icon} {res.summary()}")
            except Exception as exc:  # surface, don't crash the UI
                lines.append(f"❌ {Path(f).name}: error — {exc}")
        n_active = len(lib.active_paths(voice_id))
    lines.append(f"\n**Active reference clips: {n_active}**")
    return "\n\n".join(lines), _clip_table(voice_id), _refresh_voices()


def do_curate(voice_id: str):
    voice_id = (voice_id or "").strip()
    if not voice_id:
        return "⚠️ Pick a voice first.", _clip_table(voice_id)
    with Library() as lib:
        if not lib.clips(voice_id):
            return f"⚠️ No clips for '{voice_id}'.", _clip_table(voice_id)
        selector = Selector(_cfg, lib, generator=_generator, critic=_critic,
                            speaker_encoder=_speaker)
        result = selector.curate_active_set(voice_id)
    prog = " → ".join(f"{s:.3f}" for s in result.score_progression) or "n/a"
    md = (f"**Curated '{voice_id}'** — kept **{len(result.selected)}** active "
          f"(validation score {prog}).")
    if result.excluded:
        md += f"\n\nExcluded: {', '.join(result.excluded)}"
    return md, _clip_table(voice_id)


def _engine_label() -> str:
    x = _cfg.xtts
    return f"**Engine:** `{x.model_path or x.model_name}`  ·  default language `{x.language}`"


def _clip_table(voice_id: str):
    voice_id = (voice_id or "").strip()
    if not voice_id:
        return []
    with Library() as lib:
        clips = lib.clips(voice_id)
    return [
        [c.filename, "active" if c.active else "inactive",
         round(c.usability, 2), round(c.snr_db, 1)]
        for c in clips
    ]


def do_synth(voice_id: str, text: str, language: str, engine: str,
             style: str = None, contour: float = 0.6):
    voice_id = (voice_id or "").strip()
    if not voice_id or not text.strip():
        return None, "⚠️ Pick a voice and enter some text."

    # 🎓 Studio mode: the locally fine-tuned Piper voice (accent + identity baked in).
    if engine == ENGINE_STUDIO:
        from .piper_engine import PiperEngine

        eng = PiperEngine.for_voice(voice_id)
        if eng is None:
            return None, (f"⚠️ No fine-tuned Piper voice for '{voice_id}' yet. Provide "
                          f"minutes of audio and train it (see `PIPER_TRAINING.md`).")
        out = OUTPUTS_DIR / f"{voice_id}_ui_piper.wav"
        st = style if (style and style in eng.styles) else None
        eng.synthesize(text, out, style=st, contour=contour)
        note = f" · style={st}" if st else ""
        note += f" · contour={contour}" if contour else ""
        return str(out), (f"Generated with the **fine-tuned Piper** voice '{voice_id}'"
                          f"{note} (CPU).")

    # ⚡ Fast mode: XTTS zero-shot from the enrolled reference clips.
    if language.strip():
        _cfg.xtts.language = language.strip()
    with Library() as lib:
        refs = _active_refs(lib, voice_id)
    if not refs:
        return None, f"⚠️ No active reference clips for '{voice_id}'. Enroll some first (Fast mode)."
    out = OUTPUTS_DIR / f"{voice_id}_ui.wav"
    res = _generator.synthesize(text=text, speaker_wavs=refs, out_path=out,
                                language=_cfg.xtts.language)
    note = " (fell back to CPU)" if res.fell_back else ""
    return str(res.out_path), (f"Generated from {len(refs)} clip(s) on "
                               f"**{res.device}**{note}.")


def do_evaluate(voice_id: str, text: str, language: str):
    voice_id = (voice_id or "").strip()
    text = text.strip() or _cfg.validation_sentence
    if not voice_id:
        return None, "⚠️ Pick a voice."
    if language.strip():
        _cfg.xtts.language = language.strip()
    with Library() as lib:
        refs = _active_refs(lib, voice_id)
        cset = lib.centroid(voice_id)
    if not refs:
        return None, f"⚠️ No active reference clips for '{voice_id}'."
    if cset is None:
        cset = centroid(_speaker.embed_files(refs))
    out = OUTPUTS_DIR / f"{voice_id}_ui_eval.wav"
    _generator.synthesize(text=text, speaker_wavs=refs, out_path=out,
                          language=_cfg.xtts.language)
    try:
        ref_prosody = extract_prosody_file(str(refs[0]), sr=_cfg.audio.sample_rate)
    except Exception:
        ref_prosody = None
    score = _critic.score(str(out), text=text, reference_centroid=cset,
                          reference_prosody=ref_prosody, language=_cfg.xtts.language)
    md = (f"**Composite: {score.composite:.3f}**\n\n"
          f"- Speaker similarity: {score.speaker_sim:.3f}\n")
    if score.intelligibility is not None:
        md += f"- Intelligibility: {score.intelligibility:.3f} (WER {score.wer:.2f})\n"
    if score.prosody_dist is not None:
        md += f"- Prosody match: {1 - score.prosody_dist:.3f}\n"
    if score.transcript:
        md += f"\n_ASR heard:_ “{score.transcript}”"
    return str(out), md


def do_optimize(voice_id: str, text: str, n: int, language: str):
    voice_id = (voice_id or "").strip()
    if not voice_id or not text.strip():
        return None, "⚠️ Pick a voice and enter text.", []
    if language.strip():
        _cfg.xtts.language = language.strip()
    with Library() as lib:
        try:
            opt = Optimizer(_cfg, lib, generator=_generator, critic=_critic,
                            speaker_encoder=_speaker)
            result = opt.optimize(voice_id, text, max_candidates=int(n),
                                  language=_cfg.xtts.language)
        except ValueError as exc:
            return None, f"⚠️ {exc}", []
    rows = [
        [f"{c.score.composite:.3f}",
         ", ".join(f"{k}={v}" for k, v in c.params.items()) or "(baseline)",
         f"{c.score.speaker_sim:.3f}",
         f"{c.score.wer:.2f}" if c.score.wer is not None else "—"]
        for c in sorted(result.candidates, key=lambda x: -x.score.composite)
    ]
    verdict = "improved over" if result.improved() else "did not beat"
    md = (f"Best **{result.best.score.composite:.3f}** {verdict} baseline "
          f"**{result.baseline.score.composite:.3f}**  ·  params={result.best.params}")
    return str(result.best.out_path), md, rows


_BON_MAX = 6  # audio slots in the Best-takes panel


def do_best_takes(voice_id: str, text: str, n: float):
    from .best_of_n import generate_candidates

    vid = (voice_id or "").strip()
    audios = [gr.update(value=None, visible=False) for _ in range(_BON_MAX)]
    caps = [gr.update(value="", visible=False) for _ in range(_BON_MAX)]
    if not vid or not text.strip():
        return (*audios, *caps, gr.update(choices=[], value=None), {},
                "⚠️ Pick a voice and enter text.")
    try:
        cands = generate_candidates(vid, text, n=int(n), config=_cfg,
                                    speaker=_speaker, critic=_critic)
    except Exception as exc:
        return (*audios, *caps, gr.update(choices=[], value=None), {}, f"⚠️ {exc}")

    state = {}
    for i, c in enumerate(cands[:_BON_MAX]):
        audios[i] = gr.update(value=c.path, visible=True, label=f"#{c.idx}")
        st = f" · style={c.params.get('style')}" if "style" in c.params else ""
        wer = f"{c.wer:.2f}" if c.wer is not None else "—"
        caps[i] = gr.update(visible=True, value=(
            f"**#{c.idx}** — composite {c.composite:.3f} · speaker {c.speaker_sim:.3f} · "
            f"wer {wer}{st}  \n`ls={c.params['length_scale']} ns={c.params['noise_scale']} "
            f"nw={c.params['noise_w_scale']}`"))
        state[f"#{c.idx}"] = c.params
    choices = list(state.keys())
    return (*audios, *caps, gr.update(choices=choices, value=choices[0] if choices else None),
            state, f"Generated {len(cands)} takes, ranked by the critic (top = best speaker+"
                   f"intelligibility). **Listen and pick the one with the best cadence/accent.**")


def do_save_pick(voice_id: str, pick: str, state: dict):
    from .best_of_n import save_prefs

    vid = (voice_id or "").strip()
    if not pick or not state or pick not in state:
        return "⚠️ Generate takes and pick one first."
    path = save_prefs(vid, dict(state[pick]))
    return (f"✅ Saved **{pick}**'s settings as `{vid}`'s preferred defaults "
            f"({state[pick]}). Synthesize now uses them by default.")


# --- Create-voice: the AUTO pipeline (raw audio folder -> training-ready dataset) ----
def do_build(voice_id: str, folder: str, files: list[str] | None, language: str,
             whisper_device: str, use_demucs: bool):
    """Streams per-stage progress while turning a folder (or dropped files) of raw audio
    into a deduped, speaker-pruned, style-labeled, contour-analyzed multi-style dataset."""
    from .auto_pipeline import (PipelineConfig, analyze_contour, build_style_csv,
                                ingest, label_styles, paths, prune_speakers)

    vid = (voice_id or "").strip()
    if not vid:
        yield "⚠️ Enter a voice id first."
        return
    src = (folder or "").strip()
    if not src:
        if not files:
            yield "⚠️ Give a folder path, or drop audio files."
            return
        src = str(DATA_DIR / "piper" / vid / "_ingest_src")
        os.makedirs(src, exist_ok=True)
        for f in files:
            shutil.copy(f, src)
    if not Path(src).exists():
        yield f"⚠️ Folder not found: {src}"
        return

    _generator.unload()  # free the 4GB GPU for Whisper (and don't fight training)
    cfg = PipelineConfig(voice_id=vid, source_dir=src, language=(language or "es").strip(),
                         whisper_device=(whisper_device or "cuda"), use_demucs=bool(use_demucs))
    log_lines: list[str] = []
    stages = [("① Ingest + dedup", ingest), ("② Speaker prune (auto+flag)", prune_speakers),
              ("③ Style labels", label_styles), ("④ Contour analysis", analyze_contour),
              ("⑤ Build training CSV", build_style_csv)]
    md = f"### 🏗️ Building `{vid}` from `{src}`\n_(long — Whisper transcription is the slow part)_\n"
    yield md + "\n⏳ starting…"
    for title, fn in stages:
        try:
            r = fn(cfg, log_lines.append)
        except Exception as exc:
            yield md + f"\n\n❌ **{title}** failed — {exc}"
            return
        md += f"\n**{title}** — `{r.line().splitlines()[0]}`\n"
        for note in r.notes:
            md += f"  ↳ {note}\n"
        yield md
    p = paths(vid)
    md += (f"\n✅ **Dataset ready:** `{p['dataset']}`\n"
           f"Review any staged clips in `_review_speaker/`, then go to **② Train voice** "
           f"(voice id `{vid}`).")
    yield md


# --- Studio training actions (drive the piper venv via piper_train_ctl) -------
def do_load_project(voice_id: str):
    from .piper_train_ctl import project_status
    return project_status((voice_id or "spk_es").strip())


def do_train_start(voice_id: str, max_steps: float, resume: bool):
    from .piper_train_ctl import project_status, start_training
    vid = (voice_id or "").strip()
    if not vid:
        return "⚠️ Enter a voice id.", ""
    _generator.unload()  # free the 4GB GPU for the training subprocess
    msg = start_training(vid, int(max_steps), bool(resume))
    return msg, project_status(vid)


def do_train_stop(voice_id: str):
    from .piper_train_ctl import project_status, stop_training
    vid = (voice_id or "").strip()
    return stop_training(vid), project_status(vid)


def do_train_status(voice_id: str):
    from .piper_train_ctl import training_status
    return training_status((voice_id or "").strip())


def do_export_voice(voice_id: str):
    from .piper_train_ctl import export_voice, project_status
    vid = (voice_id or "").strip()
    return export_voice(vid), project_status(vid)


# --- layout ------------------------------------------------------------------
def build_ui() -> gr.Blocks:
    with gr.Blocks(title="voiceclone") as demo:
        gr.Markdown(
            "# 🎙️ voiceclone\n"
            "Three steps: **① Create** a voice's data → **② Train** it → **③ Use** it.\n"
            "- **⚡ Fast** — XTTS zero-shot from seconds of audio (Create → *Enroll references*).\n"
            "- **🎓 Studio** — a Piper model *fine-tuned* on minutes of audio (best quality + "
            "true accent). Create → *Auto pipeline*, then Train, then Use.\n\n"
            "> Only clone voices you have the right to use."
        )
        gr.Markdown(_engine_label())

        with gr.Tabs():
            # ================= ① CREATE VOICE =================
            with gr.Tab("① Create voice"):
                gr.Markdown("Turn raw audio into a voice's data — the automatic pipeline for a "
                            "**Studio** (Piper) voice, or quick reference enrollment for a **Fast** "
                            "(XTTS) voice.")
                with gr.Tabs():
                    with gr.Tab("🎓 Auto pipeline (Studio)"):
                        gr.Markdown(
                            "Give a **folder path** (any number of files, any format/length) or "
                            "drop clips. Runs: transcribe → intro-aware dedup → speaker prune "
                            "(auto + flag) → style clustering → contour analysis → training CSV. "
                            "Borderline clips are **staged** in `_review_speaker/`, not deleted. "
                            "**Don't run while training** — both need the 4GB GPU.")
                        with gr.Row():
                            bld_voice = gr.Textbox(label="New voice id",
                                                   placeholder="e.g. spk_es_maria", scale=2)
                            bld_lang = gr.Textbox(label="Language", value="es", scale=1)
                            bld_device = gr.Dropdown(label="Whisper device",
                                                     choices=["cuda", "cpu"], value="cuda", scale=1)
                            bld_demucs = gr.Checkbox(label="Demucs (usually off)",
                                                     value=False, scale=1)
                        bld_folder = gr.Textbox(label="Source folder path (best for bulk)",
                                                placeholder=r"C:\...\raw audio")
                        bld_files = gr.File(label="…or drop audio files",
                                            file_count="multiple", file_types=SUPPORTED_AUDIO,
                                            type="filepath")
                        bld_btn = gr.Button("🏗️ Build dataset", variant="primary")
                        bld_status = gr.Markdown()

                    with gr.Tab("⚡ Enroll references (Fast)"):
                        with gr.Row():
                            enr_voice = gr.Textbox(label="Voice name",
                                                   placeholder="e.g. myvoice", scale=2)
                            enr_eval = gr.Checkbox(
                                label="Measure each clip's effect (slower; a synth per clip)",
                                value=False, scale=3)
                        enr_files = gr.File(
                            label=f"Drop audio clips here ({', '.join(SUPPORTED_AUDIO)})",
                            file_count="multiple", file_types=SUPPORTED_AUDIO, type="filepath")
                        with gr.Row():
                            enr_btn = gr.Button("Enroll", variant="primary")
                            cur_btn = gr.Button("Curate (re-pick best subset)")
                        enr_status = gr.Markdown()
                        enr_table = gr.Dataframe(
                            headers=["clip", "state", "usability", "snr_db"],
                            label="Reference set", interactive=False)

            # ================= ② TRAIN VOICE =================
            with gr.Tab("② Train voice"):
                gr.Markdown(
                    "Fine-tune a **Piper** voice on the dataset from step ①. Long & GPU-heavy — "
                    "**don't run Fast/XTTS synth while this trains** (they'd fight for the 4GB). "
                    "Checkpoints save every 1000 steps; **Resume** continues from the latest "
                    "(restores weights + optimizer + step), so you can stop and continue later.")
                with gr.Row():
                    tr_voice = gr.Textbox(label="Voice id", value="spk_es", scale=2)
                    tr_load = gr.Button("Load / refresh project")
                tr_project = gr.Markdown()
                with gr.Row():
                    tr_steps = gr.Slider(label="Total target steps", minimum=1000,
                                         maximum=40000, step=1000, value=10000)
                    tr_resume = gr.Checkbox(label="Resume / continue from latest checkpoint",
                                            value=True)
                with gr.Row():
                    tr_start = gr.Button("▶ Start / Continue", variant="primary")
                    tr_stop = gr.Button("⏹ Stop (keeps checkpoint)")
                    tr_refresh = gr.Button("↻ Refresh now")
                tr_status = gr.Markdown("_(status auto-refreshes every 5s)_")
                tr_timer = gr.Timer(5.0)
                tr_export = gr.Button("📦 Export latest checkpoint → Studio voice")
                tr_export_status = gr.Markdown()

            # ================= ③ USE VOICE =================
            with gr.Tab("③ Use voice"):
                with gr.Tabs():
                    with gr.Tab("Synthesize"):
                        syn_engine = gr.Radio([ENGINE_FAST, ENGINE_STUDIO], value=ENGINE_STUDIO,
                                              label="Mode")
                        gr.Markdown(_studio_hint())
                        syn_voice = gr.Dropdown(label="Voice", choices=_voices(), value="spk_es",
                                                allow_custom_value=True,
                                                info="Fast: an enrolled voice. Studio: a fine-tuned voice id (e.g. spk_es).")
                        with gr.Row():
                            syn_ckpt = gr.Dropdown(
                                label="🎓 Studio checkpoint (audition training progress)",
                                choices=_ckpt_choices("spk_es"), scale=3)
                            syn_ckpt_refresh = gr.Button("↻ Refresh", scale=1)
                            syn_load = gr.Button("Load checkpoint", scale=1)
                        syn_load_status = gr.Markdown()
                        syn_text = gr.Textbox(label="Text", lines=3,
                                              value="Hola, esta es mi voz clonada.")
                        syn_lang = gr.Textbox(label="Language code (Fast/XTTS only)", value="es",
                                              scale=1)
                        with gr.Row():
                            syn_style = gr.Dropdown(label="🎓 Style (Studio)",
                                                    choices=["calm", "neutral", "emphatic"],
                                                    value="neutral", allow_custom_value=True,
                                                    scale=1)
                            syn_contour = gr.Slider(
                                label="Natural contour (emphatic edges, Studio)",
                                minimum=0, maximum=1, step=0.1, value=0.6, scale=2)
                        syn_btn = gr.Button("Generate", variant="primary")
                        syn_audio = gr.Audio(label="Output", type="filepath")
                        syn_status = gr.Markdown()

                    with gr.Tab("Best takes (cadence/accent)"):
                        gr.Markdown(
                            "Generate several takes of a line (varied pace / expressiveness / "
                            "cadence + style), **critic-ranked**. Listen and pick the one whose "
                            "**cadence and accent** you like best — the critic can't judge those, "
                            "you can. Its settings become this voice's default. The realistic "
                            "alternative to GRPO/RL.")
                        with gr.Row():
                            bon_voice = gr.Textbox(label="Voice id", value="spk_es", scale=2)
                            bon_n = gr.Slider(label="Takes", minimum=2, maximum=6, step=1, value=4)
                        bon_text = gr.Textbox(label="Text", lines=2,
                                              value="Buenos días, hoy les contaré una historia de Costa Rica.")
                        bon_btn = gr.Button("Generate takes", variant="primary")
                        bon_status = gr.Markdown()
                        bon_audios, bon_caps = [], []
                        for i in range(_BON_MAX):
                            bon_audios.append(gr.Audio(label=f"#{i}", type="filepath",
                                                       visible=False))
                            bon_caps.append(gr.Markdown(visible=False))
                        bon_state = gr.State({})
                        with gr.Row():
                            bon_pick = gr.Radio(choices=[], label="Best take (cadence/accent)")
                            bon_save = gr.Button("Save picked as preferred")
                        bon_save_status = gr.Markdown()

                    with gr.Tab("Evaluate (critic)"):
                        ev_voice = gr.Dropdown(label="Voice", choices=_voices(),
                                               allow_custom_value=True)
                        ev_text = gr.Textbox(label="Text (blank = validation sentence)", lines=2)
                        ev_lang = gr.Textbox(label="Language code (optional)", value="en")
                        ev_btn = gr.Button("Generate + score", variant="primary")
                        ev_audio = gr.Audio(label="Output", type="filepath")
                        ev_status = gr.Markdown()

                    with gr.Tab("Optimize"):
                        op_voice = gr.Dropdown(label="Voice", choices=_voices(),
                                               allow_custom_value=True)
                        op_text = gr.Textbox(label="Text", lines=2,
                                             value="Searching for the best generation settings.")
                        op_n = gr.Slider(label="Candidates (besides baseline)", minimum=1,
                                         maximum=6, step=1, value=3)
                        op_lang = gr.Textbox(label="Language code (optional)", value="en")
                        op_btn = gr.Button("Search", variant="primary")
                        op_audio = gr.Audio(label="Best output", type="filepath")
                        op_status = gr.Markdown()
                        op_table = gr.Dataframe(
                            headers=["composite", "params", "speaker", "wer"],
                            label="Candidates", interactive=False)

        # wiring
        bld_btn.click(do_build,
                      [bld_voice, bld_folder, bld_files, bld_lang, bld_device, bld_demucs],
                      [bld_status])
        enr_btn.click(do_enroll, [enr_voice, enr_files, enr_eval],
                      [enr_status, enr_table, syn_voice])
        tr_load.click(do_load_project, [tr_voice], [tr_project])
        tr_start.click(do_train_start, [tr_voice, tr_steps, tr_resume],
                       [tr_status, tr_project])
        tr_stop.click(do_train_stop, [tr_voice], [tr_status, tr_project])
        tr_refresh.click(do_train_status, [tr_voice], [tr_status])
        tr_timer.tick(do_train_status, [tr_voice], [tr_status])
        tr_export.click(do_export_voice, [tr_voice], [tr_export_status, tr_project])
        bon_btn.click(do_best_takes, [bon_voice, bon_text, bon_n],
                      bon_audios + bon_caps + [bon_pick, bon_state, bon_status])
        bon_save.click(do_save_pick, [bon_voice, bon_pick, bon_state], [bon_save_status])
        # keep the other dropdowns fresh too
        enr_btn.click(lambda: (_refresh_voices(), _refresh_voices()), None,
                      [ev_voice, op_voice])
        cur_btn.click(do_curate, [enr_voice], [enr_status, enr_table])
        syn_btn.click(do_synth, [syn_voice, syn_text, syn_lang, syn_engine, syn_style,
                                 syn_contour], [syn_audio, syn_status])
        syn_voice.change(refresh_ckpt, [syn_voice], [syn_ckpt])
        syn_ckpt_refresh.click(refresh_ckpt, [syn_voice], [syn_ckpt])
        syn_load.click(do_load_ckpt, [syn_voice, syn_ckpt], [syn_load_status])
        ev_btn.click(do_evaluate, [ev_voice, ev_text, ev_lang], [ev_audio, ev_status])
        op_btn.click(do_optimize, [op_voice, op_text, op_n, op_lang],
                     [op_audio, op_status, op_table])

    return demo


def main():
    build_ui().queue().launch(server_name="127.0.0.1", inbrowser=True)


if __name__ == "__main__":
    main()
