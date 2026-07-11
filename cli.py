"""Command-line interface.

  enroll   <voice_id> <clip...>   quality-gate + select clip(s) into the reference set
  synth    <voice_id> --text ...  generate speech from the active reference set
  evaluate <voice_id> --text ...  generate + score with the critic
  optimize <voice_id> --text ...  search params, keep the best-scoring generation
  refine   <voice_id>             learn per-clip conditioning weights (reconstruction loop)
  curate   <voice_id>             re-pick the best-scoring active reference subset
  list     [voice_id]             list voices / a voice's clips (active flag shown)
  fetch-model <hf_repo_id>        download an XTTS fine-tune (e.g. LatAm Spanish) + use it
  use-model [path] [--default]    select the XTTS engine (local fine-tune or base)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .config import CONFIG_FILE, OUTPUTS_DIR, PROJECT_ROOT, REFERENCES_DIR, load_config


def _voice_dir(voice_id: str) -> Path:
    return REFERENCES_DIR / voice_id


def _fallback_wavs(voice_id: str) -> list[Path]:
    d = _voice_dir(voice_id)
    return sorted(d.glob("*.wav")) if d.exists() else []


def _active_refs(library, voice_id: str) -> list[Path]:
    """Active clips from the library, falling back to any wavs in the voice dir."""
    paths = [Path(p) for p in library.active_paths(voice_id)]
    return paths or _fallback_wavs(voice_id)


# --- commands ----------------------------------------------------------------
def cmd_enroll(args: argparse.Namespace) -> int:
    from .library import Library
    from .selector import Selector

    cfg = load_config()
    with Library() as lib:
        selector = Selector(cfg, lib)
        any_active = False
        for clip in args.clips:
            clip = Path(clip)
            if not clip.exists():
                print(f"  ! missing: {clip}", file=sys.stderr)
                continue
            result = selector.enroll(args.voice_id, clip, evaluate=not args.no_eval)
            print("  " + result.summary())
            any_active = any_active or result.active
        active = lib.active_paths(args.voice_id)
        print(f"Voice '{args.voice_id}': {len(active)} active reference clip(s).")
    return 0 if any_active else 1


def cmd_synth(args: argparse.Namespace) -> int:
    from .generate import XTTSGenerator
    from .library import Library
    from .refine import load_recipe

    cfg = load_config()
    if args.language:
        cfg.xtts.language = args.language

    out_path = Path(args.out) if args.out else OUTPUTS_DIR / f"{args.voice_id}.wav"

    # Piper engine: use a locally fine-tuned voice (.onnx) — no XTTS refs needed.
    if args.engine == "piper":
        from .piper_engine import PiperEngine

        from .best_of_n import load_prefs

        engine = PiperEngine.for_voice(args.voice_id)
        if engine is None:
            print(f"No trained Piper voice for '{args.voice_id}'. Train + export first "
                  f"(see PIPER_TRAINING.md).", file=sys.stderr)
            return 1
        prefs = {} if args.no_prefs else (load_prefs(args.voice_id) or {})
        style = args.style or prefs.get("style")
        if engine.styles and style:
            print(f"Styles available: {', '.join(engine.styles)}  (using: {style})")
        outp = engine.synthesize(
            args.text, out_path, style=style, length_scale=prefs.get("length_scale"),
            noise_scale=prefs.get("noise_scale"), noise_w_scale=prefs.get("noise_w_scale"),
            contour=args.contour)
        tag = f" style={style}" if (engine.styles and style) else ""
        tag += " +prefs" if prefs else ""
        print(f"Wrote {outp}  [piper{tag}]")
        return 0

    with Library() as lib:
        refs = [Path(p) for p in args.ref] if args.ref else _active_refs(lib, args.voice_id)
    if not refs:
        print(f"No reference clips for voice '{args.voice_id}'. Run `enroll` first.",
              file=sys.stderr)
        return 1

    gen = XTTSGenerator(cfg)

    # Use a learned reconstruction recipe (per-clip weights + params) when available,
    # unless the user passed explicit --ref or --no-recipe.
    recipe = None if (args.no_recipe or args.ref) else load_recipe(args.voice_id)
    if recipe:
        rpaths = [Path(p) for p in recipe.get("paths", []) if Path(p).exists()]
        weights = recipe.get("weights", [])
        if rpaths and len(rpaths) == len(weights):
            print(f"Synthesizing with learned recipe ({len(rpaths)} weighted clip(s))...")
            outp = gen.synthesize_weighted(
                args.text, rpaths, weights, out_path,
                language=cfg.xtts.language, param_overrides=recipe.get("params"))
            print(f"Wrote {outp}  [recipe]")
            return 0

    print(f"Synthesizing with {len(refs)} reference clip(s) on device='{cfg.device}'...")
    result = gen.synthesize(text=args.text, speaker_wavs=refs, out_path=out_path)
    note = " (fell back to CPU)" if result.fell_back else ""
    print(f"Wrote {result.out_path}  [ran on {result.device}{note}]")
    return 0


def cmd_evaluate(args: argparse.Namespace) -> int:
    from .critic import Critic
    from .generate import XTTSGenerator
    from .library import Library
    from .prosody import extract_prosody_file
    from .speaker import SpeakerEncoder, centroid

    cfg = load_config()
    if args.language:
        cfg.xtts.language = args.language
    text = args.text or cfg.validation_sentence

    with Library() as lib:
        refs = _active_refs(lib, args.voice_id)
        if not refs:
            print(f"No reference clips for voice '{args.voice_id}'.", file=sys.stderr)
            return 1
        spk = SpeakerEncoder(device=cfg.speaker_device)
        cset = lib.centroid(args.voice_id)
        if cset is None:
            cset = centroid(spk.embed_files(refs))

    out_path = Path(args.out) if args.out else OUTPUTS_DIR / f"{args.voice_id}_eval.wav"
    gen = XTTSGenerator(cfg)
    res = gen.synthesize(text=text, speaker_wavs=refs, out_path=out_path,
                         language=cfg.xtts.language)
    try:
        ref_prosody = extract_prosody_file(str(refs[0]), sr=cfg.audio.sample_rate)
    except Exception:
        ref_prosody = None
    critic = Critic(cfg, speaker_encoder=spk)
    score = critic.score(str(out_path), text=text, reference_centroid=cset,
                         reference_prosody=ref_prosody, language=cfg.xtts.language)
    print(f"Generated: {out_path}  [ran on {res.device}]")
    print("Critic:    " + score.summary())
    if score.transcript:
        print(f"ASR heard: {score.transcript!r}")
    return 0


def cmd_optimize(args: argparse.Namespace) -> int:
    from .library import Library
    from .optimize import Optimizer

    cfg = load_config()
    if args.language:
        cfg.xtts.language = args.language
    with Library() as lib:
        opt = Optimizer(cfg, lib)
        result = opt.optimize(args.voice_id, args.text,
                              max_candidates=args.candidates, language=cfg.xtts.language)
    print("Candidates (sorted):")
    for c in sorted(result.candidates, key=lambda x: -x.score.composite):
        print("  " + c.summary())
    verdict = "improved over" if result.improved() else "did not beat"
    print(f"\nBest {verdict} baseline ({result.baseline.score.composite:.3f}).")
    print(f"Best output: {result.best.out_path}  params={result.best.params}")
    return 0


def cmd_piper_dataset(args: argparse.Namespace) -> int:
    from .critic import ASR
    from .piper_dataset import build_dataset

    cfg = load_config()
    asr = ASR(model_size=args.asr_model or cfg.asr_model,
              device=args.asr_device or cfg.asr_device,
              compute_type=cfg.asr_compute_type)
    print(f"Building Piper dataset for '{args.voice_id}' from {args.source}\n"
          f"(transcribing with faster-whisper '{args.asr_model or cfg.asr_model}' "
          f"lang={args.language}; this is a one-time pass)...")
    res = build_dataset(args.voice_id, args.source, asr, language=args.language,
                        limit=args.limit)
    print(res.summary())
    return 0 if res.kept else 1


def cmd_build(args: argparse.Namespace) -> int:
    """One-command auto-pipeline: raw audio folder -> training-ready multi-style dataset."""
    from .auto_pipeline import PipelineConfig, run

    cfg = PipelineConfig(
        voice_id=args.voice_id, source_dir=args.source, language=args.language,
        whisper_model=args.whisper_model, whisper_device=args.whisper_device,
        speaker_thr=args.speaker_thr, use_demucs=args.demucs,
        dedup=not args.no_dedup,
    )
    if args.styles:
        cfg.styles = tuple(s.strip() for s in args.styles.split(",") if s.strip())
    results = run(cfg)
    return 0 if results and results[0].kept else 1


def cmd_refine(args: argparse.Namespace) -> int:
    from .library import Library
    from .refine import Refiner

    cfg = load_config()
    if args.language:
        cfg.xtts.language = args.language
    with Library() as lib:
        if not lib.clips(args.voice_id):
            print(f"No clips for voice '{args.voice_id}'.", file=sys.stderr)
            return 1
        refiner = Refiner(cfg, lib)
        print(f"Refining '{args.voice_id}' (budget={args.budget}; runs several short "
              f"syntheses per clip — this takes a few minutes)...")
        result = refiner.refine(args.voice_id, budget=args.budget, val_text=args.text,
                                language=cfg.xtts.language, seed=args.seed)
    print(result.summary())
    return 0


def cmd_best_of_n(args: argparse.Namespace) -> int:
    from .best_of_n import generate_candidates, save_prefs

    cfg = load_config()
    cands = generate_candidates(args.voice_id, args.text, n=args.n, config=cfg)
    print(f"Best-of-{args.n} for '{args.voice_id}' (critic-ranked; listen + pick for cadence/accent):")
    for c in cands:
        st = f" style={c.params.get('style')}" if "style" in c.params else ""
        print(f"  #{c.idx}  composite={c.composite:.3f}  speaker={c.speaker_sim:.3f}  "
              f"wer={c.wer if c.wer is not None else '-'}  "
              f"ls={c.params['length_scale']} ns={c.params['noise_scale']} "
              f"nw={c.params['noise_w_scale']}{st}\n      {c.path}")
    if args.save_best and cands:
        best = cands[0]
        p = dict(best.params)
        print(f"Saved top candidate's settings as preferred: {save_prefs(args.voice_id, p)}")
    return 0


def cmd_compare(args: argparse.Namespace) -> int:
    """A/B the same text: XTTS zero-shot vs the fine-tuned Piper voice, scored by the
    critic against the speaker's real clips."""
    from .critic import Critic
    from .generate import XTTSGenerator
    from .piper_engine import PiperEngine, dataset_sample_clips
    from .prosody import extract_prosody_file
    from .speaker import SpeakerEncoder, centroid

    cfg = load_config()
    if args.language:
        cfg.xtts.language = args.language

    refs = dataset_sample_clips(args.voice_id, k=args.k)
    if not refs:
        print(f"No speaker clips at data/piper/{args.voice_id}/dataset/wav. "
              f"Run `piper-dataset` first.", file=sys.stderr)
        return 1
    piper = PiperEngine.for_voice(args.voice_id)
    if piper is None:
        print(f"No trained Piper voice for '{args.voice_id}'. Train + export first.",
              file=sys.stderr)
        return 1

    spk = SpeakerEncoder(device=cfg.speaker_device)
    cset = centroid(spk.embed_files(refs))
    try:
        ref_prosody = extract_prosody_file(str(refs[0]), sr=cfg.audio.sample_rate)
    except Exception:
        ref_prosody = None
    critic = Critic(cfg, speaker_encoder=spk)

    results = {}
    # XTTS (zero-shot from the same speaker clips)
    xtts_out = OUTPUTS_DIR / f"{args.voice_id}_cmp_xtts.wav"
    XTTSGenerator(cfg).synthesize(text=args.text, speaker_wavs=refs, out_path=xtts_out,
                                  language=cfg.xtts.language)
    results["XTTS (zero-shot)"] = (xtts_out, critic.score(
        str(xtts_out), args.text, cset, reference_prosody=ref_prosody,
        language=cfg.xtts.language))
    # Piper (fine-tuned)
    piper_out = OUTPUTS_DIR / f"{args.voice_id}_cmp_piper.wav"
    piper.synthesize(args.text, piper_out)
    results["Piper (fine-tuned)"] = (piper_out, critic.score(
        str(piper_out), args.text, cset, reference_prosody=ref_prosody,
        language=cfg.xtts.language))

    print(f"\nA/B for '{args.voice_id}' on: {args.text!r}\n" + "-" * 60)
    for name, (path, score) in results.items():
        print(f"{name:22s} {score.summary()}")
        print(f"{'':22s} -> {path}")
    return 0


def cmd_curate(args: argparse.Namespace) -> int:
    from .library import Library
    from .selector import Selector

    cfg = load_config()
    with Library() as lib:
        if not lib.clips(args.voice_id):
            print(f"No clips for voice '{args.voice_id}'.", file=sys.stderr)
            return 1
        selector = Selector(cfg, lib)
        print(f"Curating '{args.voice_id}' (this synthesizes the validation sentence "
              f"several times)...")
        result = selector.curate_active_set(args.voice_id)
    print(result.summary())
    return 0


def cmd_fetch_model(args: argparse.Namespace) -> int:
    from huggingface_hub import snapshot_download

    dest = PROJECT_ROOT / "models" / args.repo_id.split("/")[-1]
    print(f"Downloading {args.repo_id} -> {dest} ...")
    path = Path(snapshot_download(repo_id=args.repo_id, local_dir=str(dest)))
    print(f"Downloaded to {path}")
    if args.activate:
        cfg = load_config()
        cfg.xtts.model_path = str(path)
        cfg.xtts.config_path = str(path / "config.json")
        cfg.to_json(CONFIG_FILE)
        print(f"Activated as the engine (wrote {CONFIG_FILE}). CLI + UI now use it.\n"
              f"Restart the UI to pick it up. Revert with:  voiceclone use-model --default")
    else:
        print(f"To use it later:  voiceclone use-model \"{path}\"")
    return 0


def cmd_use_model(args: argparse.Namespace) -> int:
    cfg = load_config()
    if args.default:
        cfg.xtts.model_path = None
        cfg.xtts.config_path = None
    elif args.model_path:
        mp = Path(args.model_path)
        cfg.xtts.model_path = str(mp)
        cfg.xtts.config_path = args.config_path or str(mp / "config.json")
    else:
        print("Provide a checkpoint path, or --default to revert to base XTTS.",
              file=sys.stderr)
        return 1
    cfg.to_json(CONFIG_FILE)
    print(f"Engine set to: {cfg.xtts.model_path or cfg.xtts.model_name}\n"
          f"Wrote {CONFIG_FILE}. Restart the UI to pick it up.")
    return 0


def cmd_list(args: argparse.Namespace) -> int:
    from .library import Library

    load_config()
    with Library() as lib:
        if args.voice_id:
            clips = lib.clips(args.voice_id)
            print(f"Voice '{args.voice_id}': {len(clips)} clip(s)")
            for c in clips:
                flag = "active " if c.active else "inactive"
                print(f"  [{flag}] {c.filename}  usability={c.usability:.2f} "
                      f"snr={c.snr_db:.1f}dB")
            return 0
        voices = lib.voices()
    if not voices:
        print("No voices enrolled yet.")
        return 0
    with Library() as lib:
        for v in voices:
            print(f"{v}  ({len(lib.active_paths(v))} active clip(s))")
    return 0


# --- parser ------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="voiceclone", description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)

    pe = sub.add_parser("enroll", help="quality-gate + select clip(s) into a voice")
    pe.add_argument("voice_id")
    pe.add_argument("clips", nargs="+")
    pe.add_argument("--no-eval", action="store_true",
                    help="skip the measured keep/exclude step (quality gate only)")
    pe.set_defaults(func=cmd_enroll)

    ps = sub.add_parser("synth", help="generate speech for a voice")
    ps.add_argument("voice_id")
    ps.add_argument("--text", required=True)
    ps.add_argument("--out")
    ps.add_argument("--language")
    ps.add_argument("--ref", nargs="*", help="explicit reference wavs (bypass voice set)")
    ps.add_argument("--no-recipe", action="store_true",
                    help="ignore any learned reconstruction recipe for this voice")
    ps.add_argument("--engine", choices=["xtts", "piper"], default="xtts",
                    help="xtts (zero-shot, default) or piper (locally fine-tuned voice)")
    ps.add_argument("--style", default=None,
                    help="piper multi-style voice: delivery style (e.g. calm/neutral/emphatic)")
    ps.add_argument("--no-prefs", action="store_true",
                    help="ignore the voice's saved preferred settings")
    ps.add_argument("--contour", type=float, default=0.6,
                    help="natural intra-sentence energy arc strength 0-1 (0=off, default 0.6)")
    ps.set_defaults(func=cmd_synth)

    pv = sub.add_parser("evaluate", help="generate + score with the critic")
    pv.add_argument("voice_id")
    pv.add_argument("--text", help="text to speak (default: config validation sentence)")
    pv.add_argument("--out")
    pv.add_argument("--language")
    pv.set_defaults(func=cmd_evaluate)

    po = sub.add_parser("optimize", help="search params, keep best-scoring generation")
    po.add_argument("voice_id")
    po.add_argument("--text", required=True)
    po.add_argument("--candidates", type=int, default=4)
    po.add_argument("--language")
    po.set_defaults(func=cmd_optimize)

    pd = sub.add_parser("piper-dataset",
                        help="build a Piper fine-tune dataset (resample + transcribe) from a clips folder")
    pd.add_argument("voice_id")
    pd.add_argument("--from", dest="source", required=True, help="folder of clean utterance wavs")
    pd.add_argument("--language", default="es", help="ASR + espeak language (default es)")
    pd.add_argument("--asr-model", default=None, help="faster-whisper size (default config: base)")
    pd.add_argument("--asr-device", default=None)
    pd.add_argument("--limit", type=int, default=None, help="cap clips (for a quick smoke test)")
    pd.set_defaults(func=cmd_piper_dataset)

    pb = sub.add_parser("build",
                        help="AUTO pipeline: ingest any audio folder -> deduped, speaker-pruned, "
                             "style-labeled, contour-analyzed training dataset (one command)")
    pb.add_argument("voice_id")
    pb.add_argument("--from", dest="source", required=True, help="folder of raw audio (any format/length)")
    pb.add_argument("--language", default="es", help="ASR + espeak language (default es)")
    pb.add_argument("--whisper-model", default="medium", help="faster-whisper size (default medium)")
    pb.add_argument("--whisper-device", default="cuda", help="cuda|cpu (auto-falls back to cpu)")
    pb.add_argument("--styles", default=None, help="comma list, low->high energy (default calm,neutral,emphatic)")
    pb.add_argument("--speaker-thr", type=float, default=None, help="override auto speaker-outlier threshold")
    pb.add_argument("--demucs", action="store_true", help="vocal-separate clips (default OFF — adds artifacts)")
    pb.add_argument("--no-dedup", action="store_true", help="disable intro-aware cross-file dedup")
    pb.set_defaults(func=cmd_build)

    pr = sub.add_parser("refine",
                        help="learn per-clip conditioning weights via the reconstruction loop")
    pr.add_argument("voice_id")
    pr.add_argument("--budget", type=int, default=6,
                    help="number of search candidates (cost ~ (1+budget)*n_clips synths)")
    pr.add_argument("--text", help="validation sentence for the before/after critic check")
    pr.add_argument("--language")
    pr.add_argument("--seed", type=int, default=0)
    pr.set_defaults(func=cmd_refine)

    pc = sub.add_parser("curate", help="re-pick the best-scoring active reference subset")
    pc.add_argument("voice_id")
    pc.set_defaults(func=cmd_curate)

    pbon = sub.add_parser("best-of-n",
                          help="generate N candidate takes, critic-ranked, for you to pick")
    pbon.add_argument("voice_id")
    pbon.add_argument("--text", required=True)
    pbon.add_argument("--n", type=int, default=6)
    pbon.add_argument("--save-best", action="store_true",
                      help="save the top-ranked candidate's settings as the voice's prefs")
    pbon.set_defaults(func=cmd_best_of_n)

    pcmp = sub.add_parser("compare",
                          help="A/B XTTS zero-shot vs fine-tuned Piper voice via the critic")
    pcmp.add_argument("voice_id")
    pcmp.add_argument("--text", required=True)
    pcmp.add_argument("--language", default="es")
    pcmp.add_argument("--k", type=int, default=8, help="speaker reference clips to use/score against")
    pcmp.set_defaults(func=cmd_compare)

    pl = sub.add_parser("list", help="list voices or a voice's clips")
    pl.add_argument("voice_id", nargs="?")
    pl.set_defaults(func=cmd_list)

    pf = sub.add_parser("fetch-model",
                        help="download an XTTS fine-tune from HuggingFace and use it")
    pf.add_argument("repo_id", help="e.g. marianbasti/XTTS-v2-argentinian-spanish")
    pf.add_argument("--no-activate", dest="activate", action="store_false",
                    help="download only; don't switch the engine")
    pf.set_defaults(activate=True, func=cmd_fetch_model)

    pm = sub.add_parser("use-model",
                        help="select the XTTS engine (local fine-tune dir, or --default)")
    pm.add_argument("model_path", nargs="?",
                    help="checkpoint directory; omit with --default to reset")
    pm.add_argument("--config-path")
    pm.add_argument("--default", action="store_true",
                    help="revert to the base multilingual XTTS")
    pm.set_defaults(func=cmd_use_model)

    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
