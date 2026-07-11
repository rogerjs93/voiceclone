"""Control Piper fine-tune training from the UI (main venv) by driving the isolated
piper1-gpl venv as a *detached* subprocess.

Training is long and GPU-bound, so we launch it detached (survives across UI turns and even
a UI restart), stream its output to a per-voice log, and expose start/stop/status/export +
project info. "Continue later" = checkpoints every 1000 steps + a resume that restores
weights+optimizer+step from the latest native checkpoint.
"""
from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path

from .config import DATA_DIR, PROJECT_ROOT

PIPER_DIR = PROJECT_ROOT / "piper1-gpl"
PIPER_PY = PIPER_DIR / ".venv" / "Scripts" / "python.exe"
BASE_CKPT = (DATA_DIR / "piper" / "_base" / "es" / "es_MX" / "ald" / "medium"
             / "epoch=9999-step=1753600.ckpt")

# Windows: fully detach the child so it outlives the launcher and is killable by PID.
_DETACHED = 0x00000008 | 0x00000200  # DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP


def _paths(voice_id: str) -> dict:
    root = DATA_DIR / "piper" / voice_id
    return {
        "root": root,
        "csv": root / "dataset" / "metadata.csv",
        "audio": root / "dataset" / "wav",
        "cache": root / "cache",
        "run": root / "run",
        "ckpts": root / "run" / "checkpoints",
        "voice_dir": root / "voice",
        "config": root / "voice" / f"{voice_id}.onnx.json",
        "onnx": root / "voice" / f"{voice_id}.onnx",
        "log": root / "train.log",
        "pid": root / "run" / "train.pid",
    }


def latest_checkpoint(voice_id: str) -> tuple[Path | None, int]:
    """(checkpoint_path, global_step). Prefers last.ckpt; step parsed from epoch=*-step=*."""
    d = _paths(voice_id)["ckpts"]
    if not d.exists():
        return None, 0
    stepped = sorted(d.glob("epoch=*-step=*.ckpt"),
                     key=lambda p: int(p.stem.split("step=")[-1]))
    step = int(stepped[-1].stem.split("step=")[-1]) if stepped else 0
    last = d / "last.ckpt"
    return (last if last.exists() else (stepped[-1] if stepped else None)), step


def _tail(path: Path, n_bytes: int = 200_000) -> str:
    """Read only the last n_bytes of a (possibly huge tqdm-spammed) log — fast + fresh."""
    try:
        size = path.stat().st_size
        with open(path, "rb") as f:
            if size > n_bytes:
                f.seek(size - n_bytes)
            return f.read().decode("utf-8", "ignore")
    except Exception:
        return ""


def _progress(voice_id: str) -> tuple[int | None, int | None]:
    """(current_step, target) parsed from the latest PROGRESS line, else (None, None)."""
    log = _paths(voice_id)["log"]
    if not log.exists():
        return None, None
    last = None
    for ln in _tail(log).splitlines():
        if ln.startswith("PROGRESS step="):
            last = ln
    if not last:
        return None, None
    try:
        cur, tot = last.split("step=")[1].split("/")
        return int(cur), int(tot)
    except Exception:
        return None, None


def current_step(voice_id: str) -> int:
    """Real global_step from the latest PROGRESS line, else the filename checkpoint step."""
    cur, _ = _progress(voice_id)
    return cur if cur is not None else latest_checkpoint(voice_id)[1]


def _meta_path(voice_id: str) -> Path:
    return _paths(voice_id)["run"] / "train.meta.json"


def _fmt_dur(secs: float) -> str:
    secs = int(max(0, secs))
    h, m = secs // 3600, (secs % 3600) // 60
    return f"{h}h {m:02d}m" if h else f"{m}m"


def _pid_alive(pid: int) -> bool:
    # NB: read bytes, not text — tasklist prints in the OEM codepage (non-UTF-8),
    # which would crash a text=True decode.
    try:
        out = subprocess.run(["tasklist", "/FI", f"PID eq {pid}"],
                             capture_output=True, creationflags=0x08000000)
        return str(pid).encode() in (out.stdout or b"")
    except Exception:
        return False


def _running_pid(voice_id: str) -> int | None:
    pf = _paths(voice_id)["pid"]
    if not pf.exists():
        return None
    try:
        pid = int(pf.read_text().strip())
    except Exception:
        return None
    return pid if _pid_alive(pid) else None


def start_training(voice_id: str, max_steps: int, resume: bool) -> str:
    p = _paths(voice_id)
    if not p["csv"].exists():
        return f"⚠️ No dataset for '{voice_id}'. Build it first (piper-dataset)."
    if _running_pid(voice_id):
        return f"⏳ Training already running for '{voice_id}'. Use Stop first."

    p["run"].mkdir(parents=True, exist_ok=True)
    p["voice_dir"].mkdir(parents=True, exist_ok=True)
    cmd = [
        str(PIPER_PY), "_finetune.py",
        "--csv", str(p["csv"]), "--audio-dir", str(p["audio"]),
        "--cache-dir", str(p["cache"]), "--config-path", str(p["config"]),
        "--voice-name", voice_id, "--default-root-dir", str(p["run"]),
        "--espeak-voice", "es", "--batch-size", "2", "--segment-size", "4096",
        "--num-workers", "0", "--max-steps", str(int(max_steps)), "--ckpt-every", "1000",
    ]
    last_ckpt, _ = latest_checkpoint(voice_id)
    cur_step = current_step(voice_id)
    mode = ""
    if resume and last_ckpt is not None:
        if max_steps <= cur_step:
            return (f"⚠️ Target ({max_steps}) ≤ current step ({cur_step}). "
                    f"Set a higher target to continue training.")
        cmd += ["--resume-ckpt", str(last_ckpt)]
        mode = f"resuming from step {cur_step}"
    else:
        cmd += ["--base-ckpt", str(BASE_CKPT)]
        mode = "fresh warmstart from es_MX base"

    log_f = open(p["log"], "a", encoding="utf-8")
    log_f.write(f"\n=== start: {voice_id} max_steps={max_steps} ({mode}) ===\n")
    log_f.flush()
    proc = subprocess.Popen(cmd, cwd=str(PIPER_DIR), stdout=log_f,
                            stderr=subprocess.STDOUT, creationflags=_DETACHED,
                            close_fds=True)
    p["pid"].write_text(str(proc.pid))
    _meta_path(voice_id).write_text(json.dumps(
        {"start_time": time.time(), "start_step": cur_step, "target": int(max_steps)}))
    return (f"🚀 Training started for '{voice_id}' → {max_steps} steps ({mode}). "
            f"PID {proc.pid}. Status updates live below.")


def stop_training(voice_id: str) -> str:
    pid = _running_pid(voice_id)
    if not pid:
        return "No running training to stop. (Latest checkpoint is kept.)"
    subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"],
                   capture_output=True, creationflags=0x08000000)
    _paths(voice_id)["pid"].unlink(missing_ok=True)
    return f"🛑 Stopped training (PID {pid}). Latest checkpoint kept — resume anytime."


def training_status(voice_id: str) -> str:
    running = _running_pid(voice_id) is not None
    p_step, p_total = _progress(voice_id)
    step = p_step if p_step is not None else current_step(voice_id)

    meta = {}
    mp = _meta_path(voice_id)
    if mp.exists():
        try:
            meta = json.loads(mp.read_text())
        except Exception:
            meta = {}
    total = p_total or meta.get("target")
    finished = bool(total) and step >= total

    if running:
        state = "🟢 training"
    elif finished:
        state = "✅ finished"
    else:
        state = "⚪ idle"
    lines = [f"**Status:** {state}"]

    if total:
        pct = max(0, min(100, int(100 * step / total)))
        filled = pct // 5
        bar = "█" * filled + "░" * (20 - filled)
        lines.append(f"**Step {step:,} / {total:,}**  ·  {pct}%")
        lines.append(f"`{bar}`")
        # ETA from observed rate since this run started.
        try:
            if running and meta:
                done = step - int(meta.get("start_step", step))
                elapsed = time.time() - float(meta.get("start_time", time.time()))
                if done > 0 and step < total:
                    rate = elapsed / done
                    lines.append(f"**ETA:** ~{_fmt_dur((total - step) * rate)}  "
                                 f"·  {rate:.1f}s/step  ·  elapsed {_fmt_dur(elapsed)}")
        except Exception:
            pass
    else:
        lines.append(f"**Step:** {step}  _(waiting for first progress line…)_")

    _, ck_step = latest_checkpoint(voice_id)
    lines.append(f"**Last saved checkpoint:** step {ck_step}")
    return "  \n".join(lines)


def available_checkpoints(voice_id: str) -> list[tuple[str, str]]:
    """[(label, path)] for the Synthesize checkpoint picker — 'latest' first, then each
    saved step (newest first). Lets you audition training progress."""
    d = _paths(voice_id)["ckpts"]
    out: list[tuple[str, str]] = []
    if not d.exists():
        return out
    if (d / "last.ckpt").exists():
        out.append((f"latest (step {current_step(voice_id)})", str(d / "last.ckpt")))
    stepped = sorted(d.glob("epoch=*-step=*.ckpt"),
                     key=lambda p: int(p.stem.split("step=")[-1]), reverse=True)
    for p in stepped:
        out.append((f"step {int(p.stem.split('step=')[-1])}", str(p)))
    return out


def export_checkpoint(voice_id: str, ckpt_path: str | None) -> str:
    """Export a specific checkpoint (or latest) to the Studio voice .onnx that Synthesize
    uses. Re-exporting overwrites it, so the Studio voice always reflects what you loaded."""
    if not ckpt_path:
        last_ckpt, _ = latest_checkpoint(voice_id)
        ckpt_path = str(last_ckpt) if last_ckpt else None
    if not ckpt_path or not Path(ckpt_path).exists():
        return f"⚠️ No checkpoint to load for '{voice_id}'. Train first."
    p = _paths(voice_id)
    p["voice_dir"].mkdir(parents=True, exist_ok=True)
    r = subprocess.run(
        [str(PIPER_PY), "-m", "piper.train.export_onnx",
         "--checkpoint", ckpt_path, "--output-file", str(p["onnx"])],
        cwd=str(PIPER_DIR), capture_output=True, creationflags=0x08000000)
    if p["onnx"].exists():
        return f"✅ Loaded **{Path(ckpt_path).name}** as Studio voice '{voice_id}'. Generate to hear it."
    err = (r.stderr or r.stdout or b"").decode("utf-8", "ignore")[-600:]
    return f"⚠️ Export failed:\n```\n{err}\n```"


def export_voice(voice_id: str) -> str:
    return export_checkpoint(voice_id, None)


def project_status(voice_id: str) -> str:
    p = _paths(voice_id)
    n_clips = len(list(p["audio"].glob("*.wav"))) if p["audio"].exists() else 0
    step = current_step(voice_id)
    exported = "yes" if p["onnx"].exists() else "no"
    ck = sorted((p["ckpts"].glob("epoch=*-step=*.ckpt")) if p["ckpts"].exists() else [],
                key=lambda x: int(x.stem.split("step=")[-1]))
    ck_str = ", ".join(str(int(c.stem.split("step=")[-1])) for c in ck) or "none"
    return (f"### Project `{voice_id}`\n"
            f"- Dataset clips: **{n_clips}**\n"
            f"- Checkpoints (steps): {ck_str}\n"
            f"- Latest step: **{step}**  ·  Exported Studio voice: **{exported}**\n"
            f"- {training_status(voice_id)}")
