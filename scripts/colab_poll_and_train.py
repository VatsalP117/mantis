#!/usr/bin/env python3
"""Poll Google Colab until a GPU is available, hold the session, and run Phase 4 training.

Unlike `scripts/check_colab_gpus.py` (which immediately tears down allocated VMs),
this script keeps the first successfully allocated GPU session alive and either:
  1. Hands it off (`--acquire-only`) with `colab url` + macOS desktop notification, or
  2. Automatically uploads Mantis code + frozen evals, runs Phase 4 data prep &
     training on the GPU, downloads checkpoints/metrics locally, and cleanly stops
     the VM in a `finally` block so zero compute units are leaked.

Examples:
    # Keep polling until any of A100, L4, G4, T4 is available and hold the session
    python3 scripts/colab_poll_and_train.py --acquire-only --gpus A100,L4,G4,T4 --interval 45

    # Poll until A100 or L4 is available, then run the full Phase 4 pilot end-to-end
    python3 scripts/colab_poll_and_train.py --gpus A100,L4,G4,T4 --preset colab_pilot --run-name pilot_v1

    # Reuse an already-acquired live session without re-polling
    python3 scripts/colab_poll_and_train.py --reuse-session -s mantis-p4 --preset colab_sft_640 --run-name sft640_v1
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import shlex
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

# Approximate Colab compute-unit burn rates (CUs / hour) for transparent budget estimates.
APPROX_CU_PER_HOUR: dict[str, float] = {
    "T4": 1.2,
    "L4": 4.8,
    "G4": 6.0,
    "A100": 11.8,
    "H100": 24.0,
}

DEFAULT_GPU_PRIORITY = ["A100", "L4", "G4", "T4"]


@dataclass
class AttemptRecord:
    round_num: int
    timestamp_utc: str
    requested_gpu: str
    status: str  # ACQUIRED | UNAVAILABLE | REFUSED | REJECTED | TIMEOUT | ERROR
    assigned_gpu: str | None
    http_status: int | None
    elapsed_s: float
    detail: str


@dataclass
class AcquiredSession:
    session_name: str
    requested_gpu: str
    assigned_gpu: str
    rounds_waited: int
    total_wait_s: float
    balance_before: float | None
    gpu_hardware_name: str | None = None
    vram_mb: int | None = None
    browser_url: str | None = None
    reused: bool = False
    attempts: list[AttemptRecord] = field(default_factory=list)


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _ensure_colab_cli() -> str:
    colab_bin = shutil.which("colab")
    if not colab_bin:
        raise RuntimeError(
            "`colab` CLI not found on PATH. Install it with: uv tool install google-colab-cli"
        )
    return colab_bin


def _extract_last_http_status(text: str) -> int | None:
    last_req_idx = text.rfind("colab_cli.client - DEBUG - Request:")
    tail = text[last_req_idx:] if last_req_idx != -1 else text
    matches = re.findall(r"Response:\s+(\d{3})\b", tail)
    return int(matches[-1]) if matches else None


def _extract_assigned_accelerator(text: str) -> str | None:
    for line in reversed(text.splitlines()):
        s = line.strip()
        if s.startswith("{") and '"accelerator"' in s:
            try:
                payload = json.loads(s)
                acc = payload.get("accelerator")
                if isinstance(acc, str) and acc.strip():
                    return acc.strip().upper()
            except json.JSONDecodeError:
                continue
    return None


def fetch_ccu_info(colab_bin: str) -> dict[str, Any]:
    """Query `/tun/m/ccu-info` via `colab --logtostderr usage` (0 CUs)."""
    proc = subprocess.run(
        [colab_bin, "--logtostderr", "usage"],
        capture_output=True,
        text=True,
        timeout=30,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"`colab usage` failed (exit {proc.returncode}): "
            f"{(proc.stderr or proc.stdout).strip()[:200]}"
        )
    combined = proc.stderr + "\n" + proc.stdout
    for line in combined.splitlines():
        s = line.strip()
        if s.startswith("{") and '"currentBalance"' in s:
            return json.loads(s)
    raise RuntimeError("Could not parse `/tun/m/ccu-info` JSON from `colab usage`.")


def stop_session(colab_bin: str, session_name: str) -> bool:
    """Release a live Colab VM cleanly."""
    try:
        proc = subprocess.run(
            [colab_bin, "stop", "-s", session_name],
            capture_output=True,
            text=True,
            timeout=30,
        )
        return proc.returncode == 0
    except Exception:
        return False


def check_session_exists(colab_bin: str, session_name: str) -> bool:
    """Return True if `session_name` is currently listed in `colab status`."""
    try:
        proc = subprocess.run(
            [colab_bin, "status", "-s", session_name],
            capture_output=True,
            text=True,
            timeout=20,
        )
        return proc.returncode == 0
    except Exception:
        return False


def get_session_url(colab_bin: str, session_name: str) -> str | None:
    try:
        proc = subprocess.run(
            [colab_bin, "url", "-s", session_name],
            capture_output=True,
            text=True,
            timeout=20,
        )
        if proc.returncode != 0:
            return None
        for line in proc.stdout.splitlines():
            s = line.strip()
            if s.startswith("http://") or s.startswith("https://"):
                return s
        return None
    except Exception:
        return None


def inspect_remote_gpu(colab_bin: str, session_name: str) -> tuple[str | None, int | None]:
    """Run `nvidia-smi` inside the session to determine exact GPU model and VRAM (MB)."""
    code = (
        "import subprocess\n"
        "out = subprocess.check_output(\n"
        "    ['nvidia-smi', '--query-gpu=name,memory.total', '--format=csv,noheader,nounits'],\n"
        "    text=True\n"
        ").strip().splitlines()[0]\n"
        "print('MANTIS_GPU_INFO::' + out)\n"
    )
    try:
        proc = subprocess.run(
            [colab_bin, "exec", "-s", session_name, "--timeout", "45"],
            input=code,
            capture_output=True,
            text=True,
            timeout=60,
        )
        if proc.returncode != 0:
            return None, None
        for line in proc.stdout.splitlines():
            if "MANTIS_GPU_INFO::" in line:
                payload = line.split("MANTIS_GPU_INFO::", 1)[1].strip()
                parts = [p.strip() for p in payload.split(",")]
                if len(parts) >= 2:
                    return parts[0], int(float(parts[1]))
    except Exception:
        return None, None
    return None, None


def send_macos_notification(title: str, message: str) -> None:
    """Best-effort macOS notification + terminal bell when a GPU is acquired."""
    try:
        sys.stdout.write("\a")
        sys.stdout.flush()
    except Exception:
        pass
    if sys.platform != "darwin":
        return
    osascript = shutil.which("osascript")
    if not osascript:
        return
    safe_title = title.replace('"', "'")
    safe_msg = message.replace('"', "'")
    try:
        subprocess.run(
            [osascript, "-e", f'display notification "{safe_msg}" with title "{safe_title}"'],
            capture_output=True,
            timeout=5,
        )
    except Exception:
        pass


def try_allocate_gpu(
    colab_bin: str,
    session_name: str,
    gpu: str,
    *,
    timeout_s: int = 35,
    high_mem: bool = False,
    round_num: int = 1,
    runner: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
) -> AttemptRecord:
    """Attempt a single non-retrying `colab new` for `gpu` and KEEP the session if it succeeds."""
    env = os.environ.copy()
    env["COLAB_CLI_ASSIGN_RETRIES"] = "0"
    env["COLAB_CLI_REQUEST_TIMEOUT"] = str(timeout_s)

    cmd = [colab_bin, "--logtostderr", "new", "-s", session_name, "--gpu", gpu]
    if high_mem:
        cmd.append("--high-mem")

    t0 = time.monotonic()
    ts = _utc_now()
    try:
        proc = runner(
            cmd,
            capture_output=True,
            text=True,
            env=env,
            timeout=timeout_s + 20,
        )
        elapsed = round(time.monotonic() - t0, 2)
        combined = (proc.stderr or "") + "\n" + (proc.stdout or "")
        http_status = _extract_last_http_status(combined)

        if proc.returncode == 0:
            assigned = _extract_assigned_accelerator(combined) or gpu.upper()
            detail = f"Allocated {assigned} (session `{session_name}` held open)"
            return AttemptRecord(
                round_num=round_num,
                timestamp_utc=ts,
                requested_gpu=gpu.upper(),
                status="ACQUIRED",
                assigned_gpu=assigned,
                http_status=http_status or 200,
                elapsed_s=elapsed,
                detail=detail,
            )

        low = combined.lower()
        if "readtimeout" in low or "read timed out" in low:
            status, detail = "TIMEOUT", f"Read timeout after {timeout_s}s"
            http_status = None
        elif http_status == 503 or "service unavailable" in low:
            status, detail = "UNAVAILABLE", "HTTP 503 pool capacity exhausted"
        elif http_status == 412 or "precondition failed" in low:
            status, detail = "REFUSED", "HTTP 412 allocation refused (capacity/quota/active-session limit)"
        elif http_status == 400 or "rejected accelerator" in low:
            status, detail = "REJECTED", "HTTP 400 accelerator not entitled on account"
        else:
            status = "ERROR"
            err_text = (proc.stderr or proc.stdout or "").strip()
            last_line = next(
                (ln.strip() for ln in reversed(err_text.splitlines()) if ln.strip()),
                f"exit {proc.returncode}",
            )
            detail = last_line[:160]

        return AttemptRecord(
            round_num=round_num,
            timestamp_utc=ts,
            requested_gpu=gpu.upper(),
            status=status,
            assigned_gpu=None,
            http_status=http_status,
            elapsed_s=elapsed,
            detail=detail,
        )
    except subprocess.TimeoutExpired:
        elapsed = round(time.monotonic() - t0, 2)
        # Clean up in case allocation completed on the server right after our local timeout.
        stop_session(colab_bin, session_name)
        return AttemptRecord(
            round_num=round_num,
            timestamp_utc=ts,
            requested_gpu=gpu.upper(),
            status="TIMEOUT",
            assigned_gpu=None,
            http_status=None,
            elapsed_s=elapsed,
            detail=f"Subprocess timed out after {timeout_s}s (cleaned up)",
        )
    except KeyboardInterrupt:
        stop_session(colab_bin, session_name)
        raise


def _write_poll_status(path: Path | None, payload: dict[str, Any]) -> None:
    if path is None:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def poll_until_gpu_available(
    colab_bin: str,
    *,
    session_name: str,
    gpus: list[str],
    interval_s: float = 45.0,
    jitter_s: float = 10.0,
    timeout_s: int = 35,
    high_mem: bool = False,
    max_rounds: int = 0,
    max_wait_minutes: float = 0.0,
    status_file: Path | None = None,
    notify: bool = True,
    sleep_fn: Callable[[float], None] = time.sleep,
    allocate_fn: Callable[..., AttemptRecord] = try_allocate_gpu,
    ccu_fn: Callable[[str], dict[str, Any]] | None = fetch_ccu_info,
    inspect_gpu_fn: Callable[[str, str], tuple[str | None, int | None]] = inspect_remote_gpu,
    url_fn: Callable[[str, str], str | None] = get_session_url,
) -> AcquiredSession:
    """Poll Colab across `gpus` in priority order until one allocates; hold it open."""
    if not gpus:
        raise ValueError("At least one GPU must be specified in `gpus`.")

    active_gpus = [g.strip().upper() for g in gpus if g.strip()]
    t_start = time.monotonic()
    attempts: list[AttemptRecord] = []
    balance_before: float | None = None

    if ccu_fn is not None:
        try:
            info = ccu_fn(colab_bin)
            balance_before = float(info.get("currentBalance", 0.0))
            eligible = {g.upper() for g in info.get("eligibleGpus", [])}
            if eligible:
                filtered = [g for g in active_gpus if g in eligible]
                skipped = [g for g in active_gpus if g not in eligible]
                if skipped:
                    print(
                        f"[poll] Skipping ineligible GPUs for this account: {', '.join(skipped)}",
                        flush=True,
                    )
                if filtered:
                    active_gpus = filtered
            print(
                f"[poll] Account balance: {balance_before:.2f} CUs | "
                f"Active assignments: {info.get('assignmentsCount', 0)} | "
                f"Priority order: {', '.join(active_gpus)}",
                flush=True,
            )
        except Exception as exc:
            print(f"[poll] Warning: could not query CU info ({exc}); continuing anyway.", flush=True)

    round_num = 0
    while True:
        round_num += 1
        round_summary: list[str] = []

        for gpu in list(active_gpus):
            print(
                f"[poll round {round_num} | {_utc_now()}] Trying GPU {gpu} (session `{session_name}`)...",
                flush=True,
            )
            rec = allocate_fn(
                colab_bin,
                session_name,
                gpu,
                timeout_s=timeout_s,
                high_mem=high_mem,
                round_num=round_num,
            )
            attempts.append(rec)
            round_summary.append(f"{gpu}:{rec.status}({rec.http_status or '-'},{rec.elapsed_s:.1f}s)")

            _write_poll_status(
                status_file,
                {
                    "state": "ACQUIRED" if rec.status == "ACQUIRED" else "POLLING",
                    "session_name": session_name,
                    "round": round_num,
                    "elapsed_s": round(time.monotonic() - t_start, 1),
                    "balance_before": balance_before,
                    "target_gpus": active_gpus,
                    "last_attempt": asdict(rec),
                    "attempts_count": len(attempts),
                },
            )

            if rec.status == "ACQUIRED":
                assigned = rec.assigned_gpu or gpu
                total_wait = round(time.monotonic() - t_start, 2)
                hw_name, vram_mb = inspect_gpu_fn(colab_bin, session_name)
                url = url_fn(colab_bin, session_name)
                rate = APPROX_CU_PER_HOUR.get(assigned, 0.0)
                print(
                    f"\n[ACQUIRED] GPU={assigned} ({hw_name or 'unknown'}, {vram_mb or '?'} MB VRAM) "
                    f"in round {round_num} after {total_wait:.1f}s!\n"
                    f"           Session: {session_name} | Approx burn: ~{rate:.1f} CU/hr\n"
                    f"           Browser: {url or '(run `colab url -s ' + session_name + '`)'}\n",
                    flush=True,
                )
                if notify:
                    send_macos_notification(
                        "Mantis Colab GPU Acquired",
                        f"{assigned} ({hw_name or assigned}) ready on session {session_name}",
                    )
                acquired = AcquiredSession(
                    session_name=session_name,
                    requested_gpu=gpu,
                    assigned_gpu=assigned,
                    rounds_waited=round_num,
                    total_wait_s=total_wait,
                    balance_before=balance_before,
                    gpu_hardware_name=hw_name,
                    vram_mb=vram_mb,
                    browser_url=url,
                    attempts=attempts,
                )
                _write_poll_status(
                    status_file,
                    {
                        "state": "ACQUIRED",
                        "session": asdict(acquired),
                    },
                )
                return acquired

            if rec.status == "REJECTED":
                print(f"  -> {gpu} rejected by backend (HTTP 400); removing from poll list.", flush=True)
                active_gpus = [g for g in active_gpus if g != gpu]
                if not active_gpus:
                    raise RuntimeError("All requested GPUs were rejected (HTTP 400) by Colab.")
            else:
                print(f"  -> {gpu}: {rec.status} ({rec.detail})", flush=True)

        elapsed_min = (time.monotonic() - t_start) / 60.0
        if max_rounds > 0 and round_num >= max_rounds:
            raise TimeoutError(
                f"Reached --max-rounds={max_rounds} without acquiring any GPU ({', '.join(round_summary)})."
            )
        if max_wait_minutes > 0.0 and elapsed_min >= max_wait_minutes:
            raise TimeoutError(
                f"Reached --max-wait-minutes={max_wait_minutes:.1f} without acquiring any GPU."
            )

        wait_s = max(1.0, interval_s + (random.uniform(0.0, jitter_s) if jitter_s > 0 else 0.0))
        print(
            f"[poll round {round_num}] None available ({' | '.join(round_summary)}). "
            f"Elapsed {elapsed_min:.1f}m. Sleeping {wait_s:.0f}s...",
            flush=True,
        )
        sleep_fn(wait_s)


def build_workspace_bundle(
    repo_root: Path,
    output_tar: Path,
    *,
    include_pilot_train: bool = False,
) -> Path:
    """Pack a lightweight `.tar.gz` of Mantis code + frozen local eval shards for Colab upload."""
    output_tar.parent.mkdir(parents=True, exist_ok=True)
    include_items: list[Path] = [
        repo_root / "pyproject.toml",
        repo_root / "mantis",
        repo_root / "scripts",
    ]
    eval_shard = repo_root / "data" / "phase3_pilot" / "eval" / "everyday_macos_100.parquet"
    if eval_shard.exists():
        include_items.append(eval_shard)
    if include_pilot_train:
        train_shard = repo_root / "data" / "phase3_pilot" / "train" / "train_pilot.parquet"
        if train_shard.exists():
            include_items.append(train_shard)

    def _tar_filter(info: tarfile.TarInfo) -> tarfile.TarInfo | None:
        parts = Path(info.name).parts
        if "__pycache__" in parts or ".pytest_cache" in parts or info.name.endswith(".pyc"):
            return None
        return info

    with tarfile.open(output_tar, "w:gz") as tf:
        for item in include_items:
            if not item.exists():
                continue
            arcname = str(item.relative_to(repo_root))
            tf.add(item, arcname=arcname, filter=_tar_filter)
    return output_tar


def _download_remote_file_chunked(
    colab_bin: str,
    session_name: str,
    remote_path: str,
    local_path: Path,
    *,
    chunk_mb: int = 200,
    max_retries: int = 3,
) -> bool:
    """Download a large remote file in `chunk_mb` chunks with end-to-end SHA-256 verification."""
    import hashlib

    remote_chunk_dir = f"{remote_path}.chunks"
    split_code = f"""
import json, subprocess
from pathlib import Path
src = Path({remote_path!r})
if not src.exists():
    print('MANTIS_SPLIT_JSON::' + json.dumps({{'exists': False}}), flush=True)
else:
    dst = Path({remote_chunk_dir!r})
    dst.mkdir(parents=True, exist_ok=True)
    for old in dst.glob('part_*'):
        old.unlink()
    sha_out = subprocess.check_output(['sha256sum', str(src)], text=True).strip().split()[0]
    subprocess.check_call(['split', '-b', '{chunk_mb}M', '-d', '-a', '3', str(src), str(dst / 'part_')])
    parts = sorted(p.name for p in dst.glob('part_*'))
    print('MANTIS_SPLIT_JSON::' + json.dumps({{
        'exists': True,
        'sha256': sha_out,
        'size': src.stat().st_size,
        'parts': parts,
    }}), flush=True)
"""
    meta = None
    for attempt in range(1, max_retries + 1):
        try:
            proc = subprocess.run(
                [colab_bin, "exec", "-s", session_name, "--timeout", "180"],
                input=split_code,
                capture_output=True,
                text=True,
                timeout=240,
            )
            if proc.returncode == 0:
                for line in proc.stdout.splitlines():
                    if "MANTIS_SPLIT_JSON::" in line:
                        meta = json.loads(line.split("MANTIS_SPLIT_JSON::", 1)[1].strip())
                        break
            if meta is not None:
                break
        except subprocess.TimeoutExpired:
            print(f"[colab warn] Remote split timed out (attempt {attempt}/{max_retries}); retrying...", flush=True)
        time.sleep(5)

    if not meta or not meta.get("exists"):
        return False

    local_chunks = local_path.parent / f".{local_path.name}_chunks"
    local_chunks.mkdir(parents=True, exist_ok=True)
    parts: list[str] = list(meta["parts"])
    total_mb = float(meta.get("size", 0)) / 1e6
    print(
        f"[colab] Pulling {remote_path} ({total_mb:.1f} MB across {len(parts)} chunk(s), {chunk_mb} MB each)...",
        flush=True,
    )
    try:
        for idx, part in enumerate(parts, start=1):
            lp = local_chunks / part
            ok = False
            for attempt in range(1, max_retries + 1):
                t_c0 = time.monotonic()
                try:
                    dl = subprocess.run(
                        [colab_bin, "download", "-s", session_name, f"{remote_chunk_dir}/{part}", str(lp)],
                        capture_output=True,
                        text=True,
                        timeout=300,
                    )
                    if dl.returncode == 0 and lp.exists() and lp.stat().st_size > 0:
                        dt = max(0.01, time.monotonic() - t_c0)
                        mb = lp.stat().st_size / 1e6
                        print(
                            f"[colab]   chunk {idx}/{len(parts)} ({part}): {mb:.1f} MB in {dt:.1f}s ({mb / dt:.1f} MB/s)",
                            flush=True,
                        )
                        ok = True
                        break
                    err_msg = (dl.stderr or dl.stdout or f"exit {dl.returncode}").strip().splitlines()[-1:]
                    detail = err_msg[0][:140] if err_msg else f"exit {dl.returncode}"
                except subprocess.TimeoutExpired:
                    detail = "timeout (300s)"
                print(
                    f"[colab warn] Chunk {part} ({idx}/{len(parts)}) failed ({detail}); retry {attempt}/{max_retries}...",
                    flush=True,
                )
                time.sleep(5)
            if not ok:
                return False

        h = hashlib.sha256()
        with local_path.open("wb") as out_f:
            for part in meta["parts"]:
                data = (local_chunks / part).read_bytes()
                h.update(data)
                out_f.write(data)
        if h.hexdigest() != meta["sha256"]:
            raise RuntimeError(f"Chunked download SHA-256 mismatch for {remote_path}")
        return True
    finally:
        for p in local_chunks.glob("*"):
            p.unlink(missing_ok=True)
        if local_chunks.exists():
            local_chunks.rmdir()


def _upload_checkpoint_chunked(
    colab_bin: str,
    session_name: str,
    local_ckpt_dir: Path,
    *,
    remote_ckpt_dir: str = "/content/mantis/init_checkpoint",
    chunk_mb: int = 100,
    max_retries: int = 5,
    log_file: Path | None = None,
) -> str:
    """Upload a local Mantis checkpoint dir in chunked tar pieces with SHA-256 verification.

    Skips upload immediately if `remote_ckpt_dir/.source_sha256` already matches the local
    checkpoint (ideal when reusing a live Colab session across pilot -> full continuation).
    """
    import hashlib

    src_dir = Path(local_ckpt_dir).resolve()
    if not (src_dir / "pointer_head.safetensors").exists():
        raise FileNotFoundError(
            f"Checkpoint directory missing pointer_head.safetensors: {src_dir}"
        )

    with tempfile.TemporaryDirectory(prefix="mantis_ckpt_up_") as tmpdir:
        tmp = Path(tmpdir)
        tar_path = tmp / "init_checkpoint.tar"
        with tarfile.open(tar_path, "w") as tf:
            for p in sorted(src_dir.rglob("*")):
                if p.is_dir():
                    continue
                tf.add(p, arcname=str(p.relative_to(src_dir)))

        h = hashlib.sha256()
        with tar_path.open("rb") as fp:
            while True:
                buf = fp.read(4 * 1024 * 1024)
                if not buf:
                    break
                h.update(buf)
        expected_sha = h.hexdigest()
        total_mb = tar_path.stat().st_size / 1e6

        # Fast path: check if identical checkpoint is already extracted on this VM
        check_code = f"""
from pathlib import Path
marker = Path({remote_ckpt_dir!r}) / '.source_sha256'
head = Path({remote_ckpt_dir!r}) / 'pointer_head.safetensors'
ok = marker.exists() and head.exists() and marker.read_text(encoding='utf-8').strip() == {expected_sha!r}
print('MANTIS_CKPT_CACHED::' + ('1' if ok else '0'), flush=True)
"""
        try:
            chk = subprocess.run(
                [colab_bin, "exec", "-s", session_name, "--timeout", "45"],
                input=check_code,
                capture_output=True,
                text=True,
                timeout=60,
            )
            if chk.returncode == 0 and "MANTIS_CKPT_CACHED::1" in chk.stdout:
                print(
                    f"[colab] Reusing cached remote checkpoint at {remote_ckpt_dir} "
                    f"(SHA-256 {expected_sha[:12]} matches; skipped {total_mb:.1f} MB upload).",
                    flush=True,
                )
                return remote_ckpt_dir
        except Exception:
            pass

        chunk_bytes = chunk_mb * 1024 * 1024
        parts: list[Path] = []
        with tar_path.open("rb") as fp:
            part_idx = 0
            while True:
                data = fp.read(chunk_bytes)
                if not data:
                    break
                part_path = tmp / f"part_{part_idx:03d}"
                part_path.write_bytes(data)
                parts.append(part_path)
                part_idx += 1

        remote_chunk_dir = "/content/mantis_init_ckpt_chunks"
        prep_rc = _stream_colab_exec(
            colab_bin,
            session_name,
            (
                f"import shutil; from pathlib import Path\n"
                f"d = Path({remote_chunk_dir!r})\n"
                f"if d.exists(): shutil.rmtree(d)\n"
                f"d.mkdir(parents=True, exist_ok=True)\n"
            ),
            log_file=log_file,
            idle_timeout=60.0,
            wall_timeout_s=120.0,
        )
        if prep_rc != 0:
            raise RuntimeError("Failed to prepare remote checkpoint chunk dir.")

        print(
            f"[colab] Uploading checkpoint {src_dir} ({total_mb:.1f} MB across "
            f"{len(parts)} chunk(s), {chunk_mb} MB each)...",
            flush=True,
        )
        for idx, part in enumerate(parts, start=1):
            ok = False
            for attempt in range(1, max_retries + 1):
                t_c0 = time.monotonic()
                try:
                    up = subprocess.run(
                        [
                            colab_bin,
                            "upload",
                            "-s",
                            session_name,
                            str(part),
                            f"{remote_chunk_dir}/{part.name}",
                        ],
                        capture_output=True,
                        text=True,
                        timeout=300,
                    )
                    if up.returncode == 0:
                        dt = max(0.01, time.monotonic() - t_c0)
                        mb = part.stat().st_size / 1e6
                        print(
                            f"[colab]   upload chunk {idx}/{len(parts)} ({part.name}): "
                            f"{mb:.1f} MB in {dt:.1f}s ({mb / dt:.1f} MB/s)",
                            flush=True,
                        )
                        ok = True
                        break
                    detail = (up.stderr or up.stdout or f"exit {up.returncode}").strip().splitlines()[-1][:140]
                except subprocess.TimeoutExpired:
                    detail = "timeout (300s)"
                print(
                    f"[colab warn] Upload chunk {part.name} failed ({detail}); retry {attempt}/{max_retries}...",
                    flush=True,
                )
                time.sleep(5)
            if not ok:
                raise RuntimeError(f"Failed to upload checkpoint chunk {part.name}")

        part_names = [p.name for p in parts]
        assemble_code = f"""
import hashlib, shutil, tarfile
from pathlib import Path

chunk_dir = Path({remote_chunk_dir!r})
tar_out = Path('/content/mantis_init_checkpoint.tar')
h = hashlib.sha256()
with tar_out.open('wb') as out_f:
    for name in {part_names!r}:
        data = (chunk_dir / name).read_bytes()
        h.update(data)
        out_f.write(data)
got_sha = h.hexdigest()
if got_sha != {expected_sha!r}:
    raise RuntimeError(f'Uploaded checkpoint SHA-256 mismatch: got {{got_sha}} != expected ' + {expected_sha!r})

dst = Path({remote_ckpt_dir!r})
if dst.exists():
    shutil.rmtree(dst)
dst.mkdir(parents=True, exist_ok=True)
with tarfile.open(tar_out, 'r') as tf:
    tf.extractall(dst)
(dst / '.source_sha256').write_text(got_sha + '\\n', encoding='utf-8')
tar_out.unlink(missing_ok=True)
shutil.rmtree(chunk_dir, ignore_errors=True)
print('[remote] Verified & extracted init checkpoint into', dst, '(SHA-256', got_sha[:12] + ')', flush=True)
"""
        rc = _stream_colab_exec(
            colab_bin,
            session_name,
            assemble_code,
            log_file=log_file,
            idle_timeout=180.0,
            wall_timeout_s=360.0,
        )
        if rc != 0:
            raise RuntimeError(f"Failed to verify/extract uploaded checkpoint (exit {rc})")
        return remote_ckpt_dir


def _stream_colab_exec(
    colab_bin: str,
    session_name: str,
    code: str,
    *,
    log_file: Path | None = None,
    idle_timeout: float = 120.0,
    wall_timeout_s: float = 420.0,
    max_retries: int = 3,
) -> int:
    """Execute Python code on the Colab VM with bounded wall-clock timeout and retries."""
    import threading

    last_rc = 1
    for attempt in range(1, max(1, max_retries) + 1):
        cmd = [colab_bin, "exec", "-s", session_name, "--timeout", str(idle_timeout)]
        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        assert proc.stdin is not None and proc.stdout is not None
        proc.stdin.write(code)
        proc.stdin.close()

        log_fp = None
        if log_file is not None:
            log_file.parent.mkdir(parents=True, exist_ok=True)
            log_fp = log_file.open("a", encoding="utf-8")

        captured: list[str] = []

        def _pump() -> None:
            assert proc.stdout is not None
            try:
                for line in proc.stdout:
                    captured.append(line)
                    sys.stdout.write(line)
                    sys.stdout.flush()
                    if log_fp is not None:
                        log_fp.write(line)
                        log_fp.flush()
            except Exception:
                pass

        t = threading.Thread(target=_pump, daemon=True)
        t.start()
        timed_out = False
        try:
            last_rc = proc.wait(timeout=wall_timeout_s)
        except subprocess.TimeoutExpired:
            timed_out = True
            proc.kill()
            try:
                proc.wait(timeout=5)
            except Exception:
                pass
            last_rc = 124
        finally:
            t.join(timeout=5)
            if log_fp is not None:
                log_fp.close()

        joined = "".join(captured)
        if last_rc == 0 and "RuntimeError: Connection was lost." not in joined:
            return 0
        if attempt < max_retries:
            reason = f"wall timeout ({wall_timeout_s:.0f}s)" if timed_out else f"exit {last_rc}"
            print(
                f"[colab warn] Remote exec failed ({reason}); retrying ({attempt}/{max_retries})...",
                flush=True,
            )
            time.sleep(5)
    return last_rc


def _run_detached_remote_cmd(
    colab_bin: str,
    session_name: str,
    *,
    cwd: str,
    cmd: list[str],
    remote_log: str,
    local_log_file: Path | None = None,
    poll_interval_s: float = 15.0,
    max_consecutive_errors: int = 8,
) -> int:
    """Launch `cmd` detached on the Colab VM and tail its log via short reconnect-safe polls.

    Prevents long training jobs (>20 min) from aborting when Colab's single websocket
    drops mid-run: each poll is a ~1s `colab exec` that reads new log bytes by offset.
    """
    exit_file = f"{remote_log}.exitcode"
    pid_file = f"{remote_log}.pid"
    wrapper_py = f"{remote_log}.runner.py"

    launch_code = f"""
import os, subprocess, sys
from pathlib import Path

os.makedirs(Path({remote_log!r}).parent, exist_ok=True)
for p in ({remote_log!r}, {exit_file!r}, {pid_file!r}):
    if os.path.exists(p):
        os.remove(p)

wrapper = '''import os, subprocess, sys
os.chdir({cwd!r})
with open({remote_log!r}, 'w', buffering=1, encoding='utf-8', errors='replace') as lf:
    proc = subprocess.Popen({cmd!r}, stdout=lf, stderr=subprocess.STDOUT, text=True)
    with open({pid_file!r}, 'w') as pf:
        pf.write(str(proc.pid))
    rc = proc.wait()
with open({exit_file!r}, 'w') as ef:
    ef.write(str(rc))
'''
Path({wrapper_py!r}).write_text(wrapper, encoding='utf-8')
proc = subprocess.Popen(
    [sys.executable, {wrapper_py!r}],
    stdout=subprocess.DEVNULL,
    stderr=subprocess.DEVNULL,
    start_new_session=True,
)
print('MANTIS_LAUNCHED_PID::' + str(proc.pid), flush=True)
"""
    rc = _stream_colab_exec(
        colab_bin, session_name, launch_code, log_file=local_log_file, idle_timeout=60.0
    )
    if rc != 0:
        raise RuntimeError(f"Failed to launch detached remote job (exit {rc})")

    offset = 0
    consecutive_errors = 0
    log_fp = None
    if local_log_file is not None:
        local_log_file.parent.mkdir(parents=True, exist_ok=True)
        log_fp = local_log_file.open("a", encoding="utf-8")

    try:
        while True:
            poll_code = f"""
import base64, json, os
log_path = {remote_log!r}
exit_path = {exit_file!r}
offset = {offset}
chunk = b''
new_offset = offset
if os.path.exists(log_path):
    with open(log_path, 'rb') as f:
        f.seek(offset)
        chunk = f.read(262144)
        new_offset = offset + len(chunk)
exit_code = None
if os.path.exists(exit_path):
    try:
        exit_code = int(open(exit_path).read().strip())
    except Exception:
        exit_code = 1
print('MANTIS_POLL_JSON::' + json.dumps({{
    'new_offset': new_offset,
    'b64': base64.b64encode(chunk).decode('ascii'),
    'exit_code': exit_code,
}}), flush=True)
"""
            try:
                proc = subprocess.run(
                    [colab_bin, "exec", "-s", session_name, "--timeout", "45"],
                    input=poll_code,
                    capture_output=True,
                    text=True,
                    timeout=60,
                )
            except subprocess.TimeoutExpired:
                consecutive_errors += 1
                print(
                    f"[warn] Remote log poll timed out ({consecutive_errors}/{max_consecutive_errors}); retrying...",
                    flush=True,
                )
                if consecutive_errors >= max_consecutive_errors:
                    raise RuntimeError("Exceeded max consecutive remote poll timeouts.")
                time.sleep(poll_interval_s)
                continue

            if proc.returncode != 0:
                consecutive_errors += 1
                err_tail = (proc.stderr or proc.stdout or "").strip().splitlines()[-1:]
                print(
                    f"[warn] Transient poll error ({consecutive_errors}/{max_consecutive_errors}): "
                    f"{err_tail[0] if err_tail else proc.returncode}",
                    flush=True,
                )
                if consecutive_errors >= max_consecutive_errors:
                    raise RuntimeError(
                        f"Lost connection to Colab session `{session_name}` after {consecutive_errors} retries."
                    )
                time.sleep(poll_interval_s)
                continue

            payload = None
            for line in proc.stdout.splitlines():
                if "MANTIS_POLL_JSON::" in line:
                    payload = json.loads(line.split("MANTIS_POLL_JSON::", 1)[1].strip())
                    break

            if payload is None:
                consecutive_errors += 1
                if consecutive_errors >= max_consecutive_errors:
                    raise RuntimeError("Failed to parse remote poll payload repeatedly.")
                time.sleep(poll_interval_s)
                continue

            consecutive_errors = 0
            offset = int(payload["new_offset"])
            if payload["b64"]:
                import base64

                text = base64.b64decode(payload["b64"]).decode("utf-8", errors="replace")
                sys.stdout.write(text)
                sys.stdout.flush()
                if log_fp is not None:
                    log_fp.write(text)
                    log_fp.flush()

            if payload["exit_code"] is not None:
                # Drain any trailing bytes written right before exit_code file appeared
                if payload["b64"]:
                    continue
                return int(payload["exit_code"])

            time.sleep(poll_interval_s)
    finally:
        if log_fp is not None:
            log_fp.close()


def run_remote_phase4_pipeline(
    colab_bin: str,
    session: AcquiredSession,
    *,
    run_name: str,
    preset: str,
    data_prep_args: list[str],
    train_extra_args: list[str],
    mine_extra_args: list[str] | None = None,
    upload_checkpoint: Path | None = None,
    remote_data_dir: str = "/content/mantis/data/phase4_colab",
    skip_data_prep: bool = False,
    run_mining: bool = False,
    pull_only: bool = False,
    install_playwright: bool = False,
    include_pilot_train: bool = False,
    download_evals: bool = False,
    local_artifacts_root: Path = Path("artifacts/phase4"),
    log_dir: Path = Path("logs"),
) -> Path:
    """Upload code, install deps, build data (optional), train, and pull artifacts locally."""
    log_file = log_dir / f"colab_{run_name}.log"
    local_out_dir = local_artifacts_root / run_name
    local_out_dir.mkdir(parents=True, exist_ok=True)

    remote_work = "/content/mantis"
    remote_out = f"/content/mantis/outputs/{run_name}"

    if not pull_only:
        with tempfile.TemporaryDirectory(prefix="mantis_bundle_") as tmpdir:
            bundle_path = Path(tmpdir) / "mantis_bundle.tar.gz"
            build_workspace_bundle(
                _REPO_ROOT, bundle_path, include_pilot_train=include_pilot_train
            )
            size_mb = bundle_path.stat().st_size / (1024 * 1024)
            print(f"[colab] Uploading workspace bundle ({size_mb:.2f} MB) to /content/mantis_bundle.tar.gz...", flush=True)
            up = subprocess.run(
                [
                    colab_bin,
                    "upload",
                    "-s",
                    session.session_name,
                    str(bundle_path),
                    "/content/mantis_bundle.tar.gz",
                ],
                capture_output=True,
                text=True,
                timeout=180,
            )
            if up.returncode != 0:
                raise RuntimeError(f"Bundle upload failed: {up.stderr or up.stdout}")

        pw_block = ""
        if install_playwright:
            pw_block = (
                "subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', 'playwright'])\n"
                "subprocess.check_call([sys.executable, '-m', 'playwright', 'install', '--with-deps', 'chromium'])\n"
            )

        bootstrap_code = f"""
import os, subprocess, sys, tarfile
os.makedirs({remote_work!r}, exist_ok=True)
with tarfile.open('/content/mantis_bundle.tar.gz', 'r:gz') as tf:
    tf.extractall({remote_work!r})
os.chdir({remote_work!r})
print('[remote] Extracted workspace into', os.getcwd(), flush=True)
subprocess.check_call([
    sys.executable, '-m', 'pip', 'install', '-q', '--upgrade',
    'transformers>=5.0.0', 'datasets>=4.0.0', 'pyarrow>=18.0.0',
    'safetensors>=0.4.0', 'peft>=0.14.0', 'accelerate>=1.2.0', 'psutil>=7.0.0'
])
{pw_block}
import torch, transformers
print('[remote] torch:', torch.__version__, 'cuda:', torch.cuda.is_available(),
      'gpu:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none',
      'transformers:', transformers.__version__, flush=True)
"""
        print("[colab] Bootstrapping remote VM environment & dependencies...", flush=True)
        rc = _stream_colab_exec(
            colab_bin,
            session.session_name,
            bootstrap_code,
            log_file=log_file,
            idle_timeout=180.0,
            wall_timeout_s=480.0,
            max_retries=3,
        )
        if rc != 0:
            raise RuntimeError(f"Remote bootstrap failed with exit code {rc}")

        remote_ckpt_dir: str | None = None
        if upload_checkpoint is not None:
            remote_ckpt_dir = _upload_checkpoint_chunked(
                colab_bin,
                session.session_name,
                upload_checkpoint,
                log_file=log_file,
            )

        if not skip_data_prep:
            prep_cmd = [
                "python3",
                "-u",
                "scripts/phase4_prepare_colab_data.py",
                "--data-dir",
                remote_data_dir,
                "--everyday-eval-parquet",
                "/content/mantis/data/phase3_pilot/eval/everyday_macos_100.parquet",
                *data_prep_args,
            ]
            print(f"[colab] Running detached data preparation: {' '.join(prep_cmd)}", flush=True)
            rc = _run_detached_remote_cmd(
                colab_bin,
                session.session_name,
                cwd=remote_work,
                cmd=prep_cmd,
                remote_log=f"/content/mantis/logs/{run_name}_prep.log",
                local_log_file=log_file,
                poll_interval_s=15.0,
            )
            if rc != 0:
                raise RuntimeError(f"Remote data prep failed with exit code {rc}")

        effective_train_data_dir = remote_data_dir
        if run_mining:
            mined_dir = f"{remote_data_dir.rstrip('/')}_mined"
            mine_cmd = [
                "python3",
                "-u",
                "scripts/phase8_mine_hard_examples.py",
                "--checkpoint",
                remote_ckpt_dir or "/content/mantis/init_checkpoint",
                "--data-dir",
                remote_data_dir,
                "--output-dir",
                mined_dir,
                *(mine_extra_args or []),
            ]
            print(f"[colab] Running detached hard-example mining: {' '.join(mine_cmd)}", flush=True)
            rc = _run_detached_remote_cmd(
                colab_bin,
                session.session_name,
                cwd=remote_work,
                cmd=mine_cmd,
                remote_log=f"/content/mantis/logs/{run_name}_mine.log",
                local_log_file=log_file,
                poll_interval_s=15.0,
            )
            if rc != 0:
                raise RuntimeError(f"Remote hard-example mining failed with exit code {rc}")
            effective_train_data_dir = mined_dir

        extra_train = list(train_extra_args)
        if "--data-dir" not in extra_train:
            extra_train = ["--data-dir", effective_train_data_dir, *extra_train]
        if (
            remote_ckpt_dir is not None
            and "--init-from" not in extra_train
            and "--init-from-checkpoint" not in extra_train
        ):
            extra_train = ["--init-from-checkpoint", remote_ckpt_dir, *extra_train]

        train_cmd = [
            "python3",
            "-u",
            "scripts/phase4_train.py",
            "--preset",
            preset,
            "--run-name",
            run_name,
            "--output-dir",
            remote_out,
            *extra_train,
        ]
        print(f"[colab] Launching detached training: {' '.join(train_cmd)}", flush=True)
        rc = _run_detached_remote_cmd(
            colab_bin,
            session.session_name,
            cwd=remote_work,
            cmd=train_cmd,
            remote_log=f"/content/mantis/logs/{run_name}_train.log",
            local_log_file=log_file,
            poll_interval_s=15.0,
        )
        if rc != 0:
            raise RuntimeError(f"Remote training failed with exit code {rc}")

    pack_code = f"""
import os, tarfile
from pathlib import Path
out_dir = Path({remote_out!r})

# 1. Tiny lightweight archive (<5 MB): reports, metrics, configs, pointer_head, LoRA adapters
lite_archive = out_dir / 'reports_and_head.tar.gz'
with tarfile.open(lite_archive, 'w:gz') as tf:
    for p in sorted(out_dir.rglob('*')):
        if p.is_dir() or p.name.endswith('.tar') or p.name.endswith('.tar.gz'):
            continue
        if 'backbone' in p.relative_to(out_dir).parts:
            continue
        tf.add(p, arcname=str(p.relative_to(out_dir)))
print('[remote] Packaged lite archive:', lite_archive, f'({{lite_archive.stat().st_size / 1e6:.2f}} MB)', flush=True)

# 2. Uncompressed tar for full backbone weights (fast ~1s, avoids >5m pure-Python gzip on binary floats)
backbone_dirs = [d for d in (out_dir / 'best' / 'backbone', out_dir / 'final' / 'backbone') if d.exists()]
full_archive = out_dir / 'backbone_checkpoint.tar'
if backbone_dirs:
    # Prefer best/backbone if present to avoid duplicating 1.7 GB twice
    chosen = backbone_dirs[0]
    with tarfile.open(full_archive, 'w') as tf:
        for p in sorted(chosen.rglob('*')):
            tf.add(p, arcname=str(p.relative_to(out_dir)))
    print('[remote] Packaged backbone tar:', full_archive, f'({{full_archive.stat().st_size / 1e6:.2f}} MB)', flush=True)
else:
    if full_archive.exists():
        full_archive.unlink()
    print('[remote] No full backbone directory to package (lite-only).', flush=True)
"""
    rc = _stream_colab_exec(colab_bin, session.session_name, pack_code, log_file=log_file, idle_timeout=180.0)
    if rc != 0:
        raise RuntimeError(f"Artifact packaging failed with exit code {rc}")

    local_lite = local_out_dir / "reports_and_head.tar.gz"
    print(f"[colab] Downloading reports & pointer head to {local_lite}...", flush=True)
    dl = subprocess.run(
        [
            colab_bin,
            "download",
            "-s",
            session.session_name,
            f"{remote_out}/reports_and_head.tar.gz",
            str(local_lite),
        ],
        capture_output=True,
        text=True,
        timeout=300,
    )
    if dl.returncode != 0:
        raise RuntimeError(f"Lite artifact download failed: {dl.stderr or dl.stdout}")

    with tarfile.open(local_lite, "r:gz") as tf:
        tf.extractall(local_out_dir)

    local_backbone = local_out_dir / "backbone_checkpoint.tar"
    expect_backbone = "--no-save-backbone" not in train_extra_args
    got_backbone = _download_remote_file_chunked(
        colab_bin,
        session.session_name,
        f"{remote_out}/backbone_checkpoint.tar",
        local_backbone,
        chunk_mb=100,
        max_retries=5,
    )
    if got_backbone and local_backbone.exists() and local_backbone.stat().st_size > 0:
        print(
            f"[colab] Downloaded & SHA-256 verified full backbone ({local_backbone.stat().st_size / 1e6:.1f} MB); extracting...",
            flush=True,
        )
        with tarfile.open(local_backbone, "r") as tf:
            tf.extractall(local_out_dir)
        local_backbone.unlink(missing_ok=True)
    elif expect_backbone:
        raise RuntimeError(
            f"DOWNLOAD_FAILED: Backbone download failed for `{run_name}` on session `{session.session_name}`!"
        )
    else:
        print("[colab] No full backbone tar downloaded (or skipped); reports & pointer head saved.", flush=True)

    print(f"[colab] Extracted Phase 4 artifacts into {local_out_dir}", flush=True)

    if download_evals:
        eval_pack_code = """
import tarfile
from pathlib import Path
data_dir = Path('/content/mantis/data/phase4_colab')
eval_tar = data_dir / 'eval_shards.tar'
with tarfile.open(eval_tar, 'w') as tf:
    mf = data_dir / 'manifest.json'
    if mf.exists():
        tf.add(mf, arcname='manifest.json')
    eval_dir = data_dir / 'eval'
    if eval_dir.exists():
        for p in sorted(eval_dir.glob('*.parquet')):
            tf.add(p, arcname=f'eval/{p.name}')
print('[remote] Packaged eval shards:', eval_tar, f'({eval_tar.stat().st_size / 1e6:.1f} MB)', flush=True)
"""
        rc_ev = _stream_colab_exec(
            colab_bin, session.session_name, eval_pack_code, log_file=log_file, idle_timeout=180.0
        )
        if rc_ev == 0:
            local_eval_tar = local_out_dir / "eval_shards.tar"
            got_evals = _download_remote_file_chunked(
                colab_bin,
                session.session_name,
                "/content/mantis/data/phase4_colab/eval_shards.tar",
                local_eval_tar,
                chunk_mb=100,
                max_retries=5,
            )
            if got_evals and local_eval_tar.exists():
                eval_dst = Path("data/phase6b_evals")
                eval_dst.mkdir(parents=True, exist_ok=True)
                with tarfile.open(local_eval_tar, "r") as tf:
                    tf.extractall(eval_dst)
                local_eval_tar.unlink(missing_ok=True)
                print(f"[colab] Downloaded & verified frozen eval shards into {eval_dst}", flush=True)

    return local_out_dir


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Poll Google Colab until a GPU is allocated, hold the session, and optionally run Phase 4 training."
    )
    parser.add_argument(
        "--gpus",
        default=",".join(DEFAULT_GPU_PRIORITY),
        help="Comma-separated GPU priority order (default: A100,L4,G4,T4).",
    )
    parser.add_argument(
        "-s",
        "--session",
        default="mantis-p4",
        help="Colab session name (default: mantis-p4).",
    )
    parser.add_argument(
        "--reuse-session",
        action="store_true",
        help="Attach to an already-active session with `--session` name instead of polling.",
    )
    parser.add_argument(
        "--high-mem",
        action="store_true",
        help="Pass `--high-mem` to `colab new` (useful for A100/T4 high-RAM shapes).",
    )
    parser.add_argument(
        "--interval",
        type=float,
        default=45.0,
        help="Seconds to sleep between polling rounds (default: 45).",
    )
    parser.add_argument(
        "--jitter",
        type=float,
        default=10.0,
        help="Random jitter seconds added to --interval (default: 10).",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=45,
        help="Per-GPU `colab new` request timeout in seconds (default: 45).",
    )
    parser.add_argument(
        "--max-rounds",
        type=int,
        default=0,
        help="Stop polling after N rounds (0 = unlimited, default: 0).",
    )
    parser.add_argument(
        "--max-wait-minutes",
        type=float,
        default=0.0,
        help="Stop polling after M minutes (0 = unlimited, default: 0).",
    )
    parser.add_argument(
        "--status-file",
        type=Path,
        default=Path("logs/colab_poll_status.json"),
        help="Path to write live JSON poll status.",
    )
    parser.add_argument(
        "--no-notify",
        action="store_true",
        help="Disable macOS desktop notification on GPU acquisition.",
    )
    parser.add_argument(
        "--acquire-only",
        action="store_true",
        help="Poll until a GPU is acquired, print session info/URL, and exit leaving the VM alive.",
    )
    parser.add_argument(
        "--keep-session",
        action="store_true",
        help="Do NOT stop the Colab VM after training finishes (default: auto-stop to protect CUs).",
    )
    parser.add_argument(
        "--preset",
        default="colab_pilot",
        help="Phase 4 training preset for `scripts/phase4_train.py` (default: colab_pilot).",
    )
    parser.add_argument(
        "--run-name",
        default=None,
        help="Run identifier for remote outputs and local artifacts (default: <preset>_<timestamp>).",
    )
    parser.add_argument(
        "--skip-data-prep",
        action="store_true",
        help="Skip running `scripts/phase4_prepare_colab_data.py` on the VM.",
    )
    parser.add_argument(
        "--pull-only",
        action="store_true",
        help="Skip upload/bootstrap/data-prep/training and only package+download artifacts from a live session.",
    )
    parser.add_argument(
        "--install-playwright",
        action="store_true",
        help="Install Playwright + Chromium on the Colab VM for synthetic data generation.",
    )
    parser.add_argument(
        "--include-pilot-train",
        action="store_true",
        help="Include local `data/phase3_pilot/train/train_pilot.parquet` inside the upload bundle.",
    )
    parser.add_argument(
        "--data-prep-args",
        default="",
        help="Extra CLI flags passed to `scripts/phase4_prepare_colab_data.py` (quoted string).",
    )
    parser.add_argument(
        "--train-args",
        default="",
        help="Extra CLI flags passed to `scripts/phase4_train.py` (quoted string).",
    )
    parser.add_argument(
        "--upload-checkpoint",
        type=Path,
        default=None,
        help="Local checkpoint dir (e.g. artifacts/phase6b/mantis_v2_final/best) to upload for warm-start continuation.",
    )
    parser.add_argument(
        "--remote-data-dir",
        default="/content/mantis/data/phase4_colab",
        help="Remote data directory on the Colab VM (default: /content/mantis/data/phase4_colab).",
    )
    parser.add_argument(
        "--run-mining",
        action="store_true",
        help="Run `scripts/phase8_mine_hard_examples.py` on the Colab VM between data prep and training.",
    )
    parser.add_argument(
        "--mine-args",
        default="",
        help="Extra CLI flags passed to `scripts/phase8_mine_hard_examples.py` (quoted string).",
    )
    parser.add_argument(
        "--artifacts-root",
        type=Path,
        default=Path("artifacts/phase4"),
        help="Local root directory to save downloaded run artifacts (default: artifacts/phase4).",
    )
    parser.add_argument(
        "--download-evals",
        action="store_true",
        help="Also pull frozen eval Parquet shards & data manifest locally into data/phase6b_evals.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    colab_bin = _ensure_colab_cli()
    gpus = [g.strip().upper() for g in args.gpus.split(",") if g.strip()]
    run_name = args.run_name or f"{args.preset}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"

    if args.reuse_session and check_session_exists(colab_bin, args.session):
        hw_name, vram_mb = inspect_remote_gpu(colab_bin, args.session)
        url = get_session_url(colab_bin, args.session)
        bal = None
        try:
            bal = float(fetch_ccu_info(colab_bin).get("currentBalance", 0.0))
        except Exception:
            pass
        session = AcquiredSession(
            session_name=args.session,
            requested_gpu="REUSED",
            assigned_gpu=(hw_name or "UNKNOWN"),
            rounds_waited=0,
            total_wait_s=0.0,
            balance_before=bal,
            gpu_hardware_name=hw_name,
            vram_mb=vram_mb,
            browser_url=url,
            reused=True,
        )
        print(
            f"[colab] Reusing active session `{args.session}` "
            f"({hw_name or 'unknown'}, {vram_mb or '?'} MB VRAM). URL: {url}",
            flush=True,
        )
    else:
        session = poll_until_gpu_available(
            colab_bin,
            session_name=args.session,
            gpus=gpus,
            interval_s=args.interval,
            jitter_s=args.jitter,
            timeout_s=args.timeout,
            high_mem=args.high_mem,
            max_rounds=args.max_rounds,
            max_wait_minutes=args.max_wait_minutes,
            status_file=args.status_file,
            notify=not args.no_notify,
        )

    if args.acquire_only:
        print(
            f"[done] Session `{session.session_name}` is LIVE and ready.\n"
            f"       Remember to run `colab stop -s {session.session_name}` when finished!",
            flush=True,
        )
        return 0

    preserve_session_on_err = False
    try:
        out_dir = run_remote_phase4_pipeline(
            colab_bin,
            session,
            run_name=run_name,
            preset=args.preset,
            data_prep_args=shlex.split(args.data_prep_args),
            train_extra_args=shlex.split(args.train_args),
            mine_extra_args=shlex.split(args.mine_args),
            upload_checkpoint=args.upload_checkpoint,
            remote_data_dir=args.remote_data_dir,
            skip_data_prep=args.skip_data_prep,
            run_mining=args.run_mining,
            pull_only=args.pull_only,
            install_playwright=args.install_playwright,
            include_pilot_train=args.include_pilot_train,
            download_evals=args.download_evals,
            local_artifacts_root=args.artifacts_root,
        )
        print(f"[done] Phase 4 run `{run_name}` complete. Artifacts saved to: {out_dir}", flush=True)
        return 0
    except Exception as exc:
        if "DOWNLOAD_FAILED" in str(exc):
            preserve_session_on_err = True
        raise
    finally:
        if not args.keep_session and not preserve_session_on_err:
            stopped = stop_session(colab_bin, session.session_name)
            print(
                f"[cleanup] Stopped session `{session.session_name}`: {stopped}",
                flush=True,
            )
        else:
            print(
                f"[keep] Leaving session `{session.session_name}` alive "
                f"(keep_session={args.keep_session}, preserve_on_download_err={preserve_session_on_err}). "
                f"Stop later with: colab stop -s {session.session_name}",
                flush=True,
            )
        try:
            info_after = fetch_ccu_info(colab_bin)
            bal_after = float(info_after.get("currentBalance", 0.0))
            spent = (
                round(session.balance_before - bal_after, 3)
                if session.balance_before is not None
                else None
            )
            print(
                f"[budget] Balance after run: {bal_after:.2f} CUs"
                + (f" (spent ~{spent:.3f} CUs)" if spent is not None else "")
                + f" | Active assignments: {info_after.get('assignmentsCount', 0)}",
                flush=True,
            )
        except Exception:
            pass


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("\n[interrupted] Exiting.", file=sys.stderr)
        raise SystemExit(130)
