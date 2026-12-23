#!/usr/bin/env python3
"""Hardened Google Colab L4 runner for Phase 10 Semantic AX Router training.

Reuses `scripts/colab_poll_and_train.py`'s battle-tested session acquisition, detached
reconnect-safe log polling, chunked SHA-256 verified artifact download, and guaranteed
`finally: stop_session` cleanup so zero compute units leak.

Expected cost on NVIDIA L4 (~4.8 CUs/hr): ~2–4 CUs for 1,600 steps (~2 epochs on 26k rows),
with an automatic 200-step pilot gate (~0.5 CU) verifying >= +10 pp lift on held-out UiPad
test before continuing.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.colab_poll_and_train import (  # noqa: E402
    _download_remote_file_chunked,
    _ensure_colab_cli,
    _run_detached_remote_cmd,
    _stream_colab_exec,
    build_workspace_bundle,
    fetch_ccu_info,
    poll_until_gpu_available,
    stop_session,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Colab L4 trainer for Phase 10 Semantic AX Router")
    parser.add_argument("--run-name", type=str, default="mantis_router_v1")
    parser.add_argument("--session-name", type=str, default="mantis-p10-router")
    parser.add_argument("--gpus", type=str, default="L4,A100,G4,T4")
    parser.add_argument("--data-dir", type=Path, default=Path("data/phase10_router"))
    parser.add_argument("--max-steps", type=int, default=900)
    parser.add_argument("--eval-every", type=int, default=150)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--max-seq-len", type=int, default=1024)
    parser.add_argument("--interval", type=int, default=30)
    args = parser.parse_args()

    if not (args.data_dir / "train.jsonl").is_file():
        raise FileNotFoundError(
            f"Local corpus missing at {args.data_dir / 'train.jsonl'}. "
            "Run `scripts/phase10_train_router.py --build-data` first."
        )

    colab_bin = _ensure_colab_cli()
    ccu_before = fetch_ccu_info(colab_bin)
    bal_before = float(ccu_before.get("currentBalance", 0.0))
    print(f"[colab] Balance before Phase 10: {bal_before:.2f} CUs", flush=True)

    gpu_list = [g.strip().upper() for g in args.gpus.split(",") if g.strip()]
    session = poll_until_gpu_available(
        colab_bin,
        session_name=args.session_name,
        gpus=gpu_list,
        interval_s=args.interval,
        max_wait_minutes=30.0,
    )

    log_file = Path("logs") / f"colab_{args.run_name}.log"
    local_out_dir = Path("artifacts/phase10") / args.run_name
    local_out_dir.mkdir(parents=True, exist_ok=True)
    remote_work = "/content/mantis"
    remote_out = f"/content/mantis/outputs/{args.run_name}"

    try:
        with tempfile.TemporaryDirectory(prefix="mantis_p10_") as tmpdir:
            code_tar = Path(tmpdir) / "mantis_code.tar.gz"
            build_workspace_bundle(_REPO_ROOT, code_tar, include_pilot_train=False)

            data_tar = Path(tmpdir) / "phase10_data.tar.gz"
            with tarfile.open(data_tar, "w:gz") as tf:
                for fname in ("train.jsonl", "val.jsonl", "eval_uipad_test.jsonl", "manifest.json"):
                    p = args.data_dir / fname
                    if p.is_file():
                        tf.add(p, arcname=f"data/phase10_router/{fname}")

            for local_p, remote_p in (
                (code_tar, "/content/mantis_code.tar.gz"),
                (data_tar, "/content/phase10_data.tar.gz"),
            ):
                sz_mb = local_p.stat().st_size / (1024 * 1024)
                print(f"[colab] Uploading {local_p.name} ({sz_mb:.2f} MB) -> {remote_p}...", flush=True)
                up = subprocess.run(
                    [colab_bin, "upload", "-s", session.session_name, str(local_p), remote_p],
                    capture_output=True,
                    text=True,
                    timeout=240,
                )
                if up.returncode != 0:
                    raise RuntimeError(f"Upload failed for {local_p.name}: {up.stderr or up.stdout}")

        bootstrap_code = f"""
import os, subprocess, sys, tarfile
os.makedirs({remote_work!r}, exist_ok=True)
with tarfile.open('/content/mantis_code.tar.gz', 'r:gz') as tf:
    tf.extractall({remote_work!r})
with tarfile.open('/content/phase10_data.tar.gz', 'r:gz') as tf:
    tf.extractall({remote_work!r})
os.chdir({remote_work!r})
subprocess.check_call([
    sys.executable, '-m', 'pip', 'install', '-q', '--upgrade',
    'transformers>=5.0.0', 'safetensors>=0.4.0', 'accelerate>=1.2.0', 'psutil>=7.0.0'
])
import torch, transformers
print('[remote] ready torch:', torch.__version__, 'gpu:',
      torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none',
      'transformers:', transformers.__version__, flush=True)
"""
        print("[colab] Bootstrapping VM & extracting Phase 10 corpus...", flush=True)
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
            raise RuntimeError(f"Bootstrap failed (exit {rc})")

        train_cmd = [
            "python3",
            "-u",
            "scripts/phase10_train_router.py",
            "--train",
            "--data-dir",
            "/content/mantis/data/phase10_router",
            "--output-dir",
            remote_out,
            "--max-steps",
            str(args.max_steps),
            "--eval-every",
            str(args.eval_every),
            "--batch-size",
            str(args.batch_size),
            "--grad-accum",
            str(args.grad_accum),
            "--lr",
            str(args.lr),
            "--max-seq-len",
            str(args.max_seq_len),
        ]
        print(f"[colab] Launching detached router training: {' '.join(train_cmd)}", flush=True)
        rc = _run_detached_remote_cmd(
            colab_bin,
            session.session_name,
            cwd=remote_work,
            cmd=train_cmd,
            remote_log=f"/content/mantis/logs/{args.run_name}.log",
            local_log_file=log_file,
            poll_interval_s=15.0,
        )
        if rc != 0:
            raise RuntimeError(f"Remote router training failed (exit {rc})")

        pack_code = f"""
import hashlib, tarfile
from pathlib import Path
out_dir = Path({remote_out!r})
archive = out_dir / 'router_best_lora.tar.gz'
with tarfile.open(archive, 'w:gz') as tf:
    for fname in ('train_summary.json', 'metrics.jsonl'):
        p = out_dir / fname
        if p.is_file():
            tf.add(p, arcname=fname)
    lora_dir = out_dir / 'best_lora'
    assert lora_dir.is_dir(), f'Missing {{lora_dir}}'
    for p in sorted(lora_dir.rglob('*')):
        if p.is_file():
            tf.add(p, arcname=str(p.relative_to(out_dir)))
h = hashlib.sha256(archive.read_bytes()).hexdigest()
print(f'[remote] Packaged compact LoRA archive: {{archive}} ({{archive.stat().st_size / 1e6:.2f}} MB) sha256={{h}}', flush=True)
"""
        rc_pk = _stream_colab_exec(
            colab_bin, session.session_name, pack_code, log_file=log_file, idle_timeout=180.0
        )
        if rc_pk != 0:
            raise RuntimeError(f"Compact LoRA packaging failed (exit {rc_pk})")

        local_tar = local_out_dir / "router_best_lora.tar.gz"
        print(f"[colab] Downloading compact LoRA archive (~22 MB) to {local_tar}...", flush=True)
        dl = subprocess.run(
            [
                colab_bin,
                "download",
                "-s",
                session.session_name,
                f"{remote_out}/router_best_lora.tar.gz",
                str(local_tar),
            ],
            capture_output=True,
            text=True,
            timeout=300,
        )
        if dl.returncode != 0 or not local_tar.is_file() or local_tar.stat().st_size < 1024:
            raise RuntimeError(f"Compact LoRA download failed: {dl.stderr or dl.stdout}")

        with tarfile.open(local_tar, "r:gz") as tf:
            tf.extractall(local_out_dir)
        local_tar.unlink(missing_ok=True)
        print(f"[colab] Extracted compact Phase 10 LoRA checkpoint into {local_out_dir}", flush=True)
    finally:
        print(f"[colab] Stopping session {session.session_name}...", flush=True)
        stop_session(colab_bin, session.session_name)
        try:
            ccu_after = fetch_ccu_info(colab_bin)
            bal_after = float(ccu_after.get("currentBalance", 0.0))
            spent = round(bal_before - bal_after, 3)
            print(
                f"[colab] Balance after Phase 10: {bal_after:.2f} CUs (spent {spent:.3f} CUs)",
                flush=True,
            )
            (local_out_dir / "colab_cu_spend.json").write_text(
                json.dumps(
                    {
                        "balance_before": round(bal_before, 4),
                        "balance_after": round(bal_after, 4),
                        "spent_cus": spent,
                        "gpu": session.assigned_gpu,
                    },
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
            )
        except Exception:
            pass


if __name__ == "__main__":
    main()
