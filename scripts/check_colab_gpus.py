#!/usr/bin/env python3
"""Check Google Colab account GPU & TPU entitlement and live single-attempt availability.

Queries `/tun/m/ccu-info` via the official `colab` CLI (`google-colab-cli`) to
discover all eligible GPU and TPU types on the signed-in account, then performs
a single non-retrying allocation probe (`COLAB_CLI_ASSIGN_RETRIES=0`) for each
accelerator and immediately tears down any allocated runtime so compute-unit
spend is negligible.

Usage:
    python3 scripts/check_colab_gpus.py                  # probe all eligible GPUs + TPUs
    python3 scripts/check_colab_gpus.py --gpus-only      # probe eligible GPUs only
    python3 scripts/check_colab_gpus.py --tpus-only      # probe eligible TPUs only
    python3 scripts/check_colab_gpus.py --gpus L4,A100   # probe specific GPUs
    python3 scripts/check_colab_gpus.py --tpus V6E1      # probe specific TPUs
    python3 scripts/check_colab_gpus.py --entitlement-only
    python3 scripts/check_colab_gpus.py --json
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
import uuid
from dataclasses import asdict, dataclass
from typing import Any


PREFERRED_GPU_ORDER = ["T4", "L4", "A100", "G4", "H100"]
PREFERRED_TPU_ORDER = ["V5E1", "V6E1"]


@dataclass
class ProbeResult:
    kind: str  # GPU | TPU
    accelerator: str
    status: str  # AVAILABLE | UNAVAILABLE | REFUSED | REJECTED | TIMEOUT | ERROR
    assigned: str | None
    http_status: int | None
    elapsed_s: float
    cleaned_up: bool
    detail: str


def _ensure_colab_cli() -> str:
    colab_bin = shutil.which("colab")
    if not colab_bin:
        raise RuntimeError(
            "`colab` CLI not found on PATH. Install it with: pipx install google-colab-cli"
        )
    return colab_bin


def fetch_ccu_info(colab_bin: str) -> dict[str, Any]:
    """Run `colab --logtostderr usage` and parse the raw `/tun/m/ccu-info` JSON."""
    proc = subprocess.run(
        [colab_bin, "--logtostderr", "usage"],
        capture_output=True,
        text=True,
        timeout=30,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"`colab usage` failed (exit {proc.returncode}):\n{proc.stderr.strip() or proc.stdout.strip()}"
        )

    combined = proc.stderr + "\n" + proc.stdout
    for line in combined.splitlines():
        line = line.strip()
        if line.startswith("{") and '"currentBalance"' in line:
            return json.loads(line)

    raise RuntimeError(
        "Could not parse `/tun/m/ccu-info` JSON from `colab --logtostderr usage` output."
    )


def _extract_last_http_status(text: str) -> int | None:
    """Return the HTTP status of the last Request block, or None if it timed out before responding."""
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
                if isinstance(acc, str):
                    return acc
            except json.JSONDecodeError:
                continue
    return None


def _stop_session(colab_bin: str, session_name: str) -> bool:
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


def probe_accelerator(
    colab_bin: str, kind: str, accelerator: str, timeout_s: int
) -> ProbeResult:
    """Attempt a single non-retrying allocation for `accelerator`, then immediately stop it."""
    flag = "--tpu" if kind == "TPU" else "--gpu"
    session_name = f"probe-{accelerator.lower()}-{uuid.uuid4().hex[:6]}"
    env = os.environ.copy()
    env["COLAB_CLI_ASSIGN_RETRIES"] = "0"
    env["COLAB_CLI_REQUEST_TIMEOUT"] = str(timeout_s)

    t0 = time.monotonic()
    cleaned_up = True

    try:
        proc = subprocess.run(
            [colab_bin, "--logtostderr", "new", "-s", session_name, flag, accelerator],
            capture_output=True,
            text=True,
            env=env,
            timeout=timeout_s + 15,
        )
        elapsed = round(time.monotonic() - t0, 2)
        combined = proc.stderr + "\n" + proc.stdout
        http_status = _extract_last_http_status(combined)

        if proc.returncode == 0:
            assigned = _extract_assigned_accelerator(combined) or accelerator
            cleaned_up = _stop_session(colab_bin, session_name)
            detail = "Allocated and released immediately"
            if assigned.upper() != accelerator.upper():
                detail = f"Allocated as {assigned} (downgraded/remapped) and released"
            if not cleaned_up:
                detail += " [WARNING: stop failed — run `colab sessions`]"
            return ProbeResult(
                kind=kind,
                accelerator=accelerator,
                status="AVAILABLE",
                assigned=assigned,
                http_status=http_status or 200,
                elapsed_s=elapsed,
                cleaned_up=cleaned_up,
                detail=detail,
            )

        if "readtimeout" in combined.lower() or "read timed out" in combined.lower():
            status = "TIMEOUT"
            http_status = None
            detail = f"Request timed out after {timeout_s}s (no backend response)"
        elif http_status == 503:
            status = "UNAVAILABLE"
            detail = "HTTP 503 Service Unavailable (pool capacity exhausted)"
        elif http_status == 412 or "precondition failed" in combined.lower():
            status = "REFUSED"
            detail = "HTTP 412 Allocation refused (capacity/quota/active-session limit)"
        elif http_status == 400 or "rejected accelerator" in combined.lower():
            status = "REJECTED"
            detail = "HTTP 400 Backend rejected accelerator (not entitled)"
        else:
            status = "ERROR"
            err_text = proc.stderr.strip() or proc.stdout.strip()
            last_err = next(
                (ln.strip() for ln in reversed(err_text.splitlines()) if ln.strip()),
                f"exit code {proc.returncode}",
            )
            detail = last_err[:140]

        return ProbeResult(
            kind=kind,
            accelerator=accelerator,
            status=status,
            assigned=None,
            http_status=http_status,
            elapsed_s=elapsed,
            cleaned_up=True,
            detail=detail,
        )

    except subprocess.TimeoutExpired:
        elapsed = round(time.monotonic() - t0, 2)
        cleaned_up = _stop_session(colab_bin, session_name)
        return ProbeResult(
            kind=kind,
            accelerator=accelerator,
            status="TIMEOUT",
            assigned=None,
            http_status=None,
            elapsed_s=elapsed,
            cleaned_up=cleaned_up,
            detail=f"Timed out after {timeout_s}s",
        )
    except KeyboardInterrupt:
        _stop_session(colab_bin, session_name)
        raise


def _order_items(items: list[str], preferred: list[str]) -> list[str]:
    rank = {name: idx for idx, name in enumerate(preferred)}
    return sorted(items, key=lambda x: (rank.get(x.upper(), 999), x.upper()))


def _print_table(results: list[ProbeResult]) -> None:
    headers = ("TYPE", "ACCEL", "STATUS", "ASSIGNED", "HTTP", "TIME", "DETAIL")
    rows = [
        (
            r.kind,
            r.accelerator,
            r.status,
            r.assigned or "-",
            str(r.http_status) if r.http_status is not None else "-",
            f"{r.elapsed_s:.1f}s",
            r.detail,
        )
        for r in results
    ]
    widths = [
        max(len(headers[i]), *(len(row[i]) for row in rows))
        for i in range(len(headers))
    ]
    fmt = "  ".join(f"{{:<{w}}}" for w in widths)
    print(fmt.format(*headers))
    print(fmt.format(*("-" * w for w in widths)))
    for row in rows:
        print(fmt.format(*row))


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Check Google Colab GPU & TPU entitlement and live single-attempt availability."
    )
    parser.add_argument(
        "--gpus",
        help="Comma-separated subset of GPU types to probe (e.g. L4,A100).",
    )
    parser.add_argument(
        "--tpus",
        help="Comma-separated subset of TPU types to probe (e.g. V6E1,V5E1).",
    )
    parser.add_argument(
        "--gpus-only",
        action="store_true",
        help="Probe all eligible GPUs only (skip TPUs).",
    )
    parser.add_argument(
        "--tpus-only",
        action="store_true",
        help="Probe all eligible TPUs only (skip GPUs).",
    )
    parser.add_argument(
        "--entitlement-only",
        action="store_true",
        help="Only query `/tun/m/ccu-info` without probing live allocation (0 CUs).",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=60,
        help="Per-accelerator request timeout in seconds (default: 60).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Output machine-readable JSON.",
    )
    args = parser.parse_args()

    colab_bin = _ensure_colab_cli()
    info_before = fetch_ccu_info(colab_bin)

    eligible_gpus: list[str] = _order_items(
        info_before.get("eligibleGpus", []), PREFERRED_GPU_ORDER
    )
    ineligible_gpus: list[str] = info_before.get("ineligibleGpus", [])
    eligible_tpus: list[str] = _order_items(
        info_before.get("eligibleTpus", []), PREFERRED_TPU_ORDER
    )

    targets: list[tuple[str, str]] = []
    if args.gpus or args.tpus:
        if args.gpus:
            targets.extend(
                ("GPU", g.strip().upper()) for g in args.gpus.split(",") if g.strip()
            )
        if args.tpus:
            targets.extend(
                ("TPU", t.strip().upper()) for t in args.tpus.split(",") if t.strip()
            )
    elif args.gpus_only:
        targets.extend(("GPU", g) for g in eligible_gpus)
    elif args.tpus_only:
        targets.extend(("TPU", t) for t in eligible_tpus)
    else:
        targets.extend(("GPU", g) for g in eligible_gpus)
        targets.extend(("TPU", t) for t in eligible_tpus)

    if not args.as_json:
        print(
            f"Balance: {info_before.get('currentBalance', 0):.2f} CUs | "
            f"Rate: {info_before.get('consumptionRateHourly', 0):.2f}/hr | "
            f"Active assignments: {info_before.get('assignmentsCount', 0)}"
        )
        print(f"Eligible GPUs:   {', '.join(eligible_gpus) or 'none'}")
        print(f"Ineligible GPUs: {', '.join(ineligible_gpus) or 'none'}")
        print(f"Eligible TPUs:   {', '.join(eligible_tpus) or 'none'}")

    results: list[ProbeResult] = []
    if not args.entitlement_only:
        if not args.as_json:
            print(
                f"\nProbing {len(targets)} accelerator(s) (1 attempt each, auto-stop)...\n"
            )
        for kind, acc in targets:
            if not args.as_json:
                print(f"  -> probing {kind} {acc}...", flush=True)
            res = probe_accelerator(colab_bin, kind, acc, timeout_s=args.timeout)
            results.append(res)

    info_after = fetch_ccu_info(colab_bin) if results else info_before

    if args.as_json:
        payload = {
            "balance_before": info_before.get("currentBalance"),
            "balance_after": info_after.get("currentBalance"),
            "active_assignments_after": info_after.get("assignmentsCount"),
            "eligible_gpus": eligible_gpus,
            "ineligible_gpus": ineligible_gpus,
            "eligible_tpus": eligible_tpus,
            "probes": [asdict(r) for r in results],
        }
        print(json.dumps(payload, indent=2))
    elif results:
        print()
        _print_table(results)
        print(
            f"\nAfter probe -> Balance: {info_after.get('currentBalance', 0):.2f} CUs | "
            f"Active assignments: {info_after.get('assignmentsCount', 0)}"
        )

    if any(r.status == "AVAILABLE" for r in results) or args.entitlement_only:
        return 0
    return 1 if results else 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("\nInterrupted.", file=sys.stderr)
        sys.exit(130)
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(2)
