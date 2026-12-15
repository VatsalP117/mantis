#!/usr/bin/env python3
"""Build scaled Phase 4 training & frozen eval Parquet shards on Colab (or locally).

Combines verified Phase 3 adapters into leakage-firewalled Parquet shards:
1. Frozen Evals (registered FIRST into LeakageFirewall):
   - `everyday_macos_100.parquet` (carried over from Phase 3)
   - `screenspot_v2.parquet` (OS-Copilot/ScreenSpot-v2 desktop + web)
   - `screenspot_pro_macos.parquet` (TIGER-Lab/ScreenSpot-Pro macOS split)
2. Scaled Training Corpus (filtered via exact SHA-256 + perceptual dHash):
   - `agentsea/wave-ui-25k` (desktop/web GUI elements)
   - `OS-Copilot/OS-Atlas-data` (`desktop_domain/macos_splited.json` + optional Linux)
   - Optional Playwright synthetic macOS UIs (disjoint train seeds 0..999_999)
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
import sys
import time
import zipfile
from collections import Counter
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from mantis.data.adapters import (
    load_screenspot_v2_records,
    parse_os_atlas_screenshot_entry,
    stream_screenspot_pro_records,
    stream_wave_ui_records,
)
from mantis.data.firewall import LeakageFirewall
from mantis.data.schema import GroundingRecord, decode_pil_image, read_parquet_shard, write_parquet_shard


def load_os_atlas_desktop_records(
    *,
    domains: tuple[str, ...] = ("macos",),
    limit_per_domain: int = 4000,
    max_elements_per_screen: int = 8,
    max_width: int = 640,
    max_height: int = 400,
    seed: int = 42,
) -> list[GroundingRecord]:
    """Download and parse OS-Atlas desktop splits (`macos`, `linux`) from Hugging Face."""
    from huggingface_hub import hf_hub_download

    rng = random.Random(seed)
    records: list[GroundingRecord] = []

    for domain in domains:
        if domain not in ("macos", "linux"):
            raise ValueError(f"Unsupported OS-Atlas desktop domain: {domain!r} (expected macos or linux)")
        json_file = f"desktop_domain/{domain}_splited.json"
        zip_file = f"desktop_domain/{domain}_images.zip"

        print(f"[os-atlas] Downloading {json_file} & {zip_file}...", flush=True)
        json_path = hf_hub_download("OS-Copilot/OS-Atlas-data", json_file, repo_type="dataset")
        zip_path = hf_hub_download("OS-Copilot/OS-Atlas-data", zip_file, repo_type="dataset")

        entries = json.loads(Path(json_path).read_text(encoding="utf-8"))
        rng.shuffle(entries)

        domain_records: list[GroundingRecord] = []
        with zipfile.ZipFile(zip_path, "r") as zf:
            by_name = {Path(m).name: m for m in zf.namelist() if not m.endswith("/")}
            for entry in entries:
                if len(domain_records) >= limit_per_domain:
                    break
                fname = Path(str(entry.get("img_filename", ""))).name
                member = by_name.get(fname)
                if member is None:
                    continue
                try:
                    img = decode_pil_image(zf.read(member))
                except Exception:
                    continue
                parsed = parse_os_atlas_screenshot_entry(
                    entry,
                    img,
                    domain=domain,
                    split="train",
                    max_elements_per_screen=max_elements_per_screen,
                    interactive_only=True,
                    max_width=max_width,
                    max_height=max_height,
                )
                for rec in parsed:
                    domain_records.append(rec)
                    if len(domain_records) >= limit_per_domain:
                        break

        print(f"[os-atlas] Parsed {len(domain_records)} clean `{domain}` records.", flush=True)
        records.extend(domain_records)

    return records


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build scaled Phase 4 Colab training & eval shards")
    parser.add_argument("--data-dir", type=Path, default=Path("data/phase4_colab"))
    parser.add_argument(
        "--everyday-eval-parquet",
        type=Path,
        default=Path("data/phase3_pilot/eval/everyday_macos_100.parquet"),
        help="Frozen Everyday macOS 100 Parquet shard from Phase 3.",
    )
    parser.add_argument("--wave-ui-limit", type=int, default=4000)
    parser.add_argument(
        "--os-atlas-domains",
        default="macos",
        help="Comma-separated OS-Atlas desktop domains to include (macos,linux or empty to skip).",
    )
    parser.add_argument("--os-atlas-limit-per-domain", type=int, default=4000)
    parser.add_argument("--playwright-train", type=int, default=0)
    parser.add_argument("--screenspot-v2-limit-per-domain", type=int, default=200)
    parser.add_argument("--screenspot-pro-limit", type=int, default=150)
    parser.add_argument("--skip-screenspot-v2", action="store_true")
    parser.add_argument("--skip-screenspot-pro", action="store_true")
    parser.add_argument("--max-width", type=int, default=640)
    parser.add_argument("--max-height", type=int, default=400)
    parser.add_argument("--shard-size", type=int, default=2500)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    t0 = time.perf_counter()
    train_dir = args.data_dir / "train"
    eval_dir = args.data_dir / "eval"
    train_dir.mkdir(parents=True, exist_ok=True)
    eval_dir.mkdir(parents=True, exist_ok=True)

    eval_splits: dict[str, list[GroundingRecord]] = {}

    # 1. Load frozen eval shards first so LeakageFirewall protects every held-out screen
    if args.everyday_eval_parquet.exists():
        dst = eval_dir / "everyday_macos_100.parquet"
        if args.everyday_eval_parquet.resolve() != dst.resolve():
            shutil.copy2(args.everyday_eval_parquet, dst)
        recs = read_parquet_shard(dst, load_image_bytes=True)
        eval_splits["everyday_macos_100"] = recs
        print(f"[eval] Loaded frozen everyday_macos_100: {len(recs)} records", flush=True)
    else:
        print(f"[warn] Frozen everyday_macos_100 not found at {args.everyday_eval_parquet}", flush=True)

    if not args.skip_screenspot_pro and args.screenspot_pro_limit > 0:
        print(f"[eval] Streaming up to {args.screenspot_pro_limit} macOS samples from ScreenSpot-Pro...", flush=True)
        ss_pro = list(
            stream_screenspot_pro_records(
                split="test",
                limit=args.screenspot_pro_limit,
                platforms={"macos"},
                max_width=args.max_width,
                max_height=args.max_height,
            )
        )
        if ss_pro:
            write_parquet_shard(ss_pro, eval_dir / "screenspot_pro_macos.parquet")
            eval_splits["screenspot_pro_macos"] = ss_pro
            print(f"[eval] Saved screenspot_pro_macos: {len(ss_pro)} records", flush=True)

    if not args.skip_screenspot_v2 and args.screenspot_v2_limit_per_domain > 0:
        print(
            f"[eval] Loading ScreenSpot-v2 desktop+web (up to {args.screenspot_v2_limit_per_domain}/domain)...",
            flush=True,
        )
        ss_v2 = load_screenspot_v2_records(
            domains=("desktop", "web"),
            limit_per_domain=args.screenspot_v2_limit_per_domain,
            max_width=args.max_width,
            max_height=args.max_height,
        )
        if ss_v2:
            write_parquet_shard(ss_v2, eval_dir / "screenspot_v2.parquet")
            eval_splits["screenspot_v2"] = ss_v2
            print(f"[eval] Saved screenspot_v2: {len(ss_v2)} records", flush=True)

    # 2. Collect scaled training corpus
    raw_train: list[GroundingRecord] = []

    if args.wave_ui_limit > 0:
        print(f"[train] Streaming up to {args.wave_ui_limit} records from agentsea/wave-ui-25k...", flush=True)
        wave_recs = list(
            stream_wave_ui_records(
                limit=args.wave_ui_limit,
                max_width=args.max_width,
                max_height=args.max_height,
            )
        )
        print(f"[train] Collected {len(wave_recs)} clean WaveUI records.", flush=True)
        raw_train.extend(wave_recs)

    atlas_domains = tuple(d.strip().lower() for d in args.os_atlas_domains.split(",") if d.strip())
    if atlas_domains and args.os_atlas_limit_per_domain > 0:
        atlas_recs = load_os_atlas_desktop_records(
            domains=atlas_domains,
            limit_per_domain=args.os_atlas_limit_per_domain,
            max_width=args.max_width,
            max_height=args.max_height,
            seed=args.seed,
        )
        raw_train.extend(atlas_recs)

    if args.playwright_train > 0:
        from mantis.data.playwright_synth import TRAIN_SEED_RANGE, generate_playwright_records

        print(f"[train] Generating {args.playwright_train} Playwright synthetic macOS records...", flush=True)
        pw_recs = generate_playwright_records(
            num_records=args.playwright_train,
            split="train",
            seed_start=TRAIN_SEED_RANGE[0],
            max_width=args.max_width,
            max_height=args.max_height,
            max_targets_per_screen=5,
            source_name="playwright_synth",
        )
        raw_train.extend(pw_recs)

    if not raw_train:
        raise RuntimeError("Collected 0 training records! Check dataset flags.")

    # 3. Leakage firewall across all frozen eval benchmarks
    print(f"[firewall] Auditing {len(raw_train)} training candidates against {len(eval_splits)} eval splits...", flush=True)
    firewall = LeakageFirewall(dhash_threshold=4)
    for recs in eval_splits.values():
        firewall.register_eval_records(recs)
    clean_train, audit = firewall.filter_training_records(raw_train)

    rng = random.Random(args.seed)
    rng.shuffle(clean_train)

    # Clear stale train shards before writing new sharded outputs
    for old in train_dir.glob("train_*.parquet"):
        old.unlink()

    shard_paths: list[str] = []
    for idx, start in enumerate(range(0, len(clean_train), args.shard_size)):
        chunk = clean_train[start : start + args.shard_size]
        sp = write_parquet_shard(chunk, train_dir / f"train_{idx:03d}.parquet")
        shard_paths.append(str(sp))

    manifest = {
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "resolution": [args.max_width, args.max_height],
        "train_total": len(clean_train),
        "train_by_source": dict(sorted(Counter(r.source for r in clean_train).items())),
        "train_micro_targets": sum(1 for r in clean_train if "micro_target" in r.tags),
        "train_shards": shard_paths,
        "eval_counts": {k: len(v) for k, v in eval_splits.items()},
        "firewall_audit": audit.to_dict(),
    }
    manifest_path = args.data_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"[done] Built {len(clean_train)} clean training records across {len(shard_paths)} shard(s).", flush=True)
    print(json.dumps(manifest, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
