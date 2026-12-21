#!/usr/bin/env python3
"""Build scaled Phase 4 / Phase 6B training & frozen eval Parquet shards on Colab (or locally).

Combines verified adapters into leakage-firewalled Parquet shards:
1. Frozen Evals (registered FIRST into LeakageFirewall):
   - `everyday_macos_100.parquet` (carried over from Phase 3)
   - `screenspot_v2.parquet` (OS-Copilot/ScreenSpot-v2 desktop + web; ALL desktop+web+mobile indexed into firewall)
   - `screenspot_pro_macos.parquet` (TIGER-Lab/ScreenSpot-Pro macOS split)
   - Optional native-res `*_native.parquet` shards for real Stage-2 coarse-to-fine zoom evaluation
2. Scaled Training Corpus (parent-screen firewall-checked + exact SHA-256 + perceptual dHash):
   - `agentsea/wave-ui` / `agentsea/wave-ui-25k` (desktop/web GUI elements, excluding raw ScreenSpot source)
   - `moondream/seeclick` (real 1920x1080 web pages, prioritizing hover/icon & diverse controls)
   - `showlab/ShowUI-desktop` (native 3360x2100 macOS desktop screenshots, 4 instruction styles)
   - `OS-Copilot/OS-Atlas-data` (`desktop_domain/macos` + `linux`)
   - Optional Playwright synthetic macOS UIs (disjoint train seeds 0..999_999)
   - Optional native-resolution `384x384` jittered zoom crops around ground-truth targets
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
    load_aria_ui_desktop_records,
    load_screenspot_v2_records,
    parse_os_atlas_screenshot_entry,
    stream_screenspot_pro_records,
    stream_seeclick_records,
    stream_showui_desktop_records,
    stream_wave_ui_records,
)
from mantis.data.firewall import LeakageFirewall
from mantis.data.schema import GroundingRecord, decode_pil_image, read_parquet_shard, write_parquet_shard
from mantis.data.zoom_crop import ZoomCropConfig


def load_os_atlas_desktop_records(
    *,
    domains: tuple[str, ...] = ("macos",),
    limit_per_domain: int = 4000,
    max_elements_per_screen: int = 8,
    prioritize_icons: bool = False,
    max_width: int = 640,
    max_height: int = 400,
    zoom_crop_ratio: float = 0.0,
    zoom_config: ZoomCropConfig | None = None,
    image_store_dir: Path | None = None,
    image_path_base: Path | None = None,
    firewall: LeakageFirewall | None = None,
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
                    prioritize_icons=prioritize_icons,
                    max_width=max_width,
                    max_height=max_height,
                    image_store_dir=image_store_dir,
                    image_path_base=image_path_base,
                    zoom_crop_ratio=zoom_crop_ratio,
                    zoom_config=zoom_config,
                    firewall=firewall,
                    rng=rng,
                )
                for rec in parsed:
                    domain_records.append(rec)
                    if len(domain_records) >= limit_per_domain:
                        break

        n_zoom = sum(1 for r in domain_records if "zoom_crop" in r.tags)
        print(
            f"[os-atlas] Parsed {len(domain_records)} clean `{domain}` records ({n_zoom} zoom crops).",
            flush=True,
        )
        records.extend(domain_records)

    return records


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build scaled Phase 4/6B Colab training & eval shards")
    parser.add_argument("--data-dir", type=Path, default=Path("data/phase4_colab"))
    parser.add_argument(
        "--everyday-eval-parquet",
        type=Path,
        default=Path("data/phase3_pilot/eval/everyday_macos_100.parquet"),
        help="Frozen Everyday macOS 100 Parquet shard from Phase 3.",
    )
    parser.add_argument("--wave-ui-dataset", default="agentsea/wave-ui-25k")
    parser.add_argument("--wave-ui-splits", default="train")
    parser.add_argument("--wave-ui-platforms", default="")
    parser.add_argument("--wave-ui-limit", type=int, default=4000)
    parser.add_argument("--seeclick-limit", type=int, default=0)
    parser.add_argument("--seeclick-max-per-screen", type=int, default=6)
    parser.add_argument("--seeclick-shard-offset", type=int, default=0)
    parser.add_argument("--seeclick-icon-heavy", action="store_true")
    parser.add_argument("--showui-desktop-limit", type=int, default=0)
    parser.add_argument(
        "--aria-ui-splits",
        default="",
        help="Comma-separated Aria-UI clean desktop splits to include (fix_batch2,fix or empty to skip).",
    )
    parser.add_argument("--aria-ui-limit", type=int, default=0)
    parser.add_argument("--aria-ui-max-per-screen", type=int, default=12)
    parser.add_argument(
        "--os-atlas-domains",
        default="macos",
        help="Comma-separated OS-Atlas desktop domains to include (macos,linux or empty to skip).",
    )
    parser.add_argument("--os-atlas-limit-per-domain", type=int, default=4000)
    parser.add_argument("--os-atlas-max-per-screen", type=int, default=8)
    parser.add_argument("--os-atlas-prioritize-icons", action="store_true")
    parser.add_argument("--playwright-train", type=int, default=0)
    parser.add_argument("--zoom-crop-ratio", type=float, default=0.0)
    parser.add_argument("--zoom-crop-size", type=int, default=384)
    parser.add_argument(
        "--zoom-multiscale",
        action="store_true",
        help="Enable Phase 8 multi-scale (288-512px) + realistic Stage-1 edge-jitter zoom crops.",
    )
    parser.add_argument("--zoom-min-window-px", type=int, default=None)
    parser.add_argument("--zoom-max-window-px", type=int, default=None)
    parser.add_argument("--zoom-edge-jitter-prob", type=float, default=None)
    parser.add_argument(
        "--externalize-images",
        action="store_true",
        help="Write lossless PNGs content-addressed to <data-dir>/images/ instead of embedding in Parquet.",
    )
    parser.add_argument(
        "--save-native-evals",
        action="store_true",
        help="Also save high-resolution eval shards (*_native.parquet) for real 2-stage zoom evaluation.",
    )
    parser.add_argument("--screenspot-v2-limit-per-domain", type=int, default=200)
    parser.add_argument("--screenspot-pro-limit", type=int, default=150)
    parser.add_argument("--skip-screenspot-v2", action="store_true")
    parser.add_argument("--skip-screenspot-pro", action="store_true")
    parser.add_argument("--max-width", type=int, default=640)
    parser.add_argument("--max-height", type=int, default=400)
    parser.add_argument("--shard-size", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    t0 = time.perf_counter()
    train_dir = args.data_dir / "train"
    eval_dir = args.data_dir / "eval"
    train_dir.mkdir(parents=True, exist_ok=True)
    eval_dir.mkdir(parents=True, exist_ok=True)

    image_store_dir = (args.data_dir / "images") if args.externalize_images else None
    image_path_base = args.data_dir if args.externalize_images else None
    if args.zoom_multiscale:
        base_z = ZoomCropConfig.v3_multiscale(crop_size_px=args.zoom_crop_size)
        zoom_cfg = ZoomCropConfig(
            crop_size_px=base_z.crop_size_px,
            min_fraction=base_z.min_fraction,
            max_fraction=base_z.max_fraction,
            center_jitter_fraction=base_z.center_jitter_fraction,
            min_window_px=(
                args.zoom_min_window_px if args.zoom_min_window_px is not None else base_z.min_window_px
            ),
            max_window_px=(
                args.zoom_max_window_px if args.zoom_max_window_px is not None else base_z.max_window_px
            ),
            edge_jitter_prob=(
                args.zoom_edge_jitter_prob
                if args.zoom_edge_jitter_prob is not None
                else base_z.edge_jitter_prob
            ),
            edge_jitter_fraction=base_z.edge_jitter_fraction,
        )
    else:
        zoom_cfg = ZoomCropConfig(
            crop_size_px=args.zoom_crop_size,
            min_window_px=args.zoom_min_window_px,
            max_window_px=args.zoom_max_window_px,
            edge_jitter_prob=args.zoom_edge_jitter_prob or 0.0,
        )

    eval_splits: dict[str, list[GroundingRecord]] = {}
    firewall = LeakageFirewall(dhash_threshold=4)

    # 1. Load & register ALL frozen eval shards FIRST so LeakageFirewall protects every held-out screen
    if args.everyday_eval_parquet.exists():
        dst = eval_dir / "everyday_macos_100.parquet"
        if args.everyday_eval_parquet.resolve() != dst.resolve():
            shutil.copy2(args.everyday_eval_parquet, dst)
        recs = read_parquet_shard(dst, load_image_bytes=True)
        eval_splits["everyday_macos_100"] = recs
        firewall.register_eval_records(recs)
        print(f"[eval] Loaded frozen everyday_macos_100: {len(recs)} records", flush=True)
    else:
        print(f"[warn] Frozen everyday_macos_100 not found at {args.everyday_eval_parquet}", flush=True)

    if not args.skip_screenspot_pro and args.screenspot_pro_limit > 0:
        print(f"[eval] Streaming up to {args.screenspot_pro_limit} macOS samples from ScreenSpot-Pro...", flush=True)
        ss_pro_native = list(
            stream_screenspot_pro_records(
                split="test",
                limit=args.screenspot_pro_limit,
                platforms={"macos"},
                max_width=2560,
                max_height=1600,
            )
        )
        if ss_pro_native:
            firewall.register_eval_records(ss_pro_native)
            if args.save_native_evals:
                write_parquet_shard(ss_pro_native, eval_dir / "screenspot_pro_macos_native.parquet")
                print(
                    f"[eval] Saved screenspot_pro_macos_native: {len(ss_pro_native)} records",
                    flush=True,
                )
            # Also save standard 640x400 eval shard for 1-stage apples-to-apples tracking
            from mantis.data.hygiene import finalize_record_with_image

            ss_pro_640 = [
                finalize_record_with_image(
                    r, decode_pil_image(r.image_bytes), max_width=args.max_width, max_height=args.max_height
                )
                for r in ss_pro_native
                if r.image_bytes is not None
            ]
            firewall.register_eval_records(ss_pro_640)
            write_parquet_shard(ss_pro_640, eval_dir / "screenspot_pro_macos.parquet")
            eval_splits["screenspot_pro_macos"] = ss_pro_640
            print(f"[eval] Saved screenspot_pro_macos: {len(ss_pro_640)} records", flush=True)

    if not args.skip_screenspot_v2 and args.screenspot_v2_limit_per_domain > 0:
        print(
            f"[eval] Loading ScreenSpot-v2 (indexing ALL desktop+web+mobile into LeakageFirewall)...",
            flush=True,
        )
        # Index ALL ScreenSpot-v2 screens into firewall (0% chance of leaking un-evaluated screens)
        ss_v2_all = load_screenspot_v2_records(
            domains=("desktop", "web", "mobile"),
            limit_per_domain=None,
            max_width=args.max_width,
            max_height=args.max_height,
        )
        firewall.register_eval_records(ss_v2_all)

        # Keep exact 200 desktop + 200 web split for apples-to-apples Phase 4 comparison
        ss_v2_desktop = [r for r in ss_v2_all if "desktop" in r.tags][: args.screenspot_v2_limit_per_domain]
        ss_v2_web = [r for r in ss_v2_all if "web" in r.tags][: args.screenspot_v2_limit_per_domain]
        ss_v2 = ss_v2_desktop + ss_v2_web
        if ss_v2:
            write_parquet_shard(ss_v2, eval_dir / "screenspot_v2.parquet")
            eval_splits["screenspot_v2"] = ss_v2
            print(
                f"[eval] Saved screenspot_v2: {len(ss_v2)} records "
                f"(indexed all {len(ss_v2_all)} ScreenSpot-v2 records in firewall)",
                flush=True,
            )

        if args.save_native_evals:
            ss_v2_native = load_screenspot_v2_records(
                domains=("desktop", "web"),
                limit_per_domain=args.screenspot_v2_limit_per_domain,
                max_width=1920,
                max_height=1200,
            )
            if ss_v2_native:
                firewall.register_eval_records(ss_v2_native)
                write_parquet_shard(ss_v2_native, eval_dir / "screenspot_v2_native.parquet")
                print(f"[eval] Saved screenspot_v2_native: {len(ss_v2_native)} records", flush=True)

    # 2. Collect scaled training corpus (each adapter checks parent screen against `firewall` before zoom cropping)
    raw_train: list[GroundingRecord] = []

    if args.wave_ui_limit > 0:
        wave_splits = tuple(s.strip() for s in args.wave_ui_splits.split(",") if s.strip()) or ("train",)
        wave_platforms = (
            {p.strip().lower() for p in args.wave_ui_platforms.split(",") if p.strip()}
            if args.wave_ui_platforms.strip()
            else None
        )
        print(
            f"[train] Streaming up to {args.wave_ui_limit} records from {args.wave_ui_dataset} "
            f"(splits={wave_splits}, platforms={wave_platforms}, zoom_ratio={args.zoom_crop_ratio})...",
            flush=True,
        )
        wave_recs = list(
            stream_wave_ui_records(
                limit=args.wave_ui_limit,
                dataset_id=args.wave_ui_dataset,
                splits=wave_splits,
                platforms=wave_platforms,
                max_width=args.max_width,
                max_height=args.max_height,
                zoom_crop_ratio=args.zoom_crop_ratio,
                zoom_config=zoom_cfg,
                image_store_dir=image_store_dir,
                image_path_base=image_path_base,
                firewall=firewall,
                seed=args.seed,
            )
        )
        n_zoom = sum(1 for r in wave_recs if "zoom_crop" in r.tags)
        print(f"[train] Collected {len(wave_recs)} clean WaveUI records ({n_zoom} zoom crops).", flush=True)
        raw_train.extend(wave_recs)

    if args.seeclick_limit > 0:
        print(
            f"[train] Streaming up to {args.seeclick_limit} real web records from moondream/seeclick "
            f"(max_per_screen={args.seeclick_max_per_screen}, shard_offset={args.seeclick_shard_offset}, "
            f"icon_heavy={args.seeclick_icon_heavy}, zoom_ratio={args.zoom_crop_ratio})...",
            flush=True,
        )
        sc_recs = list(
            stream_seeclick_records(
                limit=args.seeclick_limit,
                max_elements_per_screen=args.seeclick_max_per_screen,
                shard_offset=args.seeclick_shard_offset,
                icon_heavy=args.seeclick_icon_heavy,
                max_width=args.max_width,
                max_height=args.max_height,
                zoom_crop_ratio=args.zoom_crop_ratio,
                zoom_config=zoom_cfg,
                image_store_dir=image_store_dir,
                image_path_base=image_path_base,
                firewall=firewall,
                seed=args.seed + 101,
            )
        )
        n_zoom = sum(1 for r in sc_recs if "zoom_crop" in r.tags)
        n_icons = sum(1 for r in sc_recs if r.element_type == "icon")
        print(
            f"[train] Collected {len(sc_recs)} clean SeeClick web records ({n_icons} icons, {n_zoom} zoom crops).",
            flush=True,
        )
        raw_train.extend(sc_recs)

    aria_splits = tuple(s.strip() for s in args.aria_ui_splits.split(",") if s.strip())
    if aria_splits and args.aria_ui_limit > 0:
        print(
            f"[train] Loading up to {args.aria_ui_limit} desktop records from Aria-UI/Aria-UI_Data "
            f"(splits={aria_splits}, max_per_screen={args.aria_ui_max_per_screen}, zoom_ratio={args.zoom_crop_ratio})...",
            flush=True,
        )
        aria_recs = load_aria_ui_desktop_records(
            splits=aria_splits,
            limit=args.aria_ui_limit,
            max_elements_per_screen=args.aria_ui_max_per_screen,
            prioritize_icons=True,
            max_width=args.max_width,
            max_height=args.max_height,
            zoom_crop_ratio=args.zoom_crop_ratio,
            zoom_config=zoom_cfg,
            image_store_dir=image_store_dir,
            image_path_base=image_path_base,
            firewall=firewall,
            seed=args.seed + 303,
        )
        n_zoom = sum(1 for r in aria_recs if "zoom_crop" in r.tags)
        n_icons = sum(1 for r in aria_recs if r.element_type == "icon")
        print(
            f"[train] Collected {len(aria_recs)} clean Aria-UI desktop records ({n_icons} icons, {n_zoom} zoom crops).",
            flush=True,
        )
        raw_train.extend(aria_recs)

    if args.showui_desktop_limit > 0:
        print(
            f"[train] Streaming up to {args.showui_desktop_limit} native Retina macOS records from showlab/ShowUI-desktop...",
            flush=True,
        )
        showui_recs = list(
            stream_showui_desktop_records(
                limit=args.showui_desktop_limit,
                max_width=args.max_width,
                max_height=args.max_height,
                zoom_crop_ratio=args.zoom_crop_ratio,
                zoom_config=zoom_cfg,
                image_store_dir=image_store_dir,
                image_path_base=image_path_base,
                firewall=firewall,
                seed=args.seed + 202,
            )
        )
        n_zoom = sum(1 for r in showui_recs if "zoom_crop" in r.tags)
        print(
            f"[train] Collected {len(showui_recs)} clean ShowUI-desktop records ({n_zoom} zoom crops).",
            flush=True,
        )
        raw_train.extend(showui_recs)

    atlas_domains = tuple(d.strip().lower() for d in args.os_atlas_domains.split(",") if d.strip())
    if atlas_domains and args.os_atlas_limit_per_domain > 0:
        atlas_recs = load_os_atlas_desktop_records(
            domains=atlas_domains,
            limit_per_domain=args.os_atlas_limit_per_domain,
            max_elements_per_screen=args.os_atlas_max_per_screen,
            prioritize_icons=args.os_atlas_prioritize_icons,
            max_width=args.max_width,
            max_height=args.max_height,
            zoom_crop_ratio=args.zoom_crop_ratio,
            zoom_config=zoom_cfg,
            image_store_dir=image_store_dir,
            image_path_base=image_path_base,
            firewall=firewall,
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
            max_targets_per_screen=6,
            source_name="playwright_synth",
            image_store_dir=image_store_dir,
            image_path_base=image_path_base,
            zoom_crop_ratio=args.zoom_crop_ratio,
        )
        n_zoom = sum(1 for r in pw_recs if "zoom_crop" in r.tags)
        print(f"[train] Generated {len(pw_recs)} Playwright records ({n_zoom} zoom crops).", flush=True)
        raw_train.extend(pw_recs)

    if not raw_train:
        raise RuntimeError("Collected 0 training records! Check dataset flags.")

    # 3. Final LeakageFirewall audit across all frozen eval benchmarks & pair deduplication
    print(f"[firewall] Auditing {len(raw_train)} training candidates against {len(eval_splits)} eval splits...", flush=True)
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
        "externalize_images": bool(args.externalize_images),
        "zoom_crop_ratio": float(args.zoom_crop_ratio),
        "zoom_crop_size": int(args.zoom_crop_size),
        "zoom_multiscale": bool(args.zoom_multiscale),
        "train_total": len(clean_train),
        "train_zoom_crops": sum(1 for r in clean_train if "zoom_crop" in r.tags),
        "train_edge_zoom_crops": sum(1 for r in clean_train if "edge_zoom_crop" in r.tags),
        "train_full_screen": sum(1 for r in clean_train if "zoom_crop" not in r.tags),
        "train_by_source": dict(sorted(Counter(r.source for r in clean_train).items())),
        "train_by_element_type": dict(sorted(Counter(r.element_type for r in clean_train).items())),
        "train_micro_targets": sum(1 for r in clean_train if "micro_target" in r.tags),
        "train_shards": shard_paths,
        "eval_counts": {k: len(v) for k, v in eval_splits.items()},
        "firewall_audit": audit.to_dict(),
    }
    manifest_path = args.data_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(
        f"[done] Built {len(clean_train)} clean training records "
        f"({manifest['train_full_screen']} full + {manifest['train_zoom_crops']} zoom crops) "
        f"across {len(shard_paths)} shard(s).",
        flush=True,
    )
    print(json.dumps(manifest, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
