"""CLI & keep-resident interactive shell for Mantis local macOS runner.

Subcommands:
- `click "<target>"`: Instant 1-step visual click (~240 ms)
- `run "<intent>"`:   Multi-step System-2 plan + System-1 click + OS primitives
- `interactive`:      Keep Mantis MLX resident in RAM (<1.2 GB) for rapid repeated commands
- `doctor`:           Verify Metal GPU, exported MLX bundle, and macOS permissions
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

from PIL import Image

from mantis.mlx.runtime import CoarseToFineMode, MantisMLXPointer
from mantis.runner.executor import MantisEverydayRunner, TaskExecutionReport
from mantis.runner.macos_os import check_macos_permissions, request_macos_permissions
from mantis.runner.mcp_server import MantisMCPServer, _default_macos_mcp_confirm
from mantis.runner.planner import ActionStep, MLXLocalPlanner, RulePlanner
from mantis.runner.profile import DEFAULT_PROFILE_PATH, UserProfile
from mantis.runner.voice import DEFAULT_STT_MODEL

DEFAULT_V3_BUNDLE_DIR = Path("artifacts/phase8/mantis-v3-qwen3.5-0.8b-6bit")
FALLBACK_V3_BUNDLE_DIR = Path("artifacts/phase8/mantis-v3-qwen3.5-0.8b-4bit")
DEFAULT_ROUTER_V2_BUNDLE_DIR = Path("artifacts/phase12/mantis-router-v2-qwen3.5-2b-4bit")
DEFAULT_ROUTER_BUNDLE_DIR = Path("artifacts/phase10/mantis-router-qwen3.5-0.8b-4bit")
DEFAULT_V2_BUNDLE_DIR = Path("artifacts/phase6b/mantis-v2-qwen3.5-0.8b-6bit")
FALLBACK_V2_BUNDLE_DIR = Path("artifacts/phase6b/mantis-v2-qwen3.5-0.8b-4bit")
DEFAULT_BUNDLE_DIR = Path("artifacts/phase5/mantis-qwen3.5-0.8b-6bit")
FALLBACK_BUNDLE_DIR = Path("artifacts/phase5/mantis-qwen3.5-0.8b-4bit")


def _prompt_user_confirmation(step: ActionStep, reasons: tuple[str, ...]) -> bool:
    print("\n[MANTIS SAFETY GATE] Confirmation required before proceeding:")
    print(f"  Step:   {step.to_dict()}")
    for r in reasons:
        print(f"  Reason: {r}")
    try:
        answer = input("  Proceed? [y/N]: ").strip().lower()
    except EOFError:
        return False
    return answer in ("y", "yes")


def _print_report(report: TaskExecutionReport, *, as_json: bool = False) -> None:
    if as_json:
        print(json.dumps(report.to_dict(), indent=2))
        return
    mode = "DRY-RUN" if report.dry_run else "LIVE"
    status = "OK" if report.succeeded else "STOPPED"
    print(
        f"[{mode}] {status} | planner={report.planner_backend} ({report.planning_ms:.1f} ms) "
        f"| total={report.total_ms:.1f} ms | intent={report.intent!r}"
    )
    for step in report.steps:
        extras: list[str] = []
        if step.click_xy_pt is not None:
            extras.append(f"pt=({step.click_xy_pt[0]:.0f},{step.click_xy_pt[1]:.0f})")
        if step.confidence is not None:
            extras.append(f"p={step.confidence:.2f}")
        if step.timings_ms:
            cap = step.timings_ms.get("capture_ms")
            gnd = step.timings_ms.get("ground_ms")
            clk = step.timings_ms.get("click_inject_ms")
            if cap is not None and gnd is not None and clk is not None:
                extras.append(f"cap={cap:.1f}/gnd={gnd:.1f}/clk={clk:.1f}ms")
        if step.used_coarse_to_fine:
            extras.append("zoom=2stage")
        if step.retried:
            extras.append(f"retried={step.retry_source}")
        if step.overlay_path:
            extras.append(f"overlay={step.overlay_path}")
        extra_str = f" ({', '.join(extras)})" if extras else ""
        print(f"  {step.index + 1}. [{step.status:7s}] {step.duration_ms:6.1f} ms | {step.detail}{extra_str}")


def _resolve_default_bundle() -> Path:
    for candidate in (
        DEFAULT_V3_BUNDLE_DIR,
        FALLBACK_V3_BUNDLE_DIR,
        DEFAULT_V2_BUNDLE_DIR,
        FALLBACK_V2_BUNDLE_DIR,
        DEFAULT_BUNDLE_DIR,
        FALLBACK_BUNDLE_DIR,
    ):
        if candidate.is_dir():
            return candidate
    return DEFAULT_V3_BUNDLE_DIR


def _resolve_default_router_bundle(base_dir: Path | None = None) -> Path | None:
    """Auto-discover Router v2 (2B 4-bit) first, falling back cleanly to Phase 10 (0.8B 4-bit)."""
    candidates = (DEFAULT_ROUTER_V2_BUNDLE_DIR, DEFAULT_ROUTER_BUNDLE_DIR)
    for rel in candidates:
        cand = (base_dir / rel) if base_dir is not None else rel
        if (cand / "mantis_router_manifest.json").is_file():
            return cand
    return None


def _build_runner(args: argparse.Namespace) -> tuple[MantisMLXPointer, MantisEverydayRunner]:
    import threading

    mlx_lock = threading.RLock()
    pointer = MantisMLXPointer(args.bundle, mlx_lock=mlx_lock)
    pointer.warmup()

    router = None
    router_dir = getattr(args, "router_bundle", None)
    if not getattr(args, "no_router", False):
        resolved_router = Path(router_dir) if router_dir else _resolve_default_router_bundle()
        if resolved_router is not None and (resolved_router / "mantis_router_manifest.json").is_file():
            try:
                from mantis.mlx.router_runtime import MantisMLXRouter

                router = MantisMLXRouter(resolved_router, mlx_lock=mlx_lock)
                router.warmup()
            except Exception:
                router = None

    if getattr(args, "planner", "rule") == "mlx":
        planner = MLXLocalPlanner(model_id=args.planner_model)
    else:
        planner = RulePlanner()

    profile = UserProfile.load(args.profile) if getattr(args, "profile", None) else UserProfile()
    runner = MantisEverydayRunner(
        pointer=pointer,
        planner=planner,
        router=router,
        profile=profile,
        allow_sensitive_apps=getattr(args, "allow_sensitive_apps", False),
    )
    return pointer, runner


def _cmd_doctor(args: argparse.Namespace) -> int:
    bundle = Path(args.bundle)
    perms = check_macos_permissions()
    metal_ok = False
    metal_info = ""
    try:
        import mlx.core as mx

        metal_ok = bool(mx.metal.is_available())
        if metal_ok and hasattr(mx, "device_info"):
            info = mx.device_info()
        elif metal_ok and hasattr(mx.metal, "device_info"):
            info = mx.metal.device_info()
        else:
            info = {}
        metal_info = str(info.get("device_name", "Apple Silicon Metal"))
    except Exception as exc:
        metal_info = f"unavailable ({type(exc).__name__}: {exc})"

    manifest_path = bundle / "mantis_export_manifest.json"
    bundle_ok = bundle.is_dir() and (bundle / "config.json").is_file() and (
        (bundle / "pointer_head" / "pointer_head.safetensors").is_file()
        or (bundle / "pointer_head.safetensors").is_file()
    )
    router_dir = _resolve_default_router_bundle()
    report = {
        "metal_available": metal_ok,
        "metal_device": metal_info,
        "bundle_dir": str(bundle),
        "bundle_ready": bundle_ok,
        "router_bundle_dir": str(router_dir) if router_dir else None,
        "router_bundle_ready": router_dir is not None,
        "manifest": json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest_path.is_file()
        else None,
        "macos_permissions": perms,
        "profile_exists": Path(args.profile).is_file(),
        "profile_path": str(args.profile),
    }
    print(json.dumps(report, indent=2))
    return 0 if (metal_ok and bundle_ok) else 1


def _cmd_setup(args: argparse.Namespace) -> int:
    perms = request_macos_permissions(open_settings=not args.no_open)
    print(json.dumps(perms, indent=2))
    if perms["ready_for_live_control"]:
        print("\nAll macOS permissions are granted! You are ready for live control.")
        return 0
    print(
        "\nmacOS registered this app in Privacy & Security. Toggle it ON under "
        "Accessibility and Screen Recording, then restart your terminal/app."
    )
    return 0


def _cmd_app(args: argparse.Namespace) -> int:
    from mantis.runner.menubar_app import run_menubar_app

    return run_menubar_app(
        bundle_dir=args.bundle,
        profile_path=args.profile,
        stt_model=getattr(args, "stt_model", DEFAULT_STT_MODEL),
        stt_backend=getattr(args, "stt_backend", "whisper_mlx"),
        parakeet_dir=getattr(args, "parakeet_dir", None),
        start_live=not args.dry_run,
    )


def _cmd_mcp(args: argparse.Namespace) -> int:
    runner = None
    if not getattr(args, "look_only", False) and Path(args.bundle).is_dir():
        _, runner = _build_runner(args)
    server = MantisMCPServer(
        runner=runner,
        approval_fn=_default_macos_mcp_confirm if getattr(args, "live", False) else None,
        live_enabled=bool(getattr(args, "live", False)),
        allow_blocked_apps=bool(getattr(args, "allow_blocked_apps", False)),
    )
    sock_path = getattr(args, "socket", None)
    if sock_path:
        return server.serve_unix_socket(sock_path)
    return server.serve_stdio()


def _cmd_click(args: argparse.Namespace) -> int:
    _, runner = _build_runner(args)
    img = Image.open(args.image).convert("RGB") if args.image else None
    report = runner.click_anything(
        args.target,
        dry_run=not args.live,
        window_only=args.window,
        coarse_to_fine=args.zoom,
        image=img,
        overlay_path=args.overlay,
        confirm_fn=_prompt_user_confirmation if args.live else None,
    )
    _print_report(report, as_json=args.json)
    return 0 if report.succeeded else 1


def _cmd_run(args: argparse.Namespace) -> int:
    _, runner = _build_runner(args)
    img = Image.open(args.image).convert("RGB") if args.image else None
    report = runner.run_task(
        args.intent,
        dry_run=not args.live,
        window_only=args.window,
        static_image=img,
        overlay_dir=args.overlay_dir,
        confirm_fn=_prompt_user_confirmation if args.live else None,
    )
    _print_report(report, as_json=args.json)
    return 0 if report.succeeded else 1


def _cmd_interactive(args: argparse.Namespace) -> int:
    pointer, runner = _build_runner(args)
    mem = pointer.memory_stats()
    mode = "LIVE" if args.live else "DRY-RUN"
    print(
        f"Mantis resident ({mode}) | bundle={pointer.bundle_dir.name} | "
        f"weights={mem['weights_active_gb']:.2f} GB | rss={mem['rss_gb']:.2f} GB"
    )
    print("Enter an everyday command (prefix with 'click:' for 1-step click, 'quit' to exit):")
    while True:
        try:
            line = input("\nmantis> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting Mantis.")
            return 0
        if not line:
            continue
        if line.lower() in ("quit", "exit", "q"):
            return 0
        if line.lower().startswith("click:"):
            target = line.split(":", 1)[1].strip()
            rep = runner.click_anything(
                target,
                dry_run=not args.live,
                window_only=args.window,
                coarse_to_fine=args.zoom,
                overlay_path=args.overlay_dir / "last_click.png" if args.overlay_dir else None,
                confirm_fn=_prompt_user_confirmation if args.live else None,
            )
        else:
            rep = runner.run_task(
                line,
                dry_run=not args.live,
                window_only=args.window,
                overlay_dir=args.overlay_dir,
                confirm_fn=_prompt_user_confirmation if args.live else None,
            )
        _print_report(rep, as_json=args.json)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="mantis",
        description="Mantis — 100% local macOS visual pointer & everyday runner (Apple MLX)",
    )
    parser.add_argument(
        "--bundle",
        type=Path,
        default=_resolve_default_bundle(),
        help="Path to exported Mantis MLX model bundle",
    )
    parser.add_argument(
        "--profile",
        type=Path,
        default=DEFAULT_PROFILE_PATH,
        help="Path to local private UserProfile JSON (default ~/.mantis/profile.json)",
    )
    parser.add_argument("--json", action="store_true", help="Emit structured JSON output")
    parser.add_argument(
        "--mcp",
        action="store_true",
        help="Start Mantis local-only MCP JSON-RPC server over stdio (shortcut for `mantis mcp`)",
    )
    parser.add_argument(
        "--router-bundle",
        type=Path,
        default=None,
        help="Optional path to Phase 10 4-bit MLX semantic AX router bundle",
    )
    parser.add_argument("--no-router", action="store_true", help="Disable Phase 10 semantic AX router")

    sub = parser.add_subparsers(dest="command", required=False)

    # doctor
    sub.add_parser("doctor", help="Verify Metal GPU, MLX bundle, and macOS permissions")

    # setup
    p_setup = sub.add_parser(
        "setup",
        help="Trigger macOS Accessibility + Screen Recording prompts and open System Settings",
    )
    p_setup.add_argument("--no-open", action="store_true", help="Do not auto-open System Settings")

    # app
    p_app = sub.add_parser("app", help="Launch native macOS menu bar app + Cmd+Shift+M floating HUD")
    p_app.add_argument("--dry-run", action="store_true", help="Start in safe dry-run overlay mode")
    p_app.add_argument("--stt-backend", type=str, default="whisper_mlx", choices=["whisper_mlx", "parakeet_onnx"])
    p_app.add_argument("--stt-model", type=str, default=DEFAULT_STT_MODEL)
    p_app.add_argument("--parakeet-dir", type=Path, default=None)

    # mcp
    p_mcp = sub.add_parser(
        "mcp",
        help="Run local-only MCP server (`look` / `act`) over stdio or a private Unix socket",
    )
    p_mcp.add_argument("--live", action="store_true", help="Enable human-approved live `act` execution (default: preview-only)")
    p_mcp.add_argument("--socket", type=Path, default=None, help="Bind a local AF_UNIX socket (0o600) instead of stdio")
    p_mcp.add_argument("--look-only", action="store_true", help="Expose read-only `look` without loading MLX weights")
    p_mcp.add_argument("--allow-blocked-apps", action="store_true", help="Override MCP terminal/Settings blocklist")

    # click
    p_click = sub.add_parser("click", help="Instant 1-step visual click (~240 ms)")
    p_click.add_argument("target", type=str, help="Element description, e.g. 'Export CSV button'")
    p_click.add_argument("--live", action="store_true", help="Actually click (default is safe dry-run)")
    p_click.add_argument("--window", action="store_true", help="Capture frontmost window instead of full screen")
    p_click.add_argument(
        "--zoom",
        type=str,
        default="off",
        choices=["off", "auto", "always"],
        help="2-stage coarse-to-fine zoom crop mode (default: off for fastest <250ms clicks)",
    )
    p_click.add_argument("--image", type=Path, default=None, help="Offline screenshot PNG to test on")
    p_click.add_argument("--overlay", type=Path, default=None, help="Save annotated click crosshair PNG")
    p_click.add_argument("--allow-sensitive-apps", action="store_true")

    # run
    p_run = sub.add_parser("run", help="Plan & execute a multi-step everyday macOS task")
    p_run.add_argument("intent", type=str, help="Natural language task, e.g. 'open System Settings and turn off Bluetooth'")
    p_run.add_argument("--live", action="store_true", help="Actually execute OS actions (default is dry-run)")
    p_run.add_argument("--window", action="store_true", help="Capture frontmost window for visual steps")
    p_run.add_argument("--planner", type=str, default="rule", choices=["rule", "mlx"])
    p_run.add_argument("--planner-model", type=str, default="mlx-community/Qwen3.5-4B-4bit")
    p_run.add_argument("--image", type=Path, default=None, help="Offline screenshot PNG for dry-run testing")
    p_run.add_argument("--overlay-dir", type=Path, default=None, help="Save annotated step overlays")
    p_run.add_argument("--allow-sensitive-apps", action="store_true")

    # interactive
    p_int = sub.add_parser("interactive", help="Keep Mantis resident in RAM for instant repeated commands")
    p_int.add_argument("--live", action="store_true", help="Actually execute OS actions (default is dry-run)")
    p_int.add_argument("--window", action="store_true")
    p_int.add_argument("--zoom", type=str, default="off", choices=["off", "auto", "always"])
    p_int.add_argument("--planner", type=str, default="rule", choices=["rule", "mlx"])
    p_int.add_argument("--planner-model", type=str, default="mlx-community/Qwen3.5-4B-4bit")
    p_int.add_argument("--overlay-dir", type=Path, default=None)
    p_int.add_argument("--allow-sensitive-apps", action="store_true")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if getattr(args, "mcp", False) and not args.command:
        return _cmd_mcp(args)
    if not args.command:
        parser.error("a command is required (or pass --mcp)")
    if args.command == "doctor":
        return _cmd_doctor(args)
    if args.command == "setup":
        return _cmd_setup(args)
    if args.command == "app":
        return _cmd_app(args)
    if args.command == "mcp":
        return _cmd_mcp(args)
    if args.command == "click":
        return _cmd_click(args)
    if args.command == "run":
        return _cmd_run(args)
    if args.command == "interactive":
        return _cmd_interactive(args)
    parser.error(f"Unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
