#!/usr/bin/env python3
"""Build a signed native macOS `Mantis.app` bundle for zero-terminal onboarding.

Why a real `.app` bundle matters on macOS:
- macOS Privacy & Security (Accessibility + Screen Recording) attributes permissions
  to an app's `CFBundleIdentifier` + code signature.
- With `Mantis.app`, users never have to hunt for "Terminal" or click `+` in System
  Settings: double-clicking `Mantis.app` (or launching from Spotlight) shows "Mantis"
  directly in macOS Privacy & Security and opens the menu bar + `Cmd+Shift+M` HUD.
"""

from __future__ import annotations

import argparse
import os
import plistlib
import shutil
import subprocess
import tempfile
from pathlib import Path

BUNDLE_ID = "com.mantis.runner"

_LAUNCHER_C = r"""
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>

int main(int argc, char *argv[]) {
    if (chdir(MANTIS_REPO_DIR) != 0) {
        perror("chdir");
        return 1;
    }
    setenv("PYTHONPATH", MANTIS_REPO_DIR, 1);
    char *py_argv[] = {
        MANTIS_PYTHON,
        "-m",
        "mantis.runner.menubar_app",
        NULL
    };
    execv(MANTIS_PYTHON, py_argv);
    perror("execv");
    return 1;
}
"""


def _detect_codesign_identity() -> str:
    """Prefer a local Apple Development cert so macOS TCC permissions survive rebuilds."""
    try:
        out = subprocess.check_output(
            ["security", "find-identity", "-v", "-p", "codesigning"],
            text=True,
            stderr=subprocess.DEVNULL,
        )
        for line in out.splitlines():
            if "Apple Development:" in line:
                parts = line.strip().split()
                if len(parts) >= 2 and len(parts[1]) == 40:
                    return parts[1]
    except Exception:
        pass
    return "-"


def build_macos_app(
    *,
    repo_dir: Path,
    python_path: Path,
    output_app: Path,
    sign: bool = True,
    sign_identity: str | None = None,
) -> Path:
    """Compile and package `Mantis.app` pointing at this repo's `.venv`."""
    repo_abs = repo_dir.resolve()
    # IMPORTANT: Do NOT .resolve() a venv python symlink, or Python skips pyvenv.cfg!
    py_abs = Path(os.path.abspath(python_path))
    if not py_abs.exists():
        raise FileNotFoundError(f"Python executable not found: {py_abs}")

    if output_app.exists():
        shutil.rmtree(output_app)

    contents = output_app / "Contents"
    macos_dir = contents / "MacOS"
    resources_dir = contents / "Resources"
    macos_dir.mkdir(parents=True, exist_ok=True)
    resources_dir.mkdir(parents=True, exist_ok=True)

    info_plist = {
        "CFBundleName": "Mantis",
        "CFBundleDisplayName": "Mantis",
        "CFBundleIdentifier": BUNDLE_ID,
        "CFBundleVersion": "0.1.0",
        "CFBundleShortVersionString": "0.1.0",
        "CFBundlePackageType": "APPL",
        "CFBundleExecutable": "Mantis",
        "LSMinimumSystemVersion": "14.0",
        "LSUIElement": True,
        "NSHighResolutionCapable": True,
        "NSAppleEventsUsageDescription": "Mantis uses macOS accessibility to click UI elements locally.",
        "NSMicrophoneUsageDescription": "Mantis uses your microphone 100% locally for hold-to-talk voice commands.",
        "NSScreenCaptureUsageDescription": "Mantis captures your screen 100% locally to locate UI elements.",
    }
    with (contents / "Info.plist").open("wb") as f:
        plistlib.dump(info_plist, f)

    binary_path = macos_dir / "Mantis"
    with tempfile.NamedTemporaryFile(mode="w", suffix=".c", delete=False) as src:
        src.write(_LAUNCHER_C)
        src_path = Path(src.name)

    try:
        subprocess.run(
            [
                "clang",
                "-O2",
                f'-DMANTIS_REPO_DIR="{repo_abs}"',
                f'-DMANTIS_PYTHON="{py_abs}"',
                str(src_path),
                "-o",
                str(binary_path),
            ],
            check=True,
            capture_output=True,
            text=True,
        )
    finally:
        src_path.unlink(missing_ok=True)

    binary_path.chmod(0o755)

    if sign:
        ident = sign_identity or _detect_codesign_identity()
        subprocess.run(
            ["codesign", "--force", "--deep", "--sign", ident, "--identifier", BUNDLE_ID, str(output_app)],
            check=True,
            capture_output=True,
            text=True,
        )

    return output_app


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Build & install Mantis.app macOS menu bar launcher")
    p.add_argument("--repo-dir", type=Path, default=Path.cwd())
    p.add_argument("--python", type=Path, default=Path.cwd() / ".venv" / "bin" / "python")
    p.add_argument(
        "--output",
        type=Path,
        default=Path("/Applications/Mantis.app"),
        help="Destination .app bundle path (default: /Applications/Mantis.app for instant Spotlight indexing)",
    )
    p.add_argument("--no-sign", action="store_true")
    p.add_argument("--launch", action="store_true", help="Launch Mantis.app immediately after building")
    args = p.parse_args(argv)

    app_path = build_macos_app(
        repo_dir=args.repo_dir,
        python_path=args.python,
        output_app=args.output,
        sign=not args.no_sign,
    )
    print(f"Built signed macOS app bundle: {app_path}")
    if args.launch:
        subprocess.run(["open", str(app_path)], check=True)
        print("Launched Mantis.app (look for 'Mantis' in your macOS menu bar, or press Cmd+Shift+M).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
