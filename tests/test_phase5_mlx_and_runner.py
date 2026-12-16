"""Phase 5 unit and integration tests: MLX pointer head, export helpers, zoom geometry, and runner."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from mantis.mlx.export import normalize_phase4_backbone_weights
from mantis.mlx.pointer_head import CrossAttentionPointerHeadMLX, local_window_soft_argmax_mlx
from mantis.mlx.runtime import (
    CoarseToFineConfig,
    MantisMLXPointer,
    PointerClickResult,
    compute_zoom_crop_box,
    map_crop_norm_to_full_norm,
)
from mantis.model.pointer_head import CrossAttentionPointerHead
from mantis.runner.executor import MantisEverydayRunner
from mantis.runner.macos_os import (
    DryRunMacOSBackend,
    ScreenRegion,
    norm_to_screen_pt,
    save_click_overlay,
)
from mantis.runner.planner import ActionStep, RulePlanner, parse_llm_plan_json
from mantis.runner.profile import UserProfile
from mantis.runner.safety import assess_step_safety


def test_mlx_pointer_head_matches_pytorch_exact_local_soft_argmax() -> None:
    """Verify production MLX pointer head matches PyTorch xy_local, xy_soft, xy_argmax, probs."""
    import mlx.core as mx

    torch.manual_seed(7)
    hidden_size, proj_dim = 64, 32
    grid_hw = (12, 20)
    n_vis = grid_hw[0] * grid_hw[1]

    pt_head = CrossAttentionPointerHead(hidden_size=hidden_size, proj_dim=proj_dim, dropout=0.0)
    pt_head.eval()

    mlx_head = CrossAttentionPointerHeadMLX(hidden_size=hidden_size, proj_dim=proj_dim)
    weights = [(k, mx.array(v.detach().cpu().numpy())) for k, v in pt_head.state_dict().items()]
    mlx_head.load_weights(weights, strict=True)
    mx.eval(mlx_head.parameters())

    vis_np = np.random.default_rng(42).standard_normal((n_vis, hidden_size)).astype(np.float32)
    qry_np = np.random.default_rng(43).standard_normal((1, hidden_size)).astype(np.float32)

    with torch.no_grad():
        pt_out = pt_head.predict_single(
            torch.from_numpy(vis_np),
            torch.from_numpy(qry_np),
            grid_hw=grid_hw,
            local_window_radius=1,
        )

    mlx_out = mlx_head(mx.array(vis_np), mx.array(qry_np), grid_hw=grid_hw, local_window_radius=1)
    mx.eval(
        mlx_out.logits,
        mlx_out.probs,
        mlx_out.xy_local,
        mlx_out.xy_soft,
        mlx_out.xy_argmax,
        mlx_out.peak_prob,
        mlx_out.window_prob,
        mlx_out.entropy,
    )

    np.testing.assert_allclose(np.array(mlx_out.logits), pt_out.logits[0].numpy(), atol=1e-4, rtol=1e-4)
    np.testing.assert_allclose(np.array(mlx_out.probs), pt_out.probs[0].numpy(), atol=1e-5)
    np.testing.assert_allclose(np.array(mlx_out.xy_local), pt_out.xy_local[0].numpy(), atol=1e-5)
    np.testing.assert_allclose(np.array(mlx_out.xy_soft), pt_out.xy_soft[0].numpy(), atol=1e-5)
    np.testing.assert_allclose(np.array(mlx_out.xy_argmax), pt_out.xy_argmax[0].numpy(), atol=1e-5)
    assert int(mlx_out.best_index.item()) == int(pt_out.best_index[0].item())
    assert 0.0 < float(mlx_out.peak_prob.item()) <= float(mlx_out.window_prob.item()) <= 1.0001
    assert float(mlx_out.entropy.item()) >= 0.0


def test_normalize_phase4_backbone_weights_is_idempotent() -> None:
    raw = {
        "language_model.embed_tokens.weight": 1,
        "language_model.layers.0.input_layernorm.weight": 2,
        "visual.patch_embed.proj.weight": 3,
        "model.language_model.norm.weight": 4,
        "vision_tower.blocks.0.norm1.weight": 5,
        "language_model.model.norm.weight": 6,
    }
    bridged = normalize_phase4_backbone_weights(raw)
    assert "model.language_model.embed_tokens.weight" in bridged
    assert "model.language_model.layers.0.input_layernorm.weight" in bridged
    assert "model.visual.patch_embed.proj.weight" in bridged
    assert "model.language_model.norm.weight" in bridged
    assert "vision_tower.blocks.0.norm1.weight" in bridged
    assert "language_model.model.norm.weight" in bridged
    assert normalize_phase4_backbone_weights(bridged) == bridged


def test_coarse_to_fine_crop_geometry_and_roundtrip() -> None:
    # Center crop on 1440x900
    box = compute_zoom_crop_box(1440, 900, (0.5, 0.5), crop_size_px=384, min_fraction=0.30)
    x1, y1, x2, y2 = box
    assert 0 <= x1 < x2 <= 1440
    assert 0 <= y1 < y2 <= 900
    assert abs((x1 + x2) / 2 - 720) <= 2
    assert abs((y1 + y2) / 2 - 450) <= 2

    # Mapping center of crop back returns (0.5, 0.5)
    fx, fy = map_crop_norm_to_full_norm((0.5, 0.5), box, (1440, 900))
    assert abs(fx - 0.5) < 1e-2
    assert abs(fy - 0.5) < 1e-2

    # Edge clamping near top-left corner (0.01, 0.02)
    corner_box = compute_zoom_crop_box(1440, 900, (0.01, 0.02), crop_size_px=384)
    assert corner_box[0] == 0 and corner_box[1] == 0
    assert corner_box[2] <= 1440 and corner_box[3] <= 900

    # Mapping (0.0, 0.0) in corner crop maps to (0.0, 0.0) in full image
    assert map_crop_norm_to_full_norm((0.0, 0.0), corner_box, (1440, 900)) == (0.0, 0.0)


def test_norm_to_screen_pt_handles_window_offset_and_retina() -> None:
    region = ScreenRegion(
        origin_x_pt=120.0,
        origin_y_pt=45.0,
        width_pt=1000.0,
        height_pt=600.0,
        scale_factor=2.0,
        app_name="Slack",
    )
    assert norm_to_screen_pt(0.0, 0.0, region) == (120.0, 45.0)
    assert norm_to_screen_pt(0.5, 0.25, region) == (620.0, 195.0)
    assert norm_to_screen_pt(1.2, -0.1, region) == (1120.0, 45.0)


def test_save_click_overlay_creates_valid_image(tmp_path: Path) -> None:
    img = Image.new("RGB", (640, 384), color=(235, 240, 245))
    out = save_click_overlay(
        img, 0.75, 0.30, tmp_path / "overlay.png", label="Export CSV | 240ms", crop_box_px=(300, 50, 600, 250)
    )
    assert out.is_file()
    with Image.open(out) as loaded:
        assert loaded.size == (640, 384)


def test_user_profile_resolution_masking_and_persistence(tmp_path: Path) -> None:
    prof = UserProfile(
        full_name="Vatsal Patel",
        email="vatsal@example.com",
        phone="415-555-0199",
        github="https://github.com/vatsal",
    )
    assert prof.first_name == "Vatsal"
    assert prof.last_name == "Patel"
    assert prof.resolve_field_value("Work Email Address") == ("email", "vatsal@example.com")
    assert prof.resolve_field_value("GitHub Profile URL") == ("github", "https://github.com/vatsal")
    assert prof.resolve_field_value("First Name") == ("first_name", "Vatsal")

    masked = prof.mask_text("Typed vatsal@example.com and 415-555-0199")
    assert "vatsal@example.com" not in masked
    assert "415-555-0199" not in masked
    assert "<PROFILE:email>" in masked

    path = prof.save(tmp_path / "profile.json")
    reloaded = UserProfile.load(path)
    assert reloaded.full_name == "Vatsal Patel"
    assert reloaded.email == "vatsal@example.com"


def test_safety_guardrails_block_sensitive_apps_and_gate_destructive_actions() -> None:
    benign = ActionStep(kind="click", target="Export CSV button")
    res_ok = assess_step_safety(benign, frontmost_app="Google Chrome")
    assert res_ok.allowed and not res_ok.requires_confirmation

    # Sensitive app blocked by default
    res_block = assess_step_safety(benign, frontmost_app="1Password")
    assert not res_block.allowed

    # Override allows but requires explicit confirmation
    res_override = assess_step_safety(benign, frontmost_app="1Password", allow_sensitive_apps=True)
    assert res_override.allowed and res_override.requires_confirmation

    # Destructive click target requires confirmation
    for target in ("Click Send Email", "Submit Application", "Delete Repository", "Confirm Payment"):
        res_dest = assess_step_safety(ActionStep(kind="click", target=target), frontmost_app="Google Chrome")
        assert res_dest.allowed and res_dest.requires_confirmation, f"Failed to flag {target}"

    # Destructive hotkey requires confirmation
    res_hk = assess_step_safety(ActionStep(kind="hotkey", keys=("cmd", "enter")), frontmost_app="Slack")
    assert res_hk.allowed and res_hk.requires_confirmation


def test_rule_planner_covers_all_four_goal_task_buckets() -> None:
    planner = RulePlanner()
    prof = UserProfile(full_name="Vatsal Patel", email="vatsal@example.com")

    # Bucket 1: instant click-anything
    p1 = planner.plan("mute Slack")
    assert len(p1.steps) == 1 and p1.steps[0].kind == "click"

    # Bucket 2a: Slack quick switcher
    p2a = planner.plan("open Slack and open Harsh's latest message")
    assert p2a.steps[0].kind == "open_app" and p2a.steps[0].app == "Slack"
    assert any(s.kind == "hotkey" and s.keys == ("cmd", "k") for s in p2a.steps)
    assert any(s.kind == "type" and s.text == "Harsh" for s in p2a.steps)

    # Bucket 2b: Create new Google Sheet
    p2b = planner.plan("create a new empty Google Sheet")
    assert any(s.kind == "type" and s.text == "https://sheets.new" for s in p2b.steps)

    # Bucket 2c: System Settings toggle
    p2c = planner.plan("open System Settings and turn off Bluetooth")
    assert p2c.steps[0].app == "System Settings"
    assert sum(1 for s in p2c.steps if s.kind == "click") == 2

    # Bucket 3: Private form filling (must end with confirm, never auto-submit)
    p3 = planner.plan("fill this form with my profile", profile=prof)
    fill_steps = [s for s in p3.steps if s.kind == "fill_field"]
    assert len(fill_steps) == 2
    assert p3.steps[-1].kind == "confirm"

    # Bucket 4: Multi-clause web micro-action
    p4 = planner.plan("star this repo and copy the clone URL")
    assert sum(1 for s in p4.steps if s.kind == "click") == 2

    # Wispr Flow trailing punctuation & arbitrary macOS apps
    p_finder = planner.plan("open Finder.")
    assert len(p_finder.steps) == 1 and p_finder.steps[0].kind == "open_app" and p_finder.steps[0].app == "Finder"
    p_maps = planner.plan("open Maps app.")
    assert len(p_maps.steps) == 1 and p_maps.steps[0].kind == "open_app" and p_maps.steps[0].app == "Maps"
    p_calc = planner.plan("open the Calculator app!")
    assert len(p_calc.steps) == 1 and p_calc.steps[0].kind == "open_app" and p_calc.steps[0].app == "Calculator"


def test_parse_llm_plan_json_handles_fenced_and_raw_output() -> None:
    raw = """Here is the plan:
```json
{
  "steps": [
    {"kind": "open_app", "app": "Finder"},
    {"kind": "click", "target": "Downloads sidebar item"},
    {"kind": "confirm", "reason": "Confirm before deleting file"}
  ]
}
```"""
    plan = parse_llm_plan_json(raw, intent="open Finder and delete file", planning_ms=125.0)
    assert plan.planner_backend == "mlx_local"
    assert len(plan.steps) == 3
    assert plan.steps[0].app == "Finder"
    assert plan.steps[2].kind == "confirm"


class _StubPointer:
    def predict(
        self,
        image: Image.Image,
        instruction: str,
        *,
        coord_mode: str = "local",
        local_window_radius: int | None = None,
        coarse_to_fine: CoarseToFineConfig | str | None = None,
    ) -> PointerClickResult:
        return PointerClickResult(
            x_norm=0.4,
            y_norm=0.6,
            x_px=round(0.4 * image.width, 2),
            y_px=round(0.6 * image.height, 2),
            image_size=image.size,
            coord_mode="local",
            peak_prob=0.72,
            window_prob=0.91,
            entropy=0.85,
            num_visual_tokens=240,
            visual_grid=(12, 20),
            timings_ms={"total_ms": 220.0},
        )


def test_everyday_runner_form_fill_and_safety_denial(tmp_path: Path) -> None:
    prof = UserProfile(full_name="Vatsal Patel", email="vatsal@example.com")
    backend = DryRunMacOSBackend(
        static_image=Image.new("RGB", (640, 384), color=(250, 250, 250)),
        frontmost_app="Google Chrome",
    )
    runner = MantisEverydayRunner(pointer=_StubPointer(), profile=prof, os_backend=backend)

    # Dry-run form fill succeeds and redacts PII in step details
    rep = runner.run_task(
        "fill this form with my profile",
        dry_run=True,
        overlay_dir=tmp_path / "overlays",
    )
    assert rep.succeeded
    assert any("vatsal@example.com" not in s.detail and "<PROFILE:email>" in s.detail for s in rep.steps)
    assert (tmp_path / "overlays" / "step_00_fill_field.png").is_file()

    # Destructive action halts when confirmation callback returns False
    rep_denied = runner.click_anything(
        "Click Send Message button",
        dry_run=False,
        confirm_fn=lambda step, reasons: False,
    )
    assert not rep_denied.succeeded
    assert rep_denied.steps[0].status == "denied"

    # Sensitive app halts execution immediately
    backend_1p = DryRunMacOSBackend(frontmost_app="1Password")
    runner_1p = MantisEverydayRunner(pointer=_StubPointer(), os_backend=backend_1p)
    rep_blocked = runner_1p.click_anything("Copy password", dry_run=True)
    assert not rep_blocked.succeeded
    assert rep_blocked.steps[0].status == "blocked"


def test_exported_4bit_mlx_bundle_smoke() -> None:
    """Integration smoke test against the locally exported 4-bit MLX bundle if present."""
    bundle_dir = Path("artifacts/phase5/mantis-qwen3.5-0.8b-4bit")
    if not (bundle_dir / "mantis_export_manifest.json").is_file():
        pytest.skip("Exported Phase 5 MLX bundle not present locally")

    engine = MantisMLXPointer(bundle_dir)
    img = Image.new("RGB", (640, 384), color=(240, 240, 240))
    res = engine.predict(img, "Click Export CSV button", coarse_to_fine="off")
    assert 0.0 <= res.x_norm <= 1.0
    assert 0.0 <= res.y_norm <= 1.0
    assert res.num_visual_tokens == 240
    assert engine.weights_active_gb < 1.5


def test_build_macos_app_bundle_creates_signed_executable(tmp_path: Path) -> None:
    import plistlib
    import sys

    from scripts.build_macos_app import BUNDLE_ID, build_macos_app

    app_path = build_macos_app(
        repo_dir=Path.cwd(),
        python_path=Path(sys.executable),
        output_app=tmp_path / "Mantis.app",
        sign=True,
    )
    assert (app_path / "Contents" / "MacOS" / "Mantis").is_file()
    plist = plistlib.loads((app_path / "Contents" / "Info.plist").read_bytes())
    assert plist["CFBundleIdentifier"] == BUNDLE_ID
    assert plist["CFBundleExecutable"] == "Mantis"
    assert plist["LSUIElement"] is True
    assert "NSMicrophoneUsageDescription" in plist


def test_hold_to_talk_state_machine_press_release_and_cancel() -> None:
    from mantis.runner.hotkey_tap import (
        FLAG_ALT,
        FLAG_CMD,
        FLAG_SHIFT,
        KEYCODE_LEFT_OPTION,
        KEYCODE_M,
        KEYCODE_RIGHT_OPTION,
        HoldToTalkStateMachine,
    )

    sm = HoldToTalkStateMachine()

    # Left Option must not trigger voice
    assert sm.on_flags_changed(KEYCODE_LEFT_OPTION, FLAG_ALT) is None
    assert sm.state == "idle"

    # Normal hold-and-release Right Option
    assert sm.on_flags_changed(KEYCODE_RIGHT_OPTION, FLAG_ALT) == "start"
    assert sm.state == "recording"
    assert sm.on_flags_changed(KEYCODE_RIGHT_OPTION, 0) == "stop"
    assert sm.state == "idle"

    # Pressing a regular key while holding Right Option cancels cleanly
    assert sm.on_flags_changed(KEYCODE_RIGHT_OPTION, FLAG_ALT) == "start"
    assert sm.on_key_down(0, FLAG_ALT) == "cancel"
    assert sm.state == "cancelled"
    assert sm.on_flags_changed(KEYCODE_RIGHT_OPTION, 0) is None
    assert sm.state == "idle"

    # Cmd+Shift+M opens silent text bar
    assert sm.on_key_down(KEYCODE_M, FLAG_CMD | FLAG_SHIFT) == "text_bar"


def test_clean_transcript_filters_whisper_silence_hallucinations() -> None:
    from mantis.runner.voice import clean_transcript, compute_audio_rms

    assert clean_transcript("Thank you.") == ""
    assert clean_transcript("[BLANK_AUDIO]") == ""
    assert clean_transcript("   (music)  ") == ""
    assert clean_transcript("Open Maps.") == "Open Maps."
    assert clean_transcript("Close this tab.") == "Close this tab."
    assert compute_audio_rms(np.zeros((1600,), dtype=np.float32)) == 0.0


def test_rule_planner_browser_and_os_voice_shortcuts() -> None:
    planner = RulePlanner()

    assert planner.plan("Close this tab.").steps[0].keys == ("cmd", "w")
    assert planner.plan("Please open a new tab.").steps[0].keys == ("cmd", "t")
    assert planner.plan("Hey Mantis, refresh this page!").steps[0].keys == ("cmd", "r")
    assert planner.plan("go back").steps[0].keys == ("cmd", "[")
    assert planner.plan("next tab").steps[0].keys == ("ctrl", "tab")
    assert planner.plan("reopen closed tab").steps[0].keys == ("cmd", "shift", "t")
    assert planner.plan("undo").steps[0].keys == ("cmd", "z")

    p_url = planner.plan("go to github.com")
    assert any(s.kind == "type" and s.text == "https://github.com" for s in p_url.steps)

    p_google = planner.plan("google apple silicon mlx")
    assert p_google.steps[0].keys == ("cmd", "t")
    assert any(s.kind == "type" and s.text == "apple silicon mlx" for s in p_google.steps)

    p_combo = planner.plan("open Chrome and close this tab")
    assert p_combo.steps[0].kind == "open_app" and p_combo.steps[0].app == "Google Chrome"
    assert p_combo.steps[-1].kind == "hotkey" and p_combo.steps[-1].keys == ("cmd", "w")

    # Quit app must be safety-gated with confirm
    p_quit = planner.plan("quit this app")
    assert p_quit.steps[0].kind == "confirm"
    assert p_quit.steps[1].keys == ("cmd", "q")

    # "type <text> in/into <target>" -> click target + wait + type text
    p_type_in = planner.plan("type john in the searchbar")
    assert p_type_in.steps[0].kind == "click" and p_type_in.steps[0].target == "searchbar"
    assert p_type_in.steps[-1].kind == "type" and p_type_in.steps[-1].text == "john"


def test_end_to_end_local_voice_to_action_pipeline(tmp_path: Path) -> None:
    """E2E test: synthesized speech -> local MLX Whisper -> RulePlanner -> DryRun runner."""
    import shutil
    import subprocess
    from scipy.io import wavfile

    from mantis.runner.voice import LocalMLXTranscriber

    if shutil.which("say") is None or shutil.which("ffmpeg") is None:
        pytest.skip("macOS say/ffmpeg not available")

    try:
        stt = LocalMLXTranscriber()
    except Exception as exc:
        pytest.skip(f"Local MLX STT model unavailable: {exc}")

    stt.warmup()
    backend = DryRunMacOSBackend(frontmost_app="Google Chrome")
    runner = MantisEverydayRunner(pointer=_StubPointer(), os_backend=backend)

    for phrase, expected_kind in (("close this tab", "hotkey"), ("open Maps", "open_app")):
        aiff = tmp_path / f"{expected_kind}.aiff"
        wav = tmp_path / f"{expected_kind}.wav"
        subprocess.run(["say", "-v", "Samantha", "-o", str(aiff), phrase], check=True)
        subprocess.run(
            ["ffmpeg", "-y", "-i", str(aiff), "-ar", "16000", "-ac", "1", str(wav)],
            check=True,
            capture_output=True,
        )
        _, raw = wavfile.read(wav)
        audio = raw.astype(np.float32) / 32768.0
        tr = stt.transcribe(audio)
        assert tr.text, f"Empty transcript for {phrase!r}"
        assert tr.latency_ms < 500.0
        rep = runner.run_task(tr.text, dry_run=True)
        assert rep.succeeded
        assert rep.steps[0].kind == expected_kind


