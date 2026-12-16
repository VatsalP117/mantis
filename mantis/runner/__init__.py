"""Local macOS everyday computer-use runner (OS Primitives + System 1 MLX + System 2 Planner)."""

from mantis.runner.ax_grounding import (
    AXMatchResult,
    LiveAXElement,
    capture_live_ax_elements,
    match_ax_element,
    resolve_live_ax_target,
)
from mantis.runner.executor import (
    MantisEverydayRunner,
    StepExecutionLog,
    TaskExecutionReport,
)
from mantis.runner.hotkey_tap import GlobalHotkeyTap, HoldToTalkStateMachine
from mantis.runner.macos_os import (
    DryRunMacOSBackend,
    LiveMacOSBackend,
    MacOSBackend,
    ScreenRegion,
    check_macos_permissions,
    norm_to_screen_pt,
    request_macos_permissions,
    save_click_overlay,
)
from mantis.runner.planner import (
    ActionPlan,
    ActionStep,
    MLXLocalPlanner,
    RulePlanner,
    parse_llm_plan_json,
)
from mantis.runner.profile import DEFAULT_PROFILE_PATH, UserProfile
from mantis.runner.safety import SafetyAssessment, assess_step_safety
from mantis.runner.voice import (
    DEFAULT_STT_MODEL,
    LocalMLXTranscriber,
    MicRecorder,
    TranscriptionResult,
    clean_transcript,
)

__all__ = [
    "AXMatchResult",
    "ActionPlan",
    "ActionStep",
    "DEFAULT_PROFILE_PATH",
    "DEFAULT_STT_MODEL",
    "DryRunMacOSBackend",
    "GlobalHotkeyTap",
    "HoldToTalkStateMachine",
    "LiveAXElement",
    "LiveMacOSBackend",
    "LocalMLXTranscriber",
    "MLXLocalPlanner",
    "MacOSBackend",
    "MantisEverydayRunner",
    "MicRecorder",
    "RulePlanner",
    "SafetyAssessment",
    "ScreenRegion",
    "StepExecutionLog",
    "TaskExecutionReport",
    "TranscriptionResult",
    "UserProfile",
    "assess_step_safety",
    "capture_live_ax_elements",
    "check_macos_permissions",
    "clean_transcript",
    "match_ax_element",
    "norm_to_screen_pt",
    "parse_llm_plan_json",
    "request_macos_permissions",
    "resolve_live_ax_target",
    "save_click_overlay",
]
