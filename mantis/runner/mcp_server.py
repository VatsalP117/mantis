"""Local-only Model Context Protocol (MCP) server for Mantis (`mantis --mcp`).

Exposes two tight, strictly local tools over JSON-RPC 2.0 (stdio or private `AF_UNIX`
domain socket with `0o600` permissions — NEVER binds a TCP/IP network port):
- `look`: Read-only observation of the frontmost macOS app + serialized compact AX tree
  (automatically redacts element values/labels when a sensitive app or password prompt is active).
- `act`: Executes a natural-language UI intent via `MantisEverydayRunner` with strict
  hard-blocklists (sensitive apps, macOS security/password prompts, terminals, System Settings)
  and mandatory human approval (`confirm_fn`) before live actions.
"""

from __future__ import annotations

import json
import os
import socket
import sys
from pathlib import Path
from typing import Any, Callable, Sequence, TextIO

from mantis.runner.ax_grounding import LiveAXElement, LiveAXMenuItem, get_focused_ax_signature, get_live_ax_cache
from mantis.runner.ax_serializer import serialize_screen_prefix
from mantis.runner.executor import MantisEverydayRunner
from mantis.runner.planner import ActionStep
from mantis.runner.safety import (
    is_mcp_blocked_app,
    is_system_security_prompt,
)

MCP_PROTOCOL_VERSION = "2024-11-05"
SERVER_NAME = "mantis"
SERVER_VERSION = "0.11.0"

LookFn = Callable[[bool], tuple[list[LiveAXElement], str | None, str | None, list[LiveAXMenuItem]]]
MCPConfirmFn = Callable[[str, str | None, str], bool]


def _default_look_fn(
    include_menus: bool = False,
) -> tuple[list[LiveAXElement], str | None, str | None, list[LiveAXMenuItem]]:
    cache = get_live_ax_cache()
    elements, app_name, _, _ = cache.get_elements()
    bundle_id: str | None = None
    try:
        import AppKit  # type: ignore[import-not-found]

        front = AppKit.NSWorkspace.sharedWorkspace().frontmostApplication()
        if front is not None:
            bundle_id = str(front.bundleIdentifier() or "") or None
            if not app_name:
                app_name = str(front.localizedName() or "") or None
    except Exception:
        pass
    menus: list[LiveAXMenuItem] = []
    if include_menus:
        menus, _, _, _ = cache.get_menu_items()
    return elements, app_name, bundle_id, menus


def _default_focused_role() -> str | None:
    sig = get_focused_ax_signature()
    if sig is None:
        return None
    return str(sig[0]) if sig else None


def _default_macos_mcp_confirm(intent: str, app_name: str | None, mode: str) -> bool:
    """Prompt human approval via native macOS alert (falls back to default-deny if headless)."""
    try:
        import AppKit  # type: ignore[import-not-found]

        alert = AppKit.NSAlert.alloc().init()
        alert.setMessageText_("Mantis MCP — Approve Agent Action?")
        alert.setInformativeText_(
            f"An external local MCP client wants Mantis to run:\n\n"
            f"  Intent: {intent}\n"
            f"  Frontmost App: {app_name or 'Unknown'}\n"
            f"  Mode: {mode}\n\n"
            f"Approve this action?"
        )
        alert.addButtonWithTitle_("Allow Once")
        alert.addButtonWithTitle_("Deny")
        AppKit.NSApp.activateIgnoringOtherApps_(True)
        resp = alert.runModal()
        return bool(resp == AppKit.NSAlertFirstButtonReturn)
    except Exception:
        return False


class MantisMCPServer:
    """Pure-Python JSON-RPC 2.0 MCP server for Mantis (`look` and `act`)."""

    def __init__(
        self,
        *,
        runner: MantisEverydayRunner | None = None,
        look_fn: LookFn | None = None,
        focused_role_fn: Callable[[], str | None] | None = None,
        approval_fn: MCPConfirmFn | None = None,
        live_enabled: bool = False,
        allow_blocked_apps: bool = False,
    ) -> None:
        self.runner = runner
        self.look_fn: LookFn = look_fn or _default_look_fn
        self.focused_role_fn: Callable[[], str | None] = focused_role_fn or _default_focused_role
        self.approval_fn: MCPConfirmFn | None = approval_fn
        self.live_enabled = bool(live_enabled)
        self.allow_blocked_apps = bool(allow_blocked_apps)

    @staticmethod
    def tool_definitions() -> list[dict[str, Any]]:
        return [
            {
                "name": "look",
                "description": (
                    "Inspect the frontmost macOS window via Mantis's Accessibility tree without "
                    "taking any action. Sensitive apps and password prompts are automatically redacted."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "include_menus": {
                            "type": "boolean",
                            "description": "Include frontmost app AXMenuBar items.",
                            "default": False,
                        },
                        "max_elements": {
                            "type": "integer",
                            "description": "Maximum number of interactive elements to include (1-51).",
                            "default": 51,
                            "minimum": 1,
                            "maximum": 51,
                        },
                    },
                    "additionalProperties": False,
                },
            },
            {
                "name": "act",
                "description": (
                    "Execute a natural-language macOS UI command via Mantis (AX + OCR + MLX pointer). "
                    "Sensitive apps, terminals, System Settings, and password prompts are blocked, and "
                    "live execution requires explicit human approval."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "intent": {
                            "type": "string",
                            "description": "Natural-language command, e.g. 'click Forward' or 'search for pizza ovens'.",
                        },
                        "mode": {
                            "type": "string",
                            "enum": ["preview", "execute"],
                            "description": "'preview' runs dry-run/reticle only; 'execute' requires human approval.",
                            "default": "execute",
                        },
                        "max_steps": {
                            "type": "integer",
                            "description": "Upper cap on closed-loop steps (1-6).",
                            "default": 4,
                            "minimum": 1,
                            "maximum": 6,
                        },
                    },
                    "required": ["intent"],
                    "additionalProperties": False,
                },
            },
        ]

    def _tool_look(self, args: dict[str, Any]) -> tuple[dict[str, Any], bool]:
        include_menus = bool(args.get("include_menus", False))
        max_elements = max(1, min(51, int(args.get("max_elements", 51))))
        elements, app_name, bundle_id, menus = self.look_fn(include_menus)
        focused_role = self.focused_role_fn()
        sec_prompt = is_system_security_prompt(app_name, bundle_id=bundle_id, focused_role=focused_role)
        blocked_app = is_mcp_blocked_app(app_name, bundle_id=bundle_id)

        if sec_prompt or (blocked_app and not self.allow_blocked_apps):
            return (
                {
                    "app_name": app_name or "Unknown",
                    "bundle_id": bundle_id,
                    "redacted": True,
                    "security_prompt_active": sec_prompt,
                    "restricted_app": blocked_app,
                    "reason": "Screen contents redacted by Mantis MCP safety policy.",
                    "elements": [],
                },
                False,
            )

        screen = serialize_screen_prefix(app_name or "macOS App", elements, max_elements=max_elements)
        payload: dict[str, Any] = {
            "app_name": screen.app_name,
            "bundle_id": bundle_id,
            "redacted": False,
            "security_prompt_active": False,
            "restricted_app": False,
            "screen_hash": screen.screen_hash,
            "element_count": len(screen.elements),
            "screen_text": screen.prefix_text,
            "elements": [
                {
                    "id": el.element_id,
                    "role": el.role,
                    "label": el.label,
                    "value": el.value,
                    "frame_pt": list(el.frame_pt) if el.frame_pt else None,
                }
                for el in screen.elements
            ],
        }
        if include_menus:
            payload["menu_items"] = [
                {"title": m.title, "path": list(m.path), "enabled": m.enabled}
                for m in menus[:80]
            ]
        return payload, False

    def _tool_act(self, args: dict[str, Any]) -> tuple[dict[str, Any], bool]:
        intent = str(args.get("intent", "")).strip()
        if not intent:
            return {"error": "Missing required non-empty 'intent' argument."}, True

        mode = str(args.get("mode", "execute")).strip().lower()
        if mode not in ("preview", "execute"):
            return {"error": f"Invalid mode {mode!r}; expected 'preview' or 'execute'."}, True

        _, app_name, bundle_id, _ = self.look_fn(False)
        focused_role = self.focused_role_fn()

        if is_system_security_prompt(app_name, bundle_id=bundle_id, focused_role=focused_role):
            return (
                {
                    "succeeded": False,
                    "status": "blocked",
                    "app_name": app_name,
                    "reason": "Blocked: macOS password/security prompt or AXSecureTextField is active.",
                },
                True,
            )

        if not self.allow_blocked_apps and is_mcp_blocked_app(app_name, bundle_id=bundle_id):
            return (
                {
                    "succeeded": False,
                    "status": "blocked",
                    "app_name": app_name,
                    "reason": (
                        f"Blocked: '{app_name or bundle_id}' is on Mantis's MCP hard-blocklist "
                        "(sensitive apps, terminals, and System Settings)."
                    ),
                },
                True,
            )

        if self.runner is None:
            return {"error": "Mantis runner is not initialized for MCP execution."}, True

        wants_live = (mode == "execute") and self.live_enabled
        if wants_live:
            approver = self.approval_fn
            if approver is None or not approver(intent, app_name, mode):
                return (
                    {
                        "succeeded": False,
                        "status": "denied",
                        "app_name": app_name,
                        "reason": "Human approval denied or unavailable for live MCP action.",
                    },
                    True,
                )

        # Even inside an approved live task, destructive steps still trigger explicit step confirmation
        def _step_confirm(step: ActionStep, reasons: Sequence[str]) -> bool:
            if not wants_live:
                return True
            if self.approval_fn is None:
                return False
            summary = f"{intent} -> {step.kind} ({'; '.join(reasons)})"
            return bool(self.approval_fn(summary, app_name, "confirm_destructive"))

        dry_run = not wants_live
        report = self.runner.run_task(
            intent,
            dry_run=dry_run,
            confirm_fn=_step_confirm if wants_live else None,
            mcp_mode=True,
            allow_mcp_blocked_apps=self.allow_blocked_apps,
            bundle_id=bundle_id,
        )
        answer_steps = [s.detail for s in report.steps if s.kind == "answer"]
        payload: dict[str, Any] = {
            "succeeded": report.succeeded,
            "mode": "execute" if wants_live else "preview",
            "app_name": app_name,
            "planner_backend": report.planner_backend,
            "total_ms": report.total_ms,
            "steps": [
                {
                    "index": s.index,
                    "kind": s.kind,
                    "status": s.status,
                    "detail": s.detail,
                    "grounding_source": s.grounding_source,
                    "click_xy_pt": list(s.click_xy_pt) if s.click_xy_pt else None,
                    "confidence": s.confidence,
                    "duration_ms": s.duration_ms,
                }
                for s in report.steps
            ],
        }
        if answer_steps:
            payload["answer"] = answer_steps[-1]
        return payload, (not report.succeeded)

    def handle_message(self, msg: dict[str, Any]) -> dict[str, Any] | None:
        """Process one JSON-RPC 2.0 request object; returns response dict or None for notifications."""
        if not isinstance(msg, dict):
            return {
                "jsonrpc": "2.0",
                "id": None,
                "error": {"code": -32600, "message": "Invalid Request"},
            }
        req_id = msg.get("id")
        method = str(msg.get("method", ""))
        params = msg.get("params") or {}

        # Notifications have no `id` and expect no reply
        if method.startswith("notifications/"):
            return None

        if method == "initialize":
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "protocolVersion": MCP_PROTOCOL_VERSION,
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": SERVER_NAME, "version": SERVER_VERSION},
                },
            }

        if method == "ping":
            return {"jsonrpc": "2.0", "id": req_id, "result": {}}

        if method == "tools/list":
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {"tools": self.tool_definitions()},
            }

        if method == "tools/call":
            tool_name = str(params.get("name", ""))
            tool_args = params.get("arguments") or {}
            if not isinstance(tool_args, dict):
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32602, "message": "Tool arguments must be a JSON object."},
                }
            if tool_name == "look":
                data, is_err = self._tool_look(tool_args)
            elif tool_name == "act":
                data, is_err = self._tool_act(tool_args)
            else:
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32601, "message": f"Unknown tool: {tool_name!r}"},
                }
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [{"type": "text", "text": json.dumps(data, ensure_ascii=False)}],
                    "structuredContent": data,
                    "isError": is_err,
                },
            }

        if req_id is None:
            return None
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": -32601, "message": f"Method not found: {method!r}"},
        }

    def serve_streams(self, inp: TextIO, out: TextIO) -> int:
        """Serve newline-delimited JSON-RPC 2.0 messages over stdio (or socket file streams)."""
        for raw_line in inp:
            line = raw_line.strip()
            if not line:
                continue
            try:
                msg = json.loads(line)
            except json.JSONDecodeError as exc:
                resp = {
                    "jsonrpc": "2.0",
                    "id": None,
                    "error": {"code": -32700, "message": f"Parse error: {exc}"},
                }
                out.write(json.dumps(resp, ensure_ascii=False) + "\n")
                out.flush()
                continue

            resp = self.handle_message(msg)
            if resp is not None:
                out.write(json.dumps(resp, ensure_ascii=False) + "\n")
                out.flush()
        return 0

    def serve_stdio(self) -> int:
        return self.serve_streams(sys.stdin, sys.stdout)

    def serve_unix_socket(
        self,
        socket_path: str | Path,
        *,
        max_connections: int | None = None,
    ) -> int:
        """Serve newline-delimited JSON-RPC 2.0 over a local-only AF_UNIX socket (0o600)."""
        path = Path(socket_path)
        if len(str(path).encode("utf-8")) >= 100:
            raise ValueError(
                f"Unix socket path too long ({len(str(path))} bytes; macOS AF_UNIX limit is 103 bytes): {path}"
            )
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            path.unlink()

        srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            srv.bind(str(path))
            os.chmod(path, 0o600)
            srv.listen(4)
            handled = 0
            while max_connections is None or handled < max_connections:
                conn, _ = srv.accept()
                handled += 1
                with conn:
                    rfile = conn.makefile("r", encoding="utf-8")
                    wfile = conn.makefile("w", encoding="utf-8")
                    try:
                        self.serve_streams(rfile, wfile)
                    finally:
                        rfile.close()
                        wfile.close()
        finally:
            srv.close()
            path.unlink(missing_ok=True)
        return 0
