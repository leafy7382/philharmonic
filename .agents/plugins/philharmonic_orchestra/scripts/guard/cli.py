"""CLI diagnostics and entrypoint dispatcher for Philharmonic guard."""
from __future__ import annotations

import json, os, re, sys
from typing import Any, Callable, Dict, List, Optional, cast

from guard.types import DoctorReport, GuardState, HookPayload, HookResponse, ModelAuditSummary, ModelEscalation

_ESCALATION_MODEL_RE = re.compile(r"(?:tiered-high|xhigh|(?<![a-z0-9])max(?![a-z0-9])|opus|sonnet|\bpro\b|neon|carbon|argon)", re.I)


def _audit_subagent_models(payload: HookPayload, state: GuardState) -> ModelAuditSummary:
    """Audit sibling subagent transcripts for unexpected heavy-model escalation."""
    from pathlib import Path
    subagents, art = state.get("subagents"), payload.get("artifactDirectoryPath")
    if not art or not isinstance(subagents, dict) or not subagents:
        return {"checked": 0, "escalations": []}
    try:
        resolved_art = Path(art).resolve()
    except (OSError, ValueError):
        return {"checked": 0, "escalations": []}
    brain_dir = resolved_art.parent if resolved_art.parent.name == "brain" else None
    if brain_dir is None:
        return {"checked": 0, "escalations": []}
    checked = 0
    escalations: List[ModelEscalation] = []
    for cid, meta in subagents.items():
        if not isinstance(meta, dict):
            continue
        req = str(meta.get("model") or "").strip().lower()
        tier = str(meta.get("model_tier") or "").strip().lower()
        if req not in {"flash", "flash_lite"} and tier not in {"lite", "standard"}:
            continue
        tr_path = brain_dir / str(cid) / ".system_generated" / "logs" / "transcript.jsonl"
        try:
            if not tr_path.is_file():
                continue
            with tr_path.open("rb") as fh:
                lines = fh.read(32768).decode("utf-8", errors="replace").splitlines()
        except (OSError, ValueError, UnicodeError):
            continue
        actual = None
        for line in lines:
            if not (stripped := line.strip()):
                continue
            try:
                rec = json.loads(stripped)
            except (ValueError, json.JSONDecodeError):
                continue
            if isinstance(rec, dict) and rec.get("type") == "PLANNER_RESPONSE" and isinstance(m := rec.get("model"), str) and m.strip():
                actual = m.strip()
                break
        if actual:
            checked += 1
            matched_toks = [m.group(0).lower() for m in _ESCALATION_MODEL_RE.finditer(actual)]
            req_toks = {m.group(0).lower() for m in _ESCALATION_MODEL_RE.finditer(req)}
            if matched_toks and "flash" not in actual.lower() and any(tok not in req_toks for tok in matched_toks):
                escalations.append({"cid": cid, "requested": req, "actual": actual})
    return {"checked": checked, "escalations": escalations}


def _cli_status(payload: HookPayload) -> Dict[str, Any]:
    from guard.constants import PROJECT_ROOT
    from guard.model_tiers import get_model_runtime_config
    from guard.state_store import _current_invocation_key, _get_circuit_breaker, _get_test_receipt, _load_state, _state_file_path
    state = _load_state(payload)
    inv_key = _current_invocation_key(payload, state)
    tier_map, _, inherit_policy = get_model_runtime_config()
    subagents_summary: Dict[str, Any] = {}
    for cid, meta in (state.get("subagents") or {}).items():
        if isinstance(meta, dict):
            entry: Dict[str, Any] = dict(meta)
            entry.setdefault("status", "unknown")
            if entry.get("review_lens") and "reviewLens" not in entry:
                entry["reviewLens"] = entry["review_lens"]
            subagents_summary[cid] = entry
        else:
            subagents_summary[cid] = meta
    receipt: Dict[str, Any] = dict(_get_test_receipt(state, payload))
    receipt.setdefault("mutationEpoch", receipt.get("mutation_epoch", 0))
    return {
        "projectRoot": str(PROJECT_ROOT), "stateFile": str(_state_file_path(payload)),
        "active": bool(state.get("active", False)), "planExecutePhase": bool(state.get("plan_execute_phase", False)),
        "rootConversationId": state.get("root_conversation_id"), "currentInvocation": inv_key,
        "modelTiers": tier_map, "highReasoningInherit": inherit_policy, "activeSubagents": subagents_summary,
        "pendingSpawns": state.get("pending_spawns", []), "cohorts": state.get("cohorts", {}),
        "councils": state.get("councils", {}), "swarmWorkers": state.get("swarm_workers", {}),
        "activeEvalCmd": state.get("active_eval_cmd"), "directBudget": state.get("direct_budget", {}).get(inv_key, {}),
        "testReceipt": receipt, "circuitBreaker": _get_circuit_breaker(state, payload),
        "modelAudit": _audit_subagent_models(payload, state),
    }


def _cli_toggle_active(payload: HookPayload, active: bool) -> Dict[str, Any]:
    from guard.state_store import _load_state, _save_state, _state_file_path, state_transaction
    with state_transaction(payload):
        state, state_path = _load_state(payload), _state_file_path(payload)
        state["active"], state["session_evaluated"] = active, True
        _save_state(state_path, state)
        return {"status": "activated" if active else "deactivated", "active": active, "state_path": str(state_path)}


def _cli_activate(payload: HookPayload) -> Dict[str, Any]: return _cli_toggle_active(payload, True)
def _cli_deactivate(payload: HookPayload) -> Dict[str, Any]: return _cli_toggle_active(payload, False)


def _cli_reset(payload: HookPayload) -> Dict[str, Any]:
    from guard.state_store import _default_state, _save_state, _state_file_path, state_transaction
    with state_transaction(payload):
        _save_state(payload, _default_state())
        return {"status": "reset", "stateFile": str(_state_file_path(payload))}


def _cli_doctor(payload: Optional[HookPayload] = None) -> DoctorReport:
    from guard.constants import PROJECT_ROOT
    from guard.model_tiers import get_model_runtime_config, validate_model_config
    plugin_dir = PROJECT_ROOT / ".agents" / "plugins" / "philharmonic_orchestra"
    plugin_hooks, workspace_hooks = plugin_dir / "hooks.json", PROJECT_ROOT / ".agents" / "hooks.json"
    skill_file = plugin_dir / "skills" / "philharmonic" / "SKILL.md"
    issues: List[str] = []
    if workspace_hooks.exists():
        try:
            if json.loads(workspace_hooks.read_text(encoding="utf-8")).get("philharmonic_orchestra-guard", {}).get("enabled", True) is not False:
                issues.append("Duplicate .agents/hooks.json is enabled alongside plugin hooks.json.")
        except (OSError, json.JSONDecodeError):
            issues.append("Unreadable .agents/hooks.json.")
    if not skill_file.exists():
        issues.append("Missing .agents/plugins/philharmonic_orchestra/skills/philharmonic/SKILL.md.")
    else:
        try:
            if "name: philharmonic" not in skill_file.read_text(encoding="utf-8"):
                issues.append("Skill SKILL.md does not contain 'name: philharmonic'.")
        except OSError:
            issues.append("Unable to read SKILL.md.")
    issues.extend(validate_model_config())
    if payload:
        try:
            from guard.state_store import _load_state
            for esc in _audit_subagent_models(payload, _load_state(payload))["escalations"]:
                issues.append(f"Model escalation detected for subagent '{esc['cid']}': requested '{esc['requested']}', observed '{esc['actual']}'.")
        except (OSError, ValueError, json.JSONDecodeError):
            pass
    tier_map, _, inherit_policy = get_model_runtime_config()
    return {
        "healthy": not issues and plugin_hooks.exists() and skill_file.exists(),
        "pluginHooksPresent": plugin_hooks.exists(),
        "modelTiers": tier_map,
        "highReasoningInherit": inherit_policy,
        "issues": issues,
    }


CLI_MODES = {"status", "reset", "activate", "deactivate"}
_CLI_HANDLERS: Dict[str, Callable[[HookPayload], Dict[str, Any]]] = {"status": _cli_status, "reset": _cli_reset, "activate": _cli_activate, "deactivate": _cli_deactivate}


def _dispatch_hook(mode: str, payload: HookPayload) -> HookResponse:
    if mode == "pre-invocation":
        from guard.identity import handle_pre_invocation
        return handle_pre_invocation(payload)
    if mode == "post-tool":
        from guard.verification import handle_post_tool
        return handle_post_tool(payload)
    if mode == "stop":
        from guard.verification import handle_stop
        return handle_stop(payload)
    from guard.policies import handle_pre_tool
    return handle_pre_tool(payload)


def _read_stdin_payload(is_cli_mode: bool) -> HookPayload:
    if sys.stdin is None: return {}
    try:
        if sys.stdin.isatty(): return {}
    except (AttributeError, OSError, ValueError): pass
    if is_cli_mode:
        try:
            import select
            fd = sys.stdin.fileno()
            if isinstance(fd, int) and fd >= 0 and os.name != "nt" and not select.select([fd], [], [], 0.05)[0]: return {}
        except (AttributeError, OSError, ValueError): pass
    try: parsed = json.load(sys.stdin)
    except (json.JSONDecodeError, OSError, ValueError): return {}
    return cast(HookPayload, parsed) if isinstance(parsed, dict) else {}


def main() -> None:
    mode = sys.argv[1] if len(sys.argv) > 1 else "pre-tool"
    if mode == "doctor":
        doc_payload = _read_stdin_payload(is_cli_mode=False)
        json.dump(_cli_doctor(doc_payload or None), sys.stdout, indent=2)
        sys.stdout.write("\n")
        return
    payload = _read_stdin_payload(is_cli_mode=(mode in CLI_MODES))
    if mode in _CLI_HANDLERS:
        json.dump(_CLI_HANDLERS[mode](payload), sys.stdout, indent=2)
        sys.stdout.write("\n")
        return
    json.dump(_dispatch_hook(mode, payload), sys.stdout)
