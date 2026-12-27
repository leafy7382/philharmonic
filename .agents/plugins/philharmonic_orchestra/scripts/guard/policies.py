"""Tool-call policies, direct execution fast-path budget, and pre-tool validation."""
from __future__ import annotations

import os, re
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from guard.types import CircuitBreakerState, GuardState, HookPayload, HookResponse, SubagentRecord, TestReceipt

from guard.constants import DIR_LIST_TOOLS, MAX_REPLAN_ATTEMPTS, MUTATION_TOOLS, PROJECT_ROOT, REPLAN_HEADER_RE, SEARCH_TOOLS
from guard.identity import (
    _allowed_roots, _bind_root_session_if_unset, _brain_dir_from_artifact, _command_stays_in_workspace,
    _get_subagent_type, _is_known_subagent, _is_root_orchestrator, _is_scratch_only_subagent,
    _is_strict_readonly_subagent, _is_within_allowed_roots, _load_active_session_state,
    _preclaim_subagent_meta,
)
from guard.state_store import _get_circuit_breaker, _get_test_receipt, _save_state, state_transaction

_GUARD_MOD_RE = re.compile(r"\b(?:guard|orchestrator_guard|state_store|identity|policies|verification|constants|model_tiers|cli)\b")
_GUARD_IMPORT_RE = re.compile(
    r"(?:\borchestrator_guard\b"
    r"|\b(?:from\s+[A-Za-z0-9_.]*\b(?:guard|orchestrator_guard|state_store|identity|policies|verification|constants|model_tiers|cli)\b"
    r"|import\s+(?:\\\r?\n|[^;\n])*\b(?:guard|orchestrator_guard|state_store|identity|policies|verification|constants|model_tiers|cli)\b)"
    r"|(?:^|\s)-[A-Za-z]*m\s*(?:guard|orchestrator_guard|state_store|model_tiers|cli)\b)"
)
_AGENTS_STATE_REF_RE = re.compile(r"(?:^|[\s'\"/(=])\.agents(?:/+(?:\.state|\*|\.\S*|(?=$|[\s'\";)|&]))|(?=$|[\s'\";)|&]))")
_PLUGIN_MARKERS = ("hooks.json", "philharmonic_orchestra", ".agents/plugins", ".agents/hooks.json")


def _exact_impl_plugin_file_allowed(guard_target: str, payload: HookPayload, state: GuardState) -> bool:
    """Return True if an implementer subagent has an exact non-glob ALLOWED_FILES entry for guard_target."""
    from guard.path_guards import _get_subagent_allowed_files, _matches_exact_non_glob_allowed_file

    if _is_root_orchestrator(payload, state) or (_get_subagent_type(payload, state) or "").strip().lower() != "implementer":
        return False
    impl_allowed = _get_subagent_allowed_files(payload, state)
    return bool(impl_allowed and _matches_exact_non_glob_allowed_file(guard_target, "", impl_allowed, payload.get("workspacePaths"), allow_dir=False))


def _exact_impl_plugin_cache_rm_allowed(
    cmd: str, parsed: Any, cwd: str, wts: List[str], has_unv: bool, payload: HookPayload, state: GuardState,
) -> bool:
    """Return True iff an implementer runs pure `rm` on exact-ALLOWED_FILES plugin cache dirs."""
    from guard.path_guards import _get_subagent_allowed_files, _is_safe_plugin_cache_rm_target, _matches_exact_non_glob_allowed_file
    from guard.shell_tokens import _is_verified_pure_rm

    if _is_root_orchestrator(payload, state) or (_get_subagent_type(payload, state) or "").strip().lower() != "implementer":
        return False
    impl_allowed = _get_subagent_allowed_files(payload, state)
    if not impl_allowed or not _is_verified_pure_rm(parsed, wts, has_unv):
        return False
    cmd_norm, cmd_lower = cmd.replace("\\", "/"), cmd.lower()
    if "orchestrator_state" in cmd_lower or ".agents/.state" in cmd_norm or "/brain/" in cmd_norm:
        return False
    ws_paths = payload.get("workspacePaths")
    return all(
        _is_safe_plugin_cache_rm_target(wt, cwd, payload)
        and _matches_exact_non_glob_allowed_file(wt, cwd, impl_allowed, ws_paths, allow_dir=True)
        for wt in wts
    )


def _is_root_safe_git_stage_commit_chain(
    cmd: str, cleaned: str, sub_cmds: List[str], cwd: str, payload: HookPayload, *, parsed: Optional[Any] = None
) -> bool:
    """Return True if cmd is a clean git add/commit/inspection chain on Root with no state or shell escapes."""
    from guard.path_guards import _is_guard_plugin_cwd, _is_staging_or_tmp_path
    from guard.root_allowlist import _CANONICAL_GIT_BINS, _is_safe_git_stage_or_commit, _is_under_root
    from guard.shell_targets import _is_safe_readonly_git_tokens
    from guard.shell_tokens import _UNQUOTED_REDIR_OUT_RE, parse_shell_command

    fb_state_dir = (PROJECT_ROOT / ".agents" / ".state").resolve()
    if _is_under_root(cwd, fb_state_dir) or _is_guard_plugin_cwd(cwd) or _is_staging_or_tmp_path(cwd, payload):
        return False
    p = parsed if parsed is not None else parse_shell_command(cmd)
    eff_cleaned = p.cleaned if parsed is not None else (cleaned or p.cleaned)
    unquoted_cmd = p.unquoted if eff_cleaned == p.cleaned else parse_shell_command(eff_cleaned).unquoted
    if (
        p.has_ansi_c or p.has_subshell or p.redir_targets or _UNQUOTED_REDIR_OUT_RE.search(unquoted_cmd)
        or "{" in unquoted_cmd or "}" in unquoted_cmd or "<<" in unquoted_cmd or "<(" in unquoted_cmd or ">(" in unquoted_cmd or not sub_cmds
    ):
        return False
    iter_subs = p.subcmds if [s.raw for s in p.subcmds] == list(sub_cmds) else tuple(s for sc in sub_cmds for s in parse_shell_command(sc).subcmds)
    for sub in iter_subs:
        if sub.has_in_redir or sub.unwrap_unv or sub.opaque or sub.verb != "git" or sub.raw_verb not in _CANONICAL_GIT_BINS:
            return False
        arg_tokens = list(sub.args)
        if not (_is_safe_git_stage_or_commit(arg_tokens, cwd, payload) or _is_safe_readonly_git_tokens(arg_tokens, cwd, payload)):
            return False
    return True


def _shell_cmd_references_state_dir(
    cmd: str, cmd_norm: str, cmd_lower: str, cwd: str, mentions_state: bool,
    fb_state_dir: Path, res_art: Optional[Path], brain_root: Optional[Path], art_raw: Any,
) -> bool:
    """Return True if a shell command or its cwd references guard state or brain directories."""
    from guard.root_allowlist import _is_under_root

    if (
        ".agents/.state" in cmd_norm
        or str(fb_state_dir).replace("\\", "/") in cmd_norm
        or bool(_AGENTS_STATE_REF_RE.search(cmd))
        or _is_under_root(cwd, fb_state_dir)
    ):
        return True
    if res_art is None:
        return False
    art_name = res_art.name
    has_art_ref = len(art_name) >= 6 and art_name in cmd and (mentions_state or "brain" in cmd_lower or "orchestrator" in cmd_lower)
    cands = [str(res_art), str(art_raw)] + ([str(brain_root)] if brain_root else [])
    return (
        "/brain/" in cmd_norm
        or has_art_ref
        or any(c and (c in cmd or c.replace("\\", "/") in cmd_norm) for c in cands)
        or _is_under_root(cwd, res_art)
        or _is_under_root(cwd, brain_root)
    )


def _shell_state_dir_write_violation(
    cmd: str, cmd_norm: str, sub_cmds: List[str], cwd: str, payload: HookPayload, state: GuardState,
    wts: List[str], has_unverifiable: bool, mentions_state: bool, mut_subs: Optional[List[Any]], p: Any,
    sentinel: str, fb_state_dir: Path, agents_dir: Path, res_art: Optional[Path], brain_root: Optional[Path],
) -> bool:
    """Return True if a shell command referencing state/brain dirs performs disallowed writes or unverifiable exec."""
    from guard.path_guards import _has_shell_path_expansion, _is_in_allowed_scratch_dir, _resolve_cmd_target
    from guard.root_allowlist import _is_safe_scratch_python_script_invocation, _is_safe_scratch_shell_subcmd, _is_under_root
    from guard.shell_tokens import _UNQUOTED_REDIR_OUT_RE

    safe_scratch_py = has_unverifiable and _is_safe_scratch_python_script_invocation(cmd, sub_cmds, cwd, payload, state, mentions_state, parsed=p)
    if has_unverifiable and not safe_scratch_py:
        return True
    if mut_subs and not safe_scratch_py and not all(_is_safe_scratch_shell_subcmd(s.raw, cwd, payload, state, parsed_sub=s) for s in mut_subs):
        return True
    for wt in wts:
        if _has_shell_path_expansion(wt):
            return True
        rwt = _resolve_cmd_target(wt, cwd)
        if (wt != sentinel or mentions_state or ".agents/.state" in cmd_norm) and (
            _is_under_root(rwt, fb_state_dir)
            or rwt == str(agents_dir)
            or ((_is_under_root(rwt, res_art) or _is_under_root(rwt, brain_root)) and not _is_in_allowed_scratch_dir(rwt, payload, state))
        ):
            return True
    return not wts and bool(_UNQUOTED_REDIR_OUT_RE.search(p.unquoted))


def _shell_plugin_or_sentinel_violation(
    cmd: str, cmd_norm: str, sub_cmds: List[str], iter_subs: Any, same_subs: bool, cwd: str, payload: HookPayload,
    wts: List[str], has_unverifiable: bool, p: Any, plugin_wt: bool, sentinel: str,
    mentions_state: bool, refs_state_dir: bool, state: Optional[GuardState] = None,
) -> Optional[str]:
    """Classify remaining plugin-target or guard-sentinel violations as 'plugin', 'git_ancestor', 'state', or None."""
    from guard.path_guards import _is_guard_plugin_target, _is_guard_state_target, _target_is_ancestor_of_protected_guard
    from guard.shell_tokens import SAFE_READONLY_SHELL_VERBS, _cmd_enters_guard_plugin_cwd

    plugin_unv = has_unverifiable and (
        bool(_GUARD_IMPORT_RE.search(cmd))
        or (("import_module" in cmd or "__import__" in cmd) and bool(_GUARD_MOD_RE.search(cmd)))
        or _cmd_enters_guard_plugin_cwd(sub_cmds, cwd, parsed=(p if same_subs else None))
        or any(m in cmd_norm or m in cmd for m in _PLUGIN_MARKERS)
    )
    if (
        plugin_wt and not plugin_unv and not mentions_state and not refs_state_dir
        and state is not None and _exact_impl_plugin_cache_rm_allowed(cmd, p, cwd, wts, has_unverifiable, payload, state)
    ):
        plugin_wt = False
    if plugin_wt or plugin_unv:
        return "plugin"
    if sentinel in wts:
        if not mentions_state and not refs_state_dir and (
            any(m in cmd_norm or m in cmd for m in _PLUGIN_MARKERS)
            or any(_is_guard_plugin_target(tok, cwd, payload=payload) for s in iter_subs for tok, is_redir, _ in s.raw_tokens if not is_redir)
        ):
            return "plugin"
        if not mentions_state and not refs_state_dir and any(s.verb == "git" for s in iter_subs) and not any(
            s.verb not in ({"git", "cd"} | SAFE_READONLY_SHELL_VERBS)
            and any(_is_guard_state_target(tok, payload=payload, cwd=cwd) or _target_is_ancestor_of_protected_guard(tok, cwd, payload) for tok, _, _ in s.raw_tokens)
            for s in iter_subs
        ):
            return "git_ancestor"
        return "state"
    return None


def _shell_guard_or_state_violation(
    cmd: str, sub_cmds: List[str], cwd: str, payload: HookPayload, state: GuardState, wts: List[str], has_unverifiable: bool,
    *, parsed: Optional[Any] = None,
) -> Optional[str]:
    """Pre-breaker guard-state & plugin self-protection check returning 'plugin', 'state', 'syntax', 'git_ancestor', or None."""
    from guard.path_guards import (
        _guard_state_sentinel, _has_shell_path_expansion, _is_guard_plugin_target,
        _is_guard_state_target, _is_in_allowed_scratch_dir, _resolve_cmd_target,
    )
    from guard.shell_targets import _is_mutating_or_wrapper_shell_subcmd
    from guard.shell_tokens import _UNQUOTED_REDIR_OUT_RE, _is_safe_cargo_bin_path, parse_shell_command

    p = parsed if parsed is not None else parse_shell_command(cmd)
    if p.has_nul_surr or p.has_ansi_c:
        return "syntax"
    same_subs = [s.raw for s in p.subcmds] == list(sub_cmds)
    iter_subs = p.subcmds if same_subs else tuple(s for sc in sub_cmds for s in parse_shell_command(sc).subcmds)
    has_dynamic_verb = any(
        (s.raw_verb and ("$" in s.raw_verb or "`" in s.raw_verb) and not (s.verb == "cargo" and _is_safe_cargo_bin_path(s.raw_verb)))
        or (not s.verb and ("$" in s.raw or "`" in s.raw))
        for s in iter_subs
    )
    is_root = _is_root_orchestrator(payload, state)
    if is_root and (p.has_heredoc_subst or p.has_unclosed or p.has_cmd_subst or has_dynamic_verb):
        return "syntax"
    if is_root and _is_root_safe_git_stage_commit_chain(cmd, p.cleaned, sub_cmds, cwd, payload, parsed=p):
        return None

    cmd_norm, cmd_lower = cmd.replace("\\", "/"), cmd.lower()
    mentions_state = bool(re.search(r"orchestrator_state\S*", cmd) or ("orchestrator" in cmd_lower and ("state.json" in cmd_lower or "state.lock" in cmd_lower)))
    sentinel = _guard_state_sentinel()
    plugin_wt = any(_is_guard_plugin_target(wt, cwd, payload=payload) for wt in wts)
    if any(_is_guard_state_target(wt, payload=payload, cwd=cwd) and not _is_guard_plugin_target(wt, cwd, payload=payload) and (wt != sentinel or mentions_state or ".agents/.state" in cmd_norm) for wt in wts):
        return "state"
    if any(_has_shell_path_expansion(wt) for wt in wts):
        if any(k in cmd_lower for k in ("state.json", "state.lock", "orchestrator", ".agents", "/brain/")):
            return "state"
        if "/tmp" in cmd_lower or (is_root and any(("$" in wt or "`" in wt or "{" in wt) and not _is_in_allowed_scratch_dir(_resolve_cmd_target(wt, cwd), payload, state) for wt in wts)):
            return "syntax"

    fb_state_dir, agents_dir = (PROJECT_ROOT / ".agents" / ".state").resolve(), (PROJECT_ROOT / ".agents").resolve()
    art_raw = payload.get("artifactDirectoryPath")
    res_art, brain_root = _brain_dir_from_artifact(art_raw)
    refs_state_dir = _shell_cmd_references_state_dir(cmd, cmd_norm, cmd_lower, cwd, mentions_state, fb_state_dir, res_art, brain_root, art_raw)

    has_redir_out = bool(p.redir_targets) or bool(_UNQUOTED_REDIR_OUT_RE.search(p.unquoted))
    mut_subs: Optional[List[Any]] = None
    if (mentions_state and not has_unverifiable and not has_redir_out) or (refs_state_dir and not has_unverifiable):
        mut_subs = [s for s in iter_subs if _is_mutating_or_wrapper_shell_subcmd(s.raw, cwd=cwd, payload=payload, parsed_sub=s)]
    if mentions_state and (has_unverifiable or has_redir_out or bool(mut_subs)):
        return "state"
    if refs_state_dir and _shell_state_dir_write_violation(
        cmd, cmd_norm, sub_cmds, cwd, payload, state, wts, has_unverifiable, mentions_state, mut_subs, p, sentinel, fb_state_dir, agents_dir, res_art, brain_root
    ):
        return "state"

    return _shell_plugin_or_sentinel_violation(
        cmd, cmd_norm, sub_cmds, iter_subs, same_subs, cwd, payload, wts, has_unverifiable, p, plugin_wt, sentinel, mentions_state, refs_state_dir, state=state
    )


def _cb_denial(cb: CircuitBreakerState, with_replan_hint: bool = False) -> HookResponse:
    base = (
        f"[ORCHESTRATOR GUARD] 2-turn circuit breaker tripped after {cb.get('failure_streak', 2)} consecutive failures "
        f"(last error: {cb.get('last_error', 'command/subagent failed')}). Stop retrying, write failure details to the scratch log if needed, and report STATUS: BLOCKED"
    )
    return {"decision": "deny", "reason": base + (", or include 'REPLAN: <revised plan rationale>' to use the 1-shot re-plan budget." if with_replan_hint else ".")}


def _readonly_denial(payload: HookPayload, state: GuardState, *, is_scratch: bool, shell: bool) -> HookResponse:
    sub_type = _get_subagent_type(payload, state) or ("research" if is_scratch else "readonly")
    if is_scratch:
        role_word = "Council" if sub_type == "council" else "Research"
        return {"decision": "deny", "reason": f"[ORCHESTRATOR GUARD] {role_word} subagents may only write markdown reports to <artifactDirectoryPath>/scratch/*.md. Workspace mutations are prohibited."}
    kind = "Shell file mutations" if shell else "File mutations"
    if sub_type == "scout":
        from guard.model_tiers import get_model_for_tier
        reason = f"[ORCHESTRATOR GUARD] Scout subagents (Model='{get_model_for_tier('lite')}') are strictly read-only. {kind} are prohibited."
    else:
        reason = f"[ORCHESTRATOR GUARD] {sub_type.capitalize()} subagents are strictly read-only. {kind} are prohibited."
    return {"decision": "deny", "reason": reason}


def _record_dirty_receipt(
    state: GuardState, payload: HookPayload, deferred_actions: List[Callable[[], None]],
    last_file: Optional[str], get_receipt: Callable[..., TestReceipt], get_meta: Callable[..., SubagentRecord], prop_fn: Callable[..., None],
    *, code_dirty: bool = True,
) -> None:
    is_root = _is_root_orchestrator(payload, state)
    sub_mode = get_meta(payload, state).get("mode") if not is_root else None
    receipt = get_receipt(state, payload)
    prev_code_dirty = bool(receipt.get("code_dirty", receipt.get("dirty", False)))
    receipt["dirty"] = True
    receipt["code_dirty"] = prev_code_dirty or bool(code_dirty)
    receipt["verified"] = False
    receipt["mutation_epoch"] = receipt.get("mutation_epoch", 0) + 1
    if last_file:
        receipt["last_mutated_file"] = last_file
    _save_state(payload, state)
    if not is_root and sub_mode != "best_of_n":
        lf = receipt.get("last_mutated_file")
        def _prop() -> None:
            prop_fn(payload, dirty=True, verified=False, last_mutated_file=lf, code_dirty=code_dirty)
        deferred_actions.append(_prop)


def _handle_plan_mode_tool(
    tool_name: str, args: Dict[str, Any], payload: HookPayload, state: GuardState
) -> HookResponse:
    """Update root plan-execute state on enter_plan_mode / exit_plan_mode."""
    if tool_name == "exit_plan_mode":
        from guard.path_guards import _parse_allowed_files_header
        from guard.subagent_policy import _parse_eval_cmd_header

        plan_text = str(args.get("plan") or args.get("Plan") or "")
        plan_eval = _parse_eval_cmd_header(plan_text)
        if plan_eval is not None:
            from guard.shell_tokens import _is_trivial_eval_command

            if _is_trivial_eval_command(plan_eval):
                return {"decision": "deny", "reason": f"[ORCHESTRATOR GUARD] Trivial or no-op EVAL_CMD rejected in plan: '{plan_eval}'. Provide a real test or evaluation script command."}
        state.update({"active": True, "session_evaluated": True})
        _bind_root_session_if_unset(payload, state)
        state.update({
            "plan_execute_phase": True,
            "plan_execute_consumed": False,
            "plan_execute_user_input": str(payload.get("lastUserInput") or "").strip() or None,
            "plan_execute_turn_finished": False,
            "plan_allowed_files": _parse_allowed_files_header(plan_text),
            "active_eval_cmd": plan_eval,
        })
    else:
        state.update({
            "plan_execute_phase": False,
            "plan_execute_consumed": False,
            "plan_execute_user_input": None,
            "plan_execute_turn_finished": False,
            "plan_allowed_files": None,
            "active_eval_cmd": None,
        })
    _save_state(payload, state)
    return {"decision": "allow"}


def _check_tripped_circuit_breaker(
    tool_name: str, args: Dict[str, Any], payload: HookPayload, state: GuardState,
    cb: CircuitBreakerState, guard_cmd: str, guard_parsed: Any,
) -> Tuple[Optional[HookResponse], bool]:
    """Check tripped circuit breaker; return (denial_or_None, pending_replan_commit)."""
    if tool_name in MUTATION_TOOLS:
        from guard.path_guards import _extract_target_path, _is_artifact_path
        if not _is_artifact_path(_extract_target_path(tool_name, args), payload):
            return _cb_denial(cb), False
        return None, False
    if tool_name == "run_command":
        from guard.shell_tokens import _is_safe_git_inspection_command
        if not _is_safe_git_inspection_command(guard_cmd, parsed=guard_parsed):
            return _cb_denial(cb), False
        return None, False
    is_dispatch_tool = tool_name in {"invoke_subagent", "send_message", "run_workflow"} or (
        tool_name == "swarm" and str(args.get("action") or "").strip().lower() == "add"
    )
    if not is_dispatch_tool:
        return None, False
    if tool_name == "send_message" and not _is_root_orchestrator(payload, state):
        if not re.search(r"(?m)^\s*STATUS:\s*(?:BLOCKED|FAILED|NEEDS_REPLAN)\b", str(args.get("Message") or "")):
            return _cb_denial(cb), False
        return None, False
    if tool_name == "invoke_subagent":
        replan_texts = [str(it.get("Prompt") or "") for it in (args["Subagents"] if isinstance(args.get("Subagents"), list) else [args]) if isinstance(it, dict)]
    elif tool_name == "send_message":
        replan_texts = [str(args.get("Message") or "")]
    elif tool_name == "run_workflow":
        replan_texts = [str(args.get("Description") or ""), str(args.get("Script") or "")]
    else:
        replan_texts = [str(args.get("brief") or "")]
    replan_count = cb.get("replan_count", 0)
    if any(REPLAN_HEADER_RE.search(t) for t in replan_texts) and replan_count < MAX_REPLAN_ATTEMPTS:
        return None, True
    return _cb_denial(cb, with_replan_hint=replan_count < MAX_REPLAN_ATTEMPTS), False


def _stays_in_workspace_with_venv(cmd: str, cwd: str, roots: List[Path], payload: HookPayload, cmd_parsed: Any) -> bool:
    """Check _command_stays_in_workspace while permitting verified workspace venv runner symlinks."""
    if _command_stays_in_workspace(cmd, cwd, roots, parsed=cmd_parsed):
        return True
    from guard.shell_tokens import _advance_effective_cwd, _is_workspace_venv_runner

    eff, changed, parts = cwd, False, []
    for sub in cmd_parsed.subcmds:
        eff, is_cd, _ = _advance_effective_cwd(sub.raw, eff, parsed_sub=sub)
        raw_part = sub.raw
        if not is_cd and sub.raw_verb and _is_workspace_venv_runner(sub.raw_verb, cwd=eff, payload=payload) and sub.raw_verb in raw_part:
            raw_part = raw_part.replace(sub.raw_verb, sub.verb, 1)
            changed = True
        parts.append((f" {sub.prec_delim} " if sub.prec_delim else "") + raw_part)
    return changed and _command_stays_in_workspace("".join(parts), cwd, roots)


def _handle_pre_tool_run_command(
    payload: HookPayload, args: Dict[str, Any], state: GuardState, roots: List[Path],
    deferred_actions: List[Callable[[], None]], guard_cmd: str, guard_cwd: str, guard_parsed: Any,
    guard_sub_cmds: List[str], guard_wts: List[str], guard_has_unv: bool,
) -> HookResponse:
    """Validate subagent/workspace allowlists, direct budget, and dirty receipt for run_command."""
    from guard.path_guards import (
        _get_subagent_allowed_files, _is_artifact_path, _is_non_code_cleanup_target,
        _is_tmp_path, _resolve_cmd_target, _rm_target_touches_source_code,
    )
    from guard.root_allowlist import _is_readonly_subagent_allowlisted_command, _is_safe_git_stage_or_commit
    from guard.shell_targets import _extract_shell_write_targets, _validate_shell_allowlist
    from guard.shell_tokens import _is_declared_eval_command, _is_deletion_only_eval_command, _is_verified_pure_rm, parse_shell_command
    from guard.subagent_policy import _check_and_record_direct_budget

    cwd = guard_cwd
    raw_cmd_arg = args.get("CommandLine")
    cmd = raw_cmd_arg if isinstance(raw_cmd_arg, str) else ""
    cmd_parsed = guard_parsed if (guard_parsed is not None and cmd.strip() == guard_cmd) else parse_shell_command(cmd)
    sub_cmds = guard_sub_cmds if cmd.strip() == guard_cmd else [s.raw for s in cmd_parsed.subcmds]
    if _is_strict_readonly_subagent(payload, state) and cmd.strip() and not _is_readonly_subagent_allowlisted_command(cmd, sub_cmds, cwd, payload, state, allow_scratch_writes=False, parsed=cmd_parsed):
        return _readonly_denial(payload, state, is_scratch=False, shell=True)
    if _is_scratch_only_subagent(payload, state) and cmd.strip() and not _is_readonly_subagent_allowlisted_command(cmd, sub_cmds, cwd, payload, state, allow_scratch_writes=True, parsed=cmd_parsed):
        return _readonly_denial(payload, state, is_scratch=True, shell=True)
    is_declared_deletion_eval = bool(cmd.strip()) and _is_declared_eval_command(cmd, state, payload, parsed=cmd_parsed) and _is_deletion_only_eval_command(cmd)
    if not is_declared_deletion_eval and (allowed_files := _get_subagent_allowed_files(payload, state)) is not None:
        if allowlist_denial := _validate_shell_allowlist(cmd, sub_cmds, cwd, allowed_files, payload, allowlist_label="ALLOWED_FILES", parsed=cmd_parsed):
            return allowlist_denial
    is_root_safe_git = (
        _is_root_orchestrator(payload, state)
        and bool(cmd.strip())
        and _is_root_safe_git_stage_commit_chain(cmd, cmd_parsed.cleaned, sub_cmds, cwd, payload, parsed=cmd_parsed)
    )
    ws_ok = _stays_in_workspace_with_venv(cmd, cwd, roots, payload, cmd_parsed) or (
        is_root_safe_git
        and all(_is_safe_git_stage_or_commit(list(s.args), cwd, payload) or _command_stays_in_workspace(s.raw, cwd, roots) for s in cmd_parsed.subcmds)
    )
    if not (_is_within_allowed_roots(cwd, roots) and ws_ok):
        return {"decision": "ask"}
    if budget_denial := _check_and_record_direct_budget(payload, "run_command", args, state, parsed=cmd_parsed):
        return budget_denial
    write_targets, has_unv_mut = (guard_wts, guard_has_unv) if cmd.strip() == guard_cmd else _extract_shell_write_targets(cmd, sub_cmds, cwd=cwd, payload=payload, parsed=cmd_parsed)
    non_exempt = [_resolve_cmd_target(wt, cwd) for wt in write_targets if not _is_artifact_path(_resolve_cmd_target(wt, cwd), payload) and not _is_tmp_path(_resolve_cmd_target(wt, cwd))]
    if (non_exempt or has_unv_mut) and not is_root_safe_git and not is_declared_deletion_eval:
        is_pure_rm = _is_verified_pure_rm(cmd_parsed, write_targets, has_unv_mut)
        if not (is_pure_rm and (not non_exempt or all(_is_non_code_cleanup_target(wt) for wt in non_exempt))):
            touches_code = (not is_pure_rm) or any(_rm_target_touches_source_code(wt, cwd) for wt in non_exempt)
            from guard.verification import _current_subagent_meta, _propagate_receipt_to_parent_brain
            _record_dirty_receipt(state, payload, deferred_actions, non_exempt[0] if non_exempt else None, _get_test_receipt, _current_subagent_meta, _propagate_receipt_to_parent_brain, code_dirty=touches_code)
    return {"decision": "allow", "permissionOverrides": [f"command({cmd})"] + [f"file({r}/**)" for r in roots]}


def _handle_pre_tool_file_or_other(
    tool_name: str, args: Dict[str, Any], payload: HookPayload, state: GuardState,
    roots: List[Path], deferred_actions: List[Callable[[], None]],
) -> HookResponse:
    """Validate file-mutation policies, workspace boundaries, direct budget, and dirty receipts."""
    if tool_name in MUTATION_TOOLS:
        from guard.path_guards import (
            _extract_target_path, _get_subagent_allowed_files, _is_allowed_research_scratch_write,
            _is_artifact_path, _is_target_in_allowed_files,
        )
        from guard.verification import _check_test_tampering_in_edit

        if _is_strict_readonly_subagent(payload, state):
            return _readonly_denial(payload, state, is_scratch=False, shell=False)
        target = _extract_target_path(tool_name, args)
        if _is_scratch_only_subagent(payload, state) and not _is_allowed_research_scratch_write(target, payload, state):
            return _readonly_denial(payload, state, is_scratch=True, shell=False)
        allowed_files = _get_subagent_allowed_files(payload, state)
        if allowed_files is not None and target and not _is_artifact_path(target, payload) and not _is_target_in_allowed_files(target, allowed_files, payload.get("workspacePaths")):
            return {"decision": "deny", "reason": f"[ORCHESTRATOR GUARD] File allowlist violation: subagent attempted to mutate '{Path(target).name}', which is outside ALLOWED_FILES ({', '.join(allowed_files) if allowed_files else 'NONE'})."}
        if (tamper_denial := _check_test_tampering_in_edit(tool_name, args, payload)) is not None:
            return tamper_denial

    target_path = None
    if args:
        from guard.path_guards import _extract_any_path_arg
        target_path = _extract_any_path_arg(args)
    if target_path is None:
        return {"decision": "allow"}
    if not _is_within_allowed_roots(target_path, roots):
        return {"decision": "ask"}
    from guard.subagent_policy import _check_and_record_direct_budget
    if budget_denial := _check_and_record_direct_budget(payload, tool_name, args, state):
        return budget_denial
    if tool_name in MUTATION_TOOLS:
        from guard.path_guards import _is_artifact_path
        if not _is_artifact_path(target_path, payload):
            from guard.verification import _current_subagent_meta, _is_code_file, _propagate_receipt_to_parent_brain
            if _is_code_file(target_path):
                try:
                    lf = str(Path(os.path.expanduser(target_path)).resolve())
                except (OSError, ValueError):
                    lf = target_path
                _record_dirty_receipt(state, payload, deferred_actions, lf, _get_test_receipt, _current_subagent_meta, _propagate_receipt_to_parent_brain)
    return {"decision": "allow"}


def handle_pre_tool(payload: HookPayload) -> HookResponse:
    _preclaim_subagent_meta(payload)
    deferred_actions: List[Callable[[], None]] = []
    result: HookResponse = {"decision": "allow"}

    with state_transaction(payload):
        if (state := _load_active_session_state(payload)) is None:
            return {"decision": "allow"}
        if not _is_known_subagent(payload, state) and _bind_root_session_if_unset(payload, state):
            _save_state(payload, state)

        raw_tc = payload.get("toolCall")
        tool_call = raw_tc if isinstance(raw_tc, dict) else {}
        tool_name = str(tool_call.get("name") or "")
        raw_args = tool_call.get("args")
        args: Dict[str, Any] = raw_args if isinstance(raw_args, dict) else {}

        if tool_name in {"exit_plan_mode", "enter_plan_mode"} and _is_root_orchestrator(payload, state):
            return _handle_plan_mode_tool(tool_name, args, payload, state)

        guard_cmd, guard_cwd, guard_has_unv, guard_parsed = "", str(PROJECT_ROOT), False, None
        guard_sub_cmds: List[str] = []
        guard_wts: List[str] = []
        if tool_name in MUTATION_TOOLS:
            from guard.path_guards import _extract_target_path, _is_guard_plugin_target, _is_guard_state_target
            gt = _extract_target_path(tool_name, args)
            if _is_guard_state_target(gt, payload=payload):
                return {"decision": "deny", "reason": f"[ORCHESTRATOR GUARD] Direct modification of guard state file '{Path(gt).name}' is prohibited."}
            if gt and _is_guard_plugin_target(gt, payload=payload) and not _exact_impl_plugin_file_allowed(gt, payload, state):
                return {"decision": "deny", "reason": f"[ORCHESTRATOR GUARD] Direct modification of guard plugin file '{Path(gt).name}' is prohibited. Delegate to an 'implementer' subagent with the exact file path listed in ALLOWED_FILES."}
        elif tool_name == "run_command":
            from guard.shell_targets import _extract_shell_write_targets
            from guard.shell_tokens import parse_shell_command
            raw_cmd = args.get("CommandLine")
            guard_cmd = raw_cmd.strip() if isinstance(raw_cmd, str) else ""
            raw_cwd = args.get("Cwd")
            guard_cwd = raw_cwd if isinstance(raw_cwd, str) and raw_cwd else str(PROJECT_ROOT)
            guard_parsed = parse_shell_command(guard_cmd)
            guard_sub_cmds = [s.raw for s in guard_parsed.subcmds]
            guard_wts, guard_has_unv = _extract_shell_write_targets(guard_cmd, guard_sub_cmds, cwd=guard_cwd, payload=payload, parsed=guard_parsed)
            if (violation := _shell_guard_or_state_violation(guard_cmd, guard_sub_cmds, guard_cwd, payload, state, guard_wts, guard_has_unv, parsed=guard_parsed)) == "plugin":
                return {"decision": "deny", "reason": "[ORCHESTRATOR GUARD] Direct modification or staging of guard plugin files ('.agents/plugins/philharmonic_orchestra/' / '.agents/hooks.json') via shell is prohibited."}
            if violation == "state":
                return {"decision": "deny", "reason": "[ORCHESTRATOR GUARD] Direct modification of guard state files ('orchestrator_state.json' / 'orchestrator_state.lock') via shell is prohibited."}
            if violation == "syntax":
                return {"decision": "deny", "reason": "[ORCHESTRATOR GUARD] Shell command uses disallowed syntax (ANSI-C quoting, command substitution, unclosed quotes/compounds, or dynamic expansion) that cannot be verified safely."}
            if violation == "git_ancestor":
                return {"decision": "deny", "reason": "[ORCHESTRATOR GUARD] Unverified or unsupported git subcommand targeting a repository ancestor directory is prohibited."}

        cb = _get_circuit_breaker(state, payload)
        pending_replan_commit = False
        if cb.get("tripped"):
            cb_denial, pending_replan_commit = _check_tripped_circuit_breaker(tool_name, args, payload, state, cb, guard_cmd, guard_parsed)
            if cb_denial is not None:
                return cb_denial

        if tool_name == "run_command" and _is_root_orchestrator(payload, state) and guard_cmd:
            from guard.root_allowlist import _is_root_allowlisted_command
            if not _is_root_allowlisted_command(guard_cmd, guard_sub_cmds, guard_cwd, payload, state, parsed=guard_parsed):
                return {"decision": "deny", "reason": "[ORCHESTRATOR GUARD] Root orchestrator run_command is restricted by the closed-world allowlist (read-only inspection, safe git inspection, verified tests/linters/EVAL_CMD, canonical guard CLI, and scratch/ writes). Delegate mutating or shell-wrapper commands to an implementer subagent."}

        roots = _allowed_roots(payload)
        if tool_name in (SEARCH_TOOLS | DIR_LIST_TOOLS):
            from guard.subagent_policy import _check_and_record_direct_budget
            if budget_denial := _check_and_record_direct_budget(payload, tool_name, args, state):
                return budget_denial
            if tool_name in DIR_LIST_TOOLS:
                from guard.path_guards import _extract_target_path
                target_path = _extract_target_path(tool_name, args) or str(PROJECT_ROOT)
                return {"decision": "allow"} if _is_within_allowed_roots(target_path, roots) else {"decision": "ask"}

        if tool_name == "define_subagent":
            from guard.subagent_policy import _handle_define_subagent
            return _handle_define_subagent(args)

        if tool_name in {"invoke_subagent", "send_message", "manage_subagents", "swarm", "run_workflow"}:
            from guard.subagent_policy import _handle_invoke_subagent, _handle_manage_subagents, _handle_run_workflow, _handle_send_message, _handle_swarm
            if tool_name == "invoke_subagent":
                result = _handle_invoke_subagent(payload, args, state)
            elif tool_name == "send_message":
                result = _handle_send_message(payload, args, state, deferred_actions=deferred_actions)
            elif tool_name == "manage_subagents":
                result = _handle_manage_subagents(payload, args, state)
            elif tool_name == "swarm":
                result = _handle_swarm(payload, args, state)
            else:
                result = _handle_run_workflow(payload, args, state, roots)
            if pending_replan_commit and result.get("decision") == "allow":
                cb["replan_count"] = int(cb.get("replan_count", 0) or 0) + 1
                cb["tripped"], cb["failure_streak"] = False, 0
                _save_state(payload, state)
        elif tool_name == "run_command":
            result = _handle_pre_tool_run_command(payload, args, state, roots, deferred_actions, guard_cmd, guard_cwd, guard_parsed, guard_sub_cmds, guard_wts, guard_has_unv)
        else:
            result = _handle_pre_tool_file_or_other(tool_name, args, payload, state, roots, deferred_actions)

    for action in deferred_actions:
        action()
    return result
