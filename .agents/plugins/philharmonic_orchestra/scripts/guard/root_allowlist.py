"""Closed-world Root & read-only/scratch subagent run_command allowlists."""
from __future__ import annotations

import json, os, re, stat
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from guard.types import GuardState, HookPayload

from guard.ast_guard import _check_test_runner_args, _is_safe_py_compile_invocation, _is_test_command
from guard.constants import PROJECT_ROOT
from guard.identity import _allowed_roots, _is_within_allowed_roots, _resolve_git_common_dir, _resolved_workspace_paths
from guard.path_guards import (
    _has_shell_path_expansion, _is_allowed_research_scratch_write, _is_artifact_path, _is_guard_plugin_cwd,
    _is_guard_plugin_target, _is_guard_state_target, _is_in_allowed_scratch_dir,
    _is_readonly_canonical_guard_invocation, _is_staging_or_tmp_path, _is_tmp_path, _resolve_cmd_target,
)
from guard.shell_targets import (
    _LINTER_VERBS, _is_safe_cargo_linter_subcmd, _is_safe_linter_subcmd,
    _is_safe_node_check_subcmd, _is_safe_readonly_git_tokens, _parse_git_tokens,
)
from guard.shell_tokens import (
    FlagSpec, ParsedCommand, ParsedSubcmd, SAFE_READONLY_SHELL_VERBS, _PY_VERB_RE,
    _UNQUOTED_REDIR_OUT_RE, _advance_effective_cwd, _has_nul_or_surrogate_input,
    _is_canonical_cmd_path, _is_declared_eval_command, _is_safe_cargo_bin_path, _is_safe_export_subcmd,
    _parse_node_cli, _parse_python_cli, _payload_has_raw_cr, parse_shell_command, walk_cli_flags,
)

_ROOT_DEV_META_VERBS = frozenset({
    "python", "python3", "py", "pypy", "node", "npm", "pnpm", "yarn", "go", "cargo", "rustc", "uv", "poetry",
    "pytest", "py.test", "ruff", "mypy", "pylint", "pyright", "flake8", "black", "isort", "tsc", "playwright", "git",
})
_SIMPLE_PARAM_RE = re.compile(r"\$\{[#!]?[A-Za-z_][A-Za-z0-9_]*\}|\{\}")
_BAD_VERB_CHARS = set("$`{}*?[]<>()")
_VERSION_HELP_FLAGS = frozenset({"--version", "-V", "--help", "-h"})
_GIT_COMMIT_BOOL_LONG = frozenset({"--signoff", "--amend", "--no-edit", "--allow-empty", "--quiet", "--verbose", "--all"})
_GIT_PUSH_BOOL_LONG = frozenset({"--set-upstream", "--dry-run", "--verbose", "--quiet", "--tags", "--follow-tags", "--atomic", "--porcelain", "--progress", "--no-progress"})
_GIT_PUSH_REMOTE_RE = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9._-]*$")
_GIT_PUSH_REF_RE = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9._/-]*$")
_GIT_MUTATING_SPECS: Dict[str, Tuple[frozenset[str], frozenset[str], str]] = {
    "add": (frozenset({"-u", "--update", "-v", "--verbose", "-n", "--dry-run", "--"}), frozenset(), ""),
    "commit": (_GIT_COMMIT_BOOL_LONG | {"-s", "-a", "-q", "-v", "-m", "--message", "-F", "--file", "--"}, frozenset({"-m", "--message", "-F", "--file"}), "mF"),
    "push": (_GIT_PUSH_BOOL_LONG | {"-u", "-n", "-v", "-q", "--"}, frozenset(), ""),
    "branch": (frozenset({"-q", "--quiet", "-d", "--delete", "-m", "--move", "--"}), frozenset(), ""),
    "switch": (frozenset({"-c", "--create", "-q", "--quiet", "--track", "--no-track", "-d", "--detach"}), frozenset({"-c", "--create"}), "c"),
    "checkout": (frozenset({"-b", "-q", "--quiet", "--track", "--no-track", "--detach"}), frozenset({"-b"}), "b"),
    "merge": (frozenset({"--abort", "--ff-only", "--ff", "--no-ff", "--no-edit", "--no-commit", "--squash", "--stat", "-q", "--quiet", "-v", "--verbose", "-m", "--message"}), frozenset({"-m", "--message"}), "m"),
    "cherry-pick": (frozenset({"--abort", "--no-edit", "-n", "--no-commit", "--ff", "-x", "-s", "--signoff", "-q", "--quiet"}), frozenset(), ""),
    "fetch": (frozenset({"--prune", "-p", "--tags", "--no-tags", "--all", "-q", "--quiet", "-v", "--verbose", "-n", "--dry-run", "--"}), frozenset(), ""),
    "pull": (frozenset({"--ff-only", "-q", "--quiet", "-v", "--verbose", "--tags", "--no-tags", "--prune", "-p"}), frozenset(), ""),
    "restore": (frozenset({"--staged", "-S", "-q", "--quiet", "--"}), frozenset(), ""),
    "worktree:add": (frozenset({"-b", "-q", "--quiet", "--detach", "--"}), frozenset({"-b"}), "b"),
    "worktree:remove": (frozenset({"--"}), frozenset(), ""),
    "worktree:prune": (frozenset({"-n", "--dry-run", "-v", "--verbose"}), frozenset(), ""),
}
_CANONICAL_GIT_BINS = frozenset({"git", "/usr/bin/git", "/bin/git", "/usr/local/bin/git"})
_READONLY_VERB_BLOCKED_FLAGS: Dict[str, Tuple[frozenset[str], str]] = {
    "printf": (frozenset({"-v"}), "v"),
    "sort": (frozenset({"-o", "--output", "--compress-program"}), "o"),
    "rg": (frozenset({"--pre"}), ""),
}


def _is_safe_git_path(tok: str, eff_dir: str, payload: HookPayload, *, allow_scratch_or_tmp: bool = False) -> bool:
    """Return True if tok is a safe non-expanded, non-state path for git add/commit."""
    if not tok or tok == "-" or tok.startswith(":") or _has_shell_path_expansion(tok):
        return False
    resolved = _resolve_cmd_target(tok, eff_dir)
    if _is_guard_plugin_target(tok, eff_dir, payload=payload) or _is_guard_plugin_target(resolved, eff_dir, payload=payload):
        return False
    if _is_guard_state_target(tok, payload=payload, cwd=eff_dir) or _is_guard_state_target(resolved, payload=payload, cwd=eff_dir):
        return False
    try:
        fb_state = (PROJECT_ROOT / ".agents" / ".state").resolve()
        res_path = Path(resolved).expanduser().resolve()
    except (OSError, ValueError):
        return False
    if res_path == fb_state or fb_state in res_path.parents or res_path in fb_state.parents:
        return False
    if allow_scratch_or_tmp:
        return _is_within_allowed_roots(resolved, [PROJECT_ROOT.resolve()]) or _is_in_allowed_scratch_dir(resolved, payload) or _is_tmp_path(resolved)
    return not _is_staging_or_tmp_path(resolved, payload) and _is_within_allowed_roots(resolved, [PROJECT_ROOT.resolve()])


def _is_valid_git_ref(ref: str, *, allow_colon_refspec: bool = False) -> bool:
    """Return True if ref is a strict non-option, non-expansion git ref (or src:dst refspec)."""
    if not ref or ref.startswith(("-", "/", ".agents")) or ".." in ref or "//" in ref or "@{" in ref or _has_shell_path_expansion(ref):
        return False
    parts = ref.split(":") if allow_colon_refspec else ([ref] if ":" not in ref else [])
    return bool(parts) and len(parts) <= 2 and all(bool(p) and not p.startswith(("/", ".agents")) and not p.endswith("/") and bool(_GIT_PUSH_REF_RE.fullmatch(p)) for p in parts)


def _is_safe_git_remote(remote: str, eff_p: Path, payload: HookPayload) -> bool:
    """Return True if remote is a configured non-local remote in the repository config."""
    if not _GIT_PUSH_REMOTE_RE.fullmatch(remote) or ".." in remote:
        return False
    try:
        if (eff_p / remote).exists() or (eff_p / f"{remote}.git").exists():
            return False
        allowed_roots = _allowed_roots(payload)
        repo_root: Optional[Path] = None
        for cur in (eff_p, *eff_p.parents):
            if not any(cur == r or r in cur.parents for r in allowed_roots):
                break
            if (cur / ".git").exists() or (cur / ".git").is_symlink():
                repo_root = cur
                break
        if repo_root is not None:
            common_git = _resolve_git_common_dir(repo_root)
            if common_git is None or not (git_cfg := common_git / "config").is_file():
                return False
            if not re.search(rf'(?m)^\s*\[remote\s+"{re.escape(remote)}"\]', git_cfg.read_text(encoding="utf-8", errors="replace")):
                return False
        return True
    except (OSError, ValueError):
        return False


def _is_safe_worktree_path(tok: str, eff_dir: str, payload: HookPayload) -> bool:
    """Return True if tok is a safe non-state worktree directory inside workspace or direct sibling of PROJECT_ROOT."""
    if not tok or tok == "-" or tok.startswith(":") or _has_shell_path_expansion(tok):
        return False
    resolved = _resolve_cmd_target(tok, eff_dir)
    if _is_guard_plugin_target(tok, eff_dir, payload=payload) or _is_guard_plugin_target(resolved, eff_dir, payload=payload) or _is_guard_state_target(tok, payload=payload, cwd=eff_dir) or _is_guard_state_target(resolved, payload=payload, cwd=eff_dir):
        return False
    try:
        proj_root = PROJECT_ROOT.resolve()
        res_path = Path(resolved).expanduser().resolve()
        fb_state = (proj_root / ".agents" / ".state").resolve()
    except (OSError, ValueError):
        return False
    if res_path == fb_state or fb_state in res_path.parents or res_path in fb_state.parents or res_path == proj_root or res_path in proj_root.parents:
        return False
    if _is_artifact_path(resolved, payload) or any(p.lower() in {"brain", "scratch"} for p in res_path.parts):
        return False
    if _is_tmp_path(resolved) and not _is_tmp_path(str(proj_root)):
        return False
    ws_roots = list(dict.fromkeys([proj_root, *_resolved_workspace_paths(payload.get("workspacePaths"))]))
    return res_path.parent == proj_root.parent or any(r in res_path.parents for r in ws_roots)


def _is_safe_git_stage_or_commit(arg_tokens: List[str], cur_dir: str, payload: HookPayload) -> bool:
    """Closed-world check for safe non-destructive git mutations on Root."""
    parsed = _parse_git_tokens(arg_tokens, cur_dir, payload, require_allowed_roots=True, allow_git_dir=False) if arg_tokens else None
    if parsed is None:
        return False
    subcmd, sub_args, eff_dir = parsed
    if subcmd == "reset":
        if "--" not in sub_args:
            return False
        dd = sub_args.index("--")
        return sub_args[:dd] in ([], ["HEAD"]) and bool(sub_args[dd + 1 :]) and all(_is_safe_git_path(t, eff_dir, payload) for t in sub_args[dd + 1 :])
    spec_key = (f"worktree:{sub_args[0]}" if sub_args else "") if subcmd == "worktree" else subcmd
    if (spec := _GIT_MUTATING_SPECS.get(spec_key)) is None:
        return False
    chk_args = sub_args[1:] if subcmd == "worktree" else sub_args
    w = walk_cli_flags(chk_args, FlagSpec(val_opts=spec[1], short_val_chars=spec[2]))
    if w.missing_value or any(f not in spec[0] for f in w.flags_seen):
        return False
    flags, pos = set(w.flags_seen), list(w.positionals)
    if subcmd == "add":
        return all(_is_safe_git_path(t, eff_dir, payload) for t in pos) and (bool(pos) or bool(flags & {"-u", "--update"}))
    if subcmd == "commit":
        file_vals = [v for o, v in w.opt_pairs if o in {"-F", "--file"}]
        if any(not _is_safe_git_path(fv, eff_dir, payload, allow_scratch_or_tmp=True) for fv in file_vals) or any(not _is_safe_git_path(t, eff_dir, payload) for t in pos):
            return False
        return any(o in {"-m", "--message"} for o, _ in w.opt_pairs) or bool(file_vals) or "--no-edit" in flags
    if subcmd in {"push", "fetch", "pull"}:
        if subcmd == "pull" and ("--ff-only" not in flags or len(pos) > 2):
            return False
        if not pos:
            return True
        try:
            eff_p = Path(eff_dir).resolve()
        except (OSError, ValueError):
            return False
        return _is_safe_git_remote(pos[0], eff_p, payload) and all(_is_valid_git_ref(r, allow_colon_refspec=(subcmd != "pull")) for r in pos[1:])
    if subcmd == "branch":
        is_del = bool(flags & {"-d", "--delete"})
        return not (is_del and (flags & {"-m", "--move"})) and bool(pos) and (is_del or len(pos) <= 2) and all(_is_valid_git_ref(r) for r in pos)
    if subcmd in {"switch", "checkout"}:
        opt_refs = [v for _, v in w.opt_pairs]
        if len(opt_refs) > 1 or len(pos) > 1 or not all(_is_valid_git_ref(r) for r in (*opt_refs, *pos)) or not (opt_refs or pos or (flags & {"-d", "--detach"})):
            return False
        if subcmd == "checkout" and pos:
            try:
                if (Path(eff_dir) / pos[0]).exists():
                    return False
            except OSError:
                return False
        return True
    if subcmd in {"merge", "cherry-pick"}:
        if "--abort" in flags:
            return not pos and not w.opt_pairs and flags <= {"--abort", "-q", "--quiet", "-v", "--verbose"}
        if subcmd == "merge":
            return len(pos) == 1 and _is_valid_git_ref(pos[0]) and bool(flags & {"--ff-only", "--no-edit", "-m", "--message", "--no-commit", "--squash"})
        return bool(pos) and all(_is_valid_git_ref(r) for r in pos)
    if subcmd == "restore":
        return bool(flags & {"--staged", "-S"}) and bool(pos) and all(_is_safe_git_path(t, eff_dir, payload) for t in pos)
    if spec_key == "worktree:add":
        opt_refs = [v for _, v in w.opt_pairs]
        return len(opt_refs) <= 1 and all(_is_valid_git_ref(v) for v in opt_refs) and 1 <= len(pos) <= 2 and _is_safe_worktree_path(pos[0], eff_dir, payload) and (len(pos) == 1 or _is_valid_git_ref(pos[1]))
    if spec_key == "worktree:remove":
        return len(pos) == 1 and _is_safe_worktree_path(pos[0], eff_dir, payload)
    return not pos


def _is_safe_readonly_verb_invocation(v_name: str, v_args: List[str], v_uq: Optional[List[bool]] = None) -> bool:
    """Validate safe read-only inspection verbs via declarative blocked-flag table."""
    if v_uq is not None and any(uq and tok in {"(", ")", "{", "}"} for tok, uq in zip(v_args, v_uq)):
        return False
    if spec := _READONLY_VERB_BLOCKED_FLAGS.get(v_name):
        return not walk_cli_flags(v_args, FlagSpec(bad_opts=spec[0], bad_short_chars=spec[1], stop_at_dd=False, gnu_abbrev=True)).bad_hit
    return v_name in SAFE_READONLY_SHELL_VERBS


def _is_safe_scratch_shell_subcmd(
    sc: str, cwd: str, payload: HookPayload, state: GuardState, *, require_doc_ext: bool = False, parsed_sub: Optional[ParsedSubcmd] = None
) -> bool:
    """Return True if a mutating subcommand is solely tee/touch/mkdir targeting non-state scratch paths."""
    if parsed_sub is None:
        subs = parse_shell_command(sc).subcmds
        if not subs:
            return False
        parsed_sub = subs[0]
    verb, arg_tokens = parsed_sub.verb, parsed_sub.args
    if parsed_sub.unwrap_unv or verb not in {"tee", "touch", "mkdir"} or not arg_tokens:
        return False
    val_opts = frozenset({"-m", "--mode"}) if verb == "mkdir" else (frozenset({"-d", "--date", "-r", "--reference", "-t"}) if verb == "touch" else frozenset())
    targets = walk_cli_flags(arg_tokens, FlagSpec(val_opts=val_opts, short_val_chars=("m" if verb == "mkdir" else ("drt" if verb == "touch" else "")), gnu_abbrev=True)).positionals
    if not targets:
        return False
    for tgt in targets:
        resolved_tgt = _resolve_cmd_target(tgt, cwd)
        if _is_guard_state_target(tgt, payload=payload, cwd=cwd) or _is_guard_state_target(resolved_tgt, payload=payload, cwd=cwd):
            return False
        if verb in {"tee", "touch"} and require_doc_ext:
            if not _is_allowed_research_scratch_write(resolved_tgt, payload, state):
                return False
        elif not _is_in_allowed_scratch_dir(resolved_tgt, payload, state):
            return False
    return True


def _is_root_allowlisted_redirs(
    redir_targets: Tuple[str, ...], cur_dir: str, payload: HookPayload, state: GuardState,
    *, allow_scratch_writes: bool, require_doc_ext: bool,
) -> bool:
    """Validate redirection write targets against scratch-only root/subagent allowlist."""
    for rt in redir_targets:
        if not allow_scratch_writes or _has_shell_path_expansion(rt):
            return False
        res_rt = _resolve_cmd_target(rt, cur_dir)
        if _is_guard_state_target(rt, payload=payload, cwd=cur_dir) or _is_guard_state_target(res_rt, payload=payload, cwd=cur_dir):
            return False
        if not (_is_allowed_research_scratch_write(res_rt, payload, state) if require_doc_ext else _is_in_allowed_scratch_dir(res_rt, payload, state)):
            return False
    return True


def _is_root_allowlisted_subcmd(
    sub: ParsedSubcmd, cur_dir: str, payload: HookPayload, state: GuardState,
    *, is_piped_in: bool, allow_scratch_writes: bool, require_doc_ext: bool, allow_git_commit: bool,
) -> Tuple[bool, str]:
    """Validate a single subcommand against the closed-world root allowlist; return (allowed, new_cur_dir)."""
    sc = sub.raw
    if sub.subshell_opens or sub.subshell_closes:
        return False, cur_dir
    if re.search(r"(?:&>>|&>|>>|>\||>&(?!\d|-)|>(?!&))\s*(?:$|[;|&()])", sub.unquoted):
        return False, cur_dir
    brace_chk = _SIMPLE_PARAM_RE.sub("", sub.unquoted)
    if "{" in brace_chk or "}" in brace_chk:
        return False, cur_dir
    if not _is_root_allowlisted_redirs(sub.redir_targets, cur_dir, payload, state, allow_scratch_writes=allow_scratch_writes, require_doc_ext=require_doc_ext):
        return False, cur_dir

    has_input_redir = sub.has_in_redir
    verb, raw_tok, arg_tokens, arg_uq = sub.verb, sub.raw_verb, list(sub.args), list(sub.arg_uq)
    if sub.unwrap_unv or sub.opaque or not verb or (any(ch in raw_tok for ch in _BAD_VERB_CHARS) and not (verb == "[" and _is_canonical_cmd_path("[", raw_tok)) and not (verb == "cargo" and _is_safe_cargo_bin_path(raw_tok))) or any(
        uq and ("{" in (s_tok := _SIMPLE_PARAM_RE.sub("", t)) or "}" in s_tok) for t, uq in zip(arg_tokens, arg_uq)
    ):
        return False, cur_dir
    if verb == "export" and sub.next_delim in ("&&", ";", "\n") and _is_safe_export_subcmd(sub):
        return True, cur_dir

    is_py_verb, is_canon = bool(_PY_VERB_RE.match(verb)), _is_canonical_cmd_path(verb, raw_tok, cwd=cur_dir, payload=payload)
    if Path(raw_tok).name.lower() == "orchestrator_guard.py":
        if _is_readonly_canonical_guard_invocation(raw_tok, arg_tokens, cur_dir, is_piped_in=is_piped_in, has_input_redir=has_input_redir, cwd_unknown=False):
            return True, cur_dir
    elif is_py_verb and is_canon and arg_tokens:
        ok_py, mode, target, rest = _parse_python_cli(arg_tokens)
        if ok_py and mode == "script" and Path(target).name.lower() == "orchestrator_guard.py":
            if _is_readonly_canonical_guard_invocation(target, rest, cur_dir, is_piped_in=is_piped_in, has_input_redir=has_input_redir, cwd_unknown=False):
                return True, cur_dir
        if (
            allow_git_commit and ok_py and mode == "m" and target == "py_compile"
            and not is_piped_in and not has_input_redir and not sub.redir_targets and not _UNQUOTED_REDIR_OUT_RE.search(sub.unquoted)
            and _is_safe_py_compile_invocation(arg_tokens, cur_dir, payload)
        ):
            return True, cur_dir

    if allow_scratch_writes and is_canon and _is_safe_scratch_shell_subcmd(sc, cur_dir, payload, state, require_doc_ext=require_doc_ext, parsed_sub=sub):
        return True, cur_dir
    if verb == "git" and raw_tok in _CANONICAL_GIT_BINS and not has_input_redir:
        if _is_safe_readonly_git_tokens(arg_tokens, cur_dir, payload) or (allow_git_commit and _is_safe_git_stage_or_commit(arg_tokens, cur_dir, payload)):
            return True, cur_dir
    if _is_declared_eval_command(sc, state, payload, parsed_sub=sub):
        return True, cur_dir
    safe_chain = sub.prec_delim != "||" and sub.next_delim not in ("||", ";")
    if is_canon and safe_chain and _is_test_command(sc, cur_dir=cur_dir, payload=payload, parsed_sub=sub):
        if not _is_guard_plugin_cwd(cur_dir) and not _is_staging_or_tmp_path(_resolve_cmd_target(".", cur_dir), payload):
            if _check_test_runner_args(verb, arg_tokens, cur_dir, payload):
                return True, cur_dir
    if (verb in _ROOT_DEV_META_VERBS or is_py_verb) and is_canon and not is_piped_in and not has_input_redir:
        if (arg_tokens and all(t in _VERSION_HELP_FLAGS for t in arg_tokens)) or (verb == "go" and arg_tokens == ["version"]):
            return True, cur_dir
    if is_canon and safe_chain and (
        (verb in _LINTER_VERBS and _is_safe_linter_subcmd(verb, arg_tokens, cur_dir, payload, is_piped_in=is_piped_in, has_input_redir=has_input_redir, cwd_unknown=False))
        or (verb == "cargo" and _is_safe_cargo_linter_subcmd(arg_tokens, cur_dir, payload, is_piped_in=is_piped_in, has_input_redir=has_input_redir, cwd_unknown=False))
        or (verb == "node" and _is_safe_node_check_subcmd(arg_tokens, cur_dir, payload, is_piped_in=is_piped_in, has_input_redir=has_input_redir, cwd_unknown=False))
    ):
        return True, cur_dir
    if is_canon and (verb in SAFE_READONLY_SHELL_VERBS or verb in _READONLY_VERB_BLOCKED_FLAGS) and _is_safe_readonly_verb_invocation(verb, arg_tokens, arg_uq):
        return True, cur_dir
    if is_canon and verb == "cd":
        new_dir, is_cd_cmd, cd_unv = _advance_effective_cwd(sc, cur_dir, parsed_sub=sub)
        if is_cd_cmd and not cd_unv and not _is_guard_plugin_cwd(new_dir) and not _is_staging_or_tmp_path(new_dir, payload) and _is_within_allowed_roots(new_dir, _allowed_roots(payload)):
            return True, new_dir
    return False, cur_dir


def _is_root_allowlisted_command(
    cmd: str, sub_cmds: List[str], cwd: str, payload: HookPayload, state: GuardState,
    *, allow_scratch_writes: bool = True, require_doc_ext: bool = False, allow_git_commit: bool = True,
    parsed: Optional[ParsedCommand] = None,
) -> bool:
    """Closed-world allowlist for Root orchestrator (and read-only/scratch subagent) run_command."""
    if not cmd or not cmd.strip():
        return True
    p = parsed if parsed is not None else parse_shell_command(cmd)
    if p.has_nul_surr or p.has_ansi_c or p.has_subshell or p.has_heredoc_subst or p.has_unclosed or p.has_cmd_subst or p.has_named_fd or _payload_has_raw_cr(cmd, payload):
        return False
    if "<<" in p.unquoted or "<(" in p.unquoted or ">(" in p.unquoted or not sub_cmds or re.search(
        r"(?:^|[;&|\n({]\s*)(?:(?:if|then|elif|else|do|while|until|time|!)\s+)*(?:function\s+\w+|(?:coproc|case|select)\b)|\b\w+\s*\(\s*\)\s*\{",
        p.unquoted,
    ):
        return False

    use_pipe_meta = [s.raw for s in p.subcmds] == list(sub_cmds)
    iter_subs = p.subcmds if use_pipe_meta else tuple(s for sc in sub_cmds for s in parse_shell_command(sc).subcmds)
    cur_dir = cwd or str(PROJECT_ROOT)
    if (
        "{" not in p.unquoted and "}" not in p.unquoted
        and not _is_guard_plugin_cwd(cur_dir)
        and not _is_staging_or_tmp_path(_resolve_cmd_target(".", cur_dir), payload)
        and _is_declared_eval_command(cmd, state, payload, parsed=p)
    ):
        return True
    for sub in iter_subs:
        allowed_sc, cur_dir = _is_root_allowlisted_subcmd(
            sub, cur_dir, payload, state,
            is_piped_in=(sub.is_piped_in if use_pipe_meta else False),
            allow_scratch_writes=allow_scratch_writes,
            require_doc_ext=require_doc_ext,
            allow_git_commit=allow_git_commit,
        )
        if not allowed_sc:
            return False
    return True


def _is_readonly_subagent_allowlisted_command(
    cmd: str, sub_cmds: List[str], cwd: str, payload: HookPayload, state: GuardState,
    *, allow_scratch_writes: bool = False, parsed: Optional[ParsedCommand] = None,
) -> bool:
    """Closed-world allowlist for strict read-only (scout/verifier/reviewer/judge) and scratch-only (research/council) subagents."""
    return _is_root_allowlisted_command(
        cmd, sub_cmds, cwd, payload, state, allow_scratch_writes=allow_scratch_writes, require_doc_ext=allow_scratch_writes, allow_git_commit=False, parsed=parsed
    )


_SCRATCH_PY_FORBIDDEN_TOKENS = (
    "orchestrator_state", "state.lock", ".agents/.state", ".agents/hooks",
    "hooks.json", "philharmonic_orchestra", "orchestrator_guard", "__import__", "importlib",
)


def _is_under_root(path_str: str, root: Optional[Path]) -> bool:
    if root is None: return False
    try:
        rp = Path(os.path.expanduser(path_str)).resolve()
        return rp == root or root in rp.parents
    except (OSError, ValueError):
        return False


def _is_safe_scratch_python_script_invocation(
    cmd: str, sub_cmds: List[str], cwd: str, payload: HookPayload, state: GuardState, mentions_state: bool,
    *, parsed: Optional[ParsedCommand] = None,
) -> bool:
    """Return True only for a clean python/python3 <script.py> invocation targeting allowed scratch/ paths."""
    try:
        if mentions_state or not cmd or not sub_cmds: return False
        p = parsed if parsed is not None else parse_shell_command(cmd)
        if p.has_nul_surr or p.has_ansi_c or p.has_heredoc_subst or p.has_unclosed or p.has_cmd_subst or p.has_subshell or p.has_named_fd or p.redir_targets or not p.subcmds: return False
        tail_subs = list(p.subcmds)
        while len(tail_subs) > 1 and tail_subs[0].next_delim in ("&&", ";", "\n") and _is_safe_export_subcmd(tail_subs[0]):
            tail_subs.pop(0)
        if len(tail_subs) != 1: return False
        sub = tail_subs[0]
        if bool(_UNQUOTED_REDIR_OUT_RE.search(sub.unquoted)) or "<" in sub.unquoted or any(ch in sub.unquoted for ch in ("$", "`", "{", "}", "*", "?")): return False
        if _is_guard_plugin_cwd(cwd) or _is_under_root(cwd, (PROJECT_ROOT / ".agents" / ".state").resolve()): return False
        if sub.prec_delim not in (None, "&&", ";", "\n") or sub.next_delim or sub.has_in_redir or sub.redir_targets: return False
        is_py = bool(_PY_VERB_RE.fullmatch(sub.verb))
        is_node = sub.verb == "node"
        if sub.unwrap_unv or sub.opaque or not sub.verb or not (is_py or is_node) or _has_shell_path_expansion(sub.raw_verb) or any(ch in sub.raw_verb for ch in ("$", "`", "{", "*", "?")): return False
        arg_tokens = list(sub.args)
        ok_cli, mode, target, _ = _parse_python_cli(arg_tokens) if is_py else _parse_node_cli(arg_tokens)
        if not ok_cli or mode not in (("script",) if is_py else ("script", "check")) or not target or target == "-": return False
        art_raw = payload.get("artifactDirectoryPath")
        res_art = Path(os.path.expanduser(str(art_raw))).resolve() if art_raw else None
        brain_root = res_art.parent if (res_art is not None and res_art.parent.name == "brain") else None
        for tok in arg_tokens:
            if _has_nul_or_surrogate_input(tok) or _has_shell_path_expansion(tok) or any(ch in tok for ch in ("$", "`", "{", "*", "?")): return False
            for cand in ([tok, tok.split("=", 1)[1]] if ("=" in tok and not tok.startswith("=")) else [tok]):
                if not cand: continue
                if _is_guard_plugin_target(cand, cwd, payload=payload) or _is_guard_state_target(cand, payload=payload, cwd=cwd): return False
                resolved_cand = _resolve_cmd_target(cand, cwd)
                cand_norm, res_norm = cand.replace("\\", "/"), resolved_cand.replace("\\", "/")
                under_brain = (
                    "/brain/" in cand_norm or cand_norm.endswith("/brain") or "/brain/" in res_norm or res_norm.endswith("/brain")
                    or (res_art is not None and (_is_under_root(resolved_cand, res_art) or str(res_art).replace("\\", "/") in cand_norm))
                    or (brain_root is not None and (_is_under_root(resolved_cand, brain_root) or str(brain_root).replace("\\", "/") in cand_norm))
                    or (isinstance(art_raw, str) and bool(art_raw) and art_raw.replace("\\", "/") in cand_norm)
                )
                if under_brain and not _is_in_allowed_scratch_dir(resolved_cand, payload, state): return False
        resolved_script = _resolve_cmd_target(target, cwd)
        if _is_in_allowed_scratch_dir(resolved_script, payload, state):
            script_path = Path(resolved_script)
            st = script_path.stat()
            if not stat.S_ISREG(st.st_mode) or st.st_size > 262144 or any(bad in script_path.read_text(encoding="utf-8").lower() for bad in _SCRATCH_PY_FORBIDDEN_TOKENS): return False
        return True
    except (OSError, ValueError, UnicodeError, json.JSONDecodeError):
        return False
