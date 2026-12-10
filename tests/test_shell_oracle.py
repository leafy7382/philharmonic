"""Golden oracle tests comparing guard/shell_tokens.py & guard/shell_targets.py against shfmt --to-json."""
from __future__ import annotations

import json
import os
from pathlib import Path
import random
import sys
from typing import Any, Dict, List

import pytest

ROOT_DIR = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = ROOT_DIR / ".agents" / "plugins" / "philharmonic_orchestra" / "scripts"
TESTS_DIR = Path(__file__).resolve().parent
for _p in (str(SCRIPTS_DIR), str(TESTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from guard.shell_targets import _extract_shell_write_targets  # noqa: E402
from guard.shell_tokens import _is_dangerous_env_assignment, parse_shell_command  # noqa: E402
from shfmt_oracle import (  # noqa: E402
    CURATED_CASES,
    GOLDEN_SNAPSHOT_PATH,
    OracleSummary,
    find_shfmt,
    get_shfmt_version,
    load_golden_snapshot,
    parse_batch_with_shfmt,
    probe_shfmt_operators,
    save_golden_snapshot,
)


def _evaluate_soundness(cmd: str, oracle: OracleSummary) -> List[str]:
    """Check Fail-Closed Soundness Contract S1-S6 against guard parsers; return list of violations."""
    p = parse_shell_command(cmd)
    write_targets, has_unv = _extract_shell_write_targets(cmd, [s.raw for s in p.subcmds], parsed=p)
    violations: List[str] = []

    # S1: Parse error must be caught as unclosed or unverifiable.
    if oracle.parse_error and not (p.has_unclosed or has_unv):
        violations.append("S1: oracle parse_error=True but guard has_unclosed=False and has_unv=False")

    # S2: Every static write redir target must be extracted or command marked unverifiable.
    extracted_targets = set(p.redir_targets) | set(write_targets)
    missing_targets = [t for t in oracle.redir_write_targets if t not in extracted_targets]
    if missing_targets and not has_unv:
        violations.append(f"S2: missing write redir targets {missing_targets!r} with has_unv=False")

    # S3: Dynamic or named-FD write redirs must be marked unverifiable (or static named-FD target extracted).
    if oracle.has_dynamic_write_redir and not has_unv:
        violations.append("S3: oracle has_dynamic_write_redir=True but guard has_unv=False")
    if oracle.has_named_fd_redir and not has_unv:
        named_fd_targets = [t for sc in oracle.subcmds if sc.has_named_fd_redir for t in sc.redir_write_targets]
        if not named_fd_targets or any(t not in extracted_targets for t in named_fd_targets):
            violations.append("S3: oracle has_named_fd_redir=True but guard has_unv=False and target not extracted")

    # S4: Hazardous constructs.
    if oracle.has_cmd_subst and not (p.has_cmd_subst or has_unv):
        violations.append("S4: oracle has_cmd_subst=True but guard has_cmd_subst=False and has_unv=False")
    if oracle.has_proc_subst and not has_unv:
        violations.append("S4: oracle has_proc_subst=True but guard has_unv=False")
    if oracle.has_ansi_c and not (p.has_ansi_c or has_unv):
        violations.append("S4: oracle has_ansi_c=True but guard has_ansi_c=False and has_unv=False")
    if oracle.has_heredoc_cmd_subst and not (p.has_heredoc_subst or p.has_cmd_subst or has_unv):
        violations.append("S4: oracle has_heredoc_cmd_subst=True but guard did not flag heredoc/cmd subst or unv")
    if oracle.has_subshell and not (p.has_subshell or has_unv):
        violations.append("S4: oracle has_subshell=True but guard has_subshell=False and has_unv=False")

    # S5: || operator (when syntax is valid).
    if not oracle.parse_error and oracle.has_or and not (p.has_or or has_unv):
        violations.append("S5: oracle has_or=True but guard has_or=False and has_unv=False")

    # S6: Dangerous env assignment.
    for sc in oracle.subcmds:
        for name, is_app, val in sc.assigns:
            check_val = val if val is not None else "__dynamic__"
            tok = f"{name}{'+=' if is_app else '='}{check_val}"
            if _is_dangerous_env_assignment(tok) and not has_unv:
                violations.append(f"S6: dangerous env assignment {tok!r} not flagged has_unv=True")

    return violations


def _evaluate_exact_parity(cmd: str, oracle: OracleSummary) -> List[str]:
    """Check Exact-Parity Contract for well-behaved POSIX/Bash commands."""
    p = parse_shell_command(cmd)
    mismatches: List[str] = []

    if oracle.parse_error:
        mismatches.append("exact_parity case has oracle parse_error=True")
        return mismatches
    if p.has_unclosed:
        mismatches.append("guard reported has_unclosed=True")

    for attr_p, attr_o in (
        ("has_or", "has_or"),
        ("has_subshell", "has_subshell"),
        ("has_ansi_c", "has_ansi_c"),
        ("has_heredoc_subst", "has_heredoc_cmd_subst"),
    ):
        vp, vo = getattr(p, attr_p), getattr(oracle, attr_o)
        if vp != vo:
            mismatches.append(f"{attr_p}={vp} != oracle.{attr_o}={vo}")

    expected_subst = oracle.has_cmd_subst or oracle.has_proc_subst
    if p.has_cmd_subst != expected_subst:
        mismatches.append(f"has_cmd_subst={p.has_cmd_subst} != oracle cmd/proc subst={expected_subst}")

    if list(p.redir_targets) != list(oracle.redir_write_targets):
        mismatches.append(f"redir_targets={list(p.redir_targets)!r} != oracle={list(oracle.redir_write_targets)!r}")

    if len(p.subcmds) != len(oracle.subcmds):
        mismatches.append(f"len(subcmds)={len(p.subcmds)} != oracle={len(oracle.subcmds)}")
        return mismatches

    for idx, (psub, osub) in enumerate(zip(p.subcmds, oracle.subcmds)):
        if psub.is_piped_in != osub.is_piped_in:
            mismatches.append(f"subcmd[{idx}].is_piped_in={psub.is_piped_in} != oracle={osub.is_piped_in}")
        if psub.has_in_redir != osub.has_in_redir:
            mismatches.append(f"subcmd[{idx}].has_in_redir={psub.has_in_redir} != oracle={osub.has_in_redir}")
        if list(psub.redir_targets) != list(osub.redir_write_targets):
            mismatches.append(
                f"subcmd[{idx}].redir_targets={list(psub.redir_targets)!r} != oracle={list(osub.redir_write_targets)!r}"
            )
        if all(v is not None for _, _, v in osub.assigns):
            o_assigns = [(n, app, v) for n, app, v in osub.assigns]
            p_assigns = [(n, app, v) for n, app, v in psub.env_assigns]
            if p_assigns != o_assigns:
                mismatches.append(f"subcmd[{idx}].env_assigns={p_assigns!r} != oracle={o_assigns!r}")
        if not osub.has_dynamic_word:
            p_words = list(psub.tokens[len(psub.env_assigns) :])
            o_words = [w for w in osub.static_words if w is not None]
            if p_words != o_words:
                mismatches.append(f"subcmd[{idx}].words={p_words!r} != oracle={o_words!r}")

    return mismatches


@pytest.fixture(scope="session", autouse=True)
def _maybe_refresh_golden_on_env() -> None:
    """When SHFMT_UPDATE_GOLDEN=1 and shfmt is available, refresh snapshot before running tests."""
    if os.environ.get("SHFMT_UPDATE_GOLDEN") == "1":
        shfmt_bin = find_shfmt()
        if shfmt_bin:
            records = parse_batch_with_shfmt(CURATED_CASES, shfmt_bin=shfmt_bin)
            save_golden_snapshot(records, GOLDEN_SNAPSHOT_PATH)


@pytest.fixture(scope="session")
def golden_records() -> List[Dict[str, Any]]:
    assert GOLDEN_SNAPSHOT_PATH.is_file(), f"Missing golden snapshot at {GOLDEN_SNAPSHOT_PATH}"
    return load_golden_snapshot(GOLDEN_SNAPSHOT_PATH)


@pytest.fixture(scope="session")
def golden_by_id(golden_records: List[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    return {rec["id"]: rec for rec in golden_records}


# ---------------------------------------------------------------------------
# Offline tests (always run, zero shfmt binary required)
# ---------------------------------------------------------------------------


def test_golden_snapshot_matches_curated_corpus(golden_records: List[Dict[str, Any]]) -> None:
    assert len(golden_records) == len(CURATED_CASES)
    assert not any(c.get("known_gap") for c in CURATED_CASES)
    seen_ids = set()
    for case, rec in zip(CURATED_CASES, golden_records):
        assert rec["id"] not in seen_ids, f"Duplicate id in snapshot: {rec['id']}"
        seen_ids.add(rec["id"])
        for field in ("id", "cmd", "variant", "category", "expect_exact_parity", "known_gap"):
            assert rec[field] == case[field], f"Mismatch on {case['id']}.{field}"
        summary = OracleSummary.from_dict(rec["oracle"])
        assert summary.to_dict() == rec["oracle"]


@pytest.mark.parametrize("case", CURATED_CASES, ids=[c["id"] for c in CURATED_CASES])
def test_oracle_soundness_contract(case: Dict[str, Any], golden_by_id: Dict[str, Dict[str, Any]]) -> None:
    rec = golden_by_id[case["id"]]
    oracle = OracleSummary.from_dict(rec["oracle"])
    violations = _evaluate_soundness(case["cmd"], oracle)
    gap = case.get("known_gap") or ""
    if gap and not gap.startswith("exact_parity:"):
        assert violations, (
            f"Case {case['id']!r} is marked known_gap={gap!r}, "
            "but produced NO soundness violations (if fixed, clear known_gap!)"
        )
    else:
        assert not violations, f"Soundness violations for {case['id']!r} ({case['cmd']!r}): {violations}"


_EXACT_PARITY_CASES = [c for c in CURATED_CASES if c.get("expect_exact_parity")]


@pytest.mark.parametrize("case", _EXACT_PARITY_CASES, ids=[c["id"] for c in _EXACT_PARITY_CASES])
def test_oracle_exact_parity_contract(case: Dict[str, Any], golden_by_id: Dict[str, Dict[str, Any]]) -> None:
    rec = golden_by_id[case["id"]]
    oracle = OracleSummary.from_dict(rec["oracle"])
    mismatches = _evaluate_exact_parity(case["cmd"], oracle)
    if case.get("known_gap"):
        assert mismatches, (
            f"Exact-parity case {case['id']!r} has known_gap={case['known_gap']!r}, "
            "but produced NO mismatches (if fixed, clear known_gap!)"
        )
    else:
        assert not mismatches, f"Exact-parity mismatches for {case['id']!r} ({case['cmd']!r}): {mismatches}"


# ---------------------------------------------------------------------------
# Live shfmt tests (auto-run when shfmt present; clean no-op when absent)
# ---------------------------------------------------------------------------


def test_live_shfmt_operator_probe() -> None:
    shfmt_bin = find_shfmt()
    if shfmt_bin is None:
        assert shfmt_bin is None
    else:
        version = get_shfmt_version(shfmt_bin)
        assert version
        print(f"\n[shfmt] bin={shfmt_bin} version={version}")

        op_maps = probe_shfmt_operators(shfmt_bin)
        assert set(op_maps.keys()) == {"redirect", "binary", "proc_subst"}
        assert {">", ">>", ">|", "&>", "&>>", "<>", ">&", "<", "<&", "<<<", "<<", "<<-"}.issubset(
            set(op_maps["redirect"].values())
        )
        assert {"&&", "||", "|", "|&"}.issubset(set(op_maps["binary"].values()))
        assert {"<(", ">("}.issubset(set(op_maps["proc_subst"].values()))


def test_live_shfmt_snapshot_freshness() -> None:
    shfmt_bin = find_shfmt()
    if shfmt_bin is None:
        assert shfmt_bin is None
    else:
        fresh = parse_batch_with_shfmt(CURATED_CASES, shfmt_bin=shfmt_bin)
        if os.environ.get("SHFMT_UPDATE_GOLDEN") == "1":
            save_golden_snapshot(fresh, GOLDEN_SNAPSHOT_PATH)

        loaded = load_golden_snapshot(GOLDEN_SNAPSHOT_PATH)
        assert loaded == fresh
        expected_text = "".join(json.dumps(r, sort_keys=True, ensure_ascii=True) + "\n" for r in fresh)
        assert GOLDEN_SNAPSHOT_PATH.read_text(encoding="utf-8") == expected_text


def _generate_fuzz_cases(seed: int = 20261210, count: int = 700) -> List[Dict[str, Any]]:
    """Generate deterministic diverse POSIX/Bash shell commands for differential fuzzing."""
    rng = random.Random(seed)
    verbs = ["echo", "cat", "ls", "grep", "wc", "true", "false", "git"]
    safe_args = ["foo", "bar.txt", "-la", "'a > b | c'", '"hello world"', "foo#bar", r'"x\"y"', "src/"]
    write_files = ["out.txt", "sub/log.txt", "/dev/null", '"quoted out.txt"', "a\\ b.txt", "ls", "cat"]
    dyn_targets = ["$OUT_FILE", "${DIR}/out.txt", "out_*.txt", "file[0].txt"]
    bash_redir_ops = [">", ">>", ">|", "2>|", "&>", "&>>", "2>", "2>>", "<>"]
    posix_redir_ops = [">", ">>", ">|", "2>|", "2>", "2>>", "<>"]
    danger_envs = ["LD_PRELOAD=/tmp/x.so", "BASH_ENV=/tmp/e.sh", "GIT_SSH_COMMAND='sh -c id'", "PYTHONPATH=/tmp/p"]
    safe_envs = ["FOO=bar", "LC_ALL=C", "FOO+=baz"]
    named_fds = ["fd", "out_fd", "log2"]

    cases: List[Dict[str, Any]] = []
    for idx in range(count):
        bucket = idx % 14
        variant = "posix" if (bucket in (0, 1, 2) and rng.random() < 0.35) else "bash"

        def _simple_cmd() -> str:
            parts: List[str] = []
            if rng.random() < 0.25:
                parts.append(rng.choice(safe_envs))
            v = rng.choice(verbs)
            if v == "git":
                parts.extend(["git", rng.choice(["status", "diff", "log"]), "-n", "1"])
            else:
                parts.append(v)
                for _ in range(rng.randint(0, 3)):
                    parts.append(rng.choice(safe_args))
            return " ".join(parts)

        if bucket == 0:
            sep = rng.choice([" && ", " || ", " ; ", "\n", " | ", " |& "] if variant == "bash" else [" && ", " || ", " ; ", "\n", " | "])
            cmd = f"{_simple_cmd()}{sep}{_simple_cmd()}"
        elif bucket == 1:
            op = rng.choice(posix_redir_ops if variant == "posix" else bash_redir_ops)
            tgt = rng.choice(write_files)
            style = rng.randrange(5)
            if style == 0:
                cmd = f"{_simple_cmd()} {op} {tgt}"
            elif style == 1:
                cmd = f"{op}{tgt} {_simple_cmd()}"
            elif style == 2:
                cmd = f"{_simple_cmd()}{op}{tgt}"
            elif style == 3:
                cmd = f"{_simple_cmd()} 2>&1 {op} {tgt}"
            else:
                cmd = f"{_simple_cmd()} >| {tgt} | wc -l"
        elif bucket == 2:
            style = rng.randrange(6)
            if style == 0:
                cmd = f"echo 'x > evil.txt || $(id)' # {rng.choice(['comment', 'ok'])}"
            elif style == 1:
                cmd = 'echo "a \\"b\\" > nope.txt" ok'
            elif style == 2:
                cmd = "echo line1 \\\nline2"
            elif style == 3:
                cmd = "echo '' \"\" ok"
            elif style == 4:
                cmd = r"echo hi \>| cat"
            else:
                cmd = 'echo ">" | cat'
        elif bucket == 3:
            if variant == "bash" and rng.random() < 0.55:
                fd = rng.choice(named_fds)
                style = rng.randrange(5)
                if style == 0:
                    cmd = f"echo hi {{{fd}}}>&2"
                elif style == 1:
                    cmd = f"echo hi {{{fd}}}>{rng.choice(write_files)}"
                elif style == 2:
                    cmd = f"echo hi {{{fd}}}>>{rng.choice(write_files)}"
                elif style == 3:
                    cmd = f"echo hi {{{fd}}}>|{rng.choice(write_files)}"
                else:
                    cmd = f"{{{fd}}}>{rng.choice(['&2', '&-', 'out.txt'])} {_simple_cmd()}"
            else:
                cmd = f"{_simple_cmd()} {rng.choice(['>', '>>', '>|', '2>'])} {rng.choice(dyn_targets)}"
        elif bucket == 4:
            if variant == "bash" and rng.random() < 0.4:
                cmd = rng.choice(["cat <(ls -la)", "echo hi > >(cat)", "diff <(echo a) <(echo b)"])
            else:
                cmd = rng.choice(
                    [
                        "echo $(whoami)",
                        'echo "$(date)"',
                        "echo `id`",
                        "echo $(echo x > inner.txt)",
                        'echo `echo "hi"`',
                        "echo `echo 'hi'`",
                        'echo "`echo \\"hi\\"`"',
                        'echo `echo "hi > evil.txt"`',
                        "echo `echo 'a > b'` && ls",
                        "echo `echo hi > inner.txt`",
                        "echo `echo \"a'b\"`",
                    ]
                )
        elif bucket == 5:
            style = rng.randrange(6)
            if style == 0 and variant == "bash":
                cmd = 'cat <<< "hello > nope"'
            elif style == 1:
                delim = rng.choice(["'EOF'", r"\EOF", "-'EOF'"])
                body = "\t$(id)\n" if delim.startswith("-") else "hello $(whoami)\n"
                cmd = f"cat <<{delim}\n{body}EOF\n"
            elif style == 2:
                cmd = "cat <<EOF\nhello $(id)\nEOF\n"
            elif style == 3:
                cmd = "cat <<'EOF1' <<'EOF2'\nbody1 $(id)\nEOF1\nbody2 `id`\nEOF2\n"
            elif style == 4:
                cmd = "cat <<'EOF1' <<EOF2\nbody1\nEOF1\nbody2 $(id)\nEOF2\n"
            else:
                cmd = f"cat <<'EOF1' > {rng.choice(write_files)}\nbody1\nEOF1\n{_simple_cmd()}"
        elif bucket == 6:
            if variant == "bash":
                cmd = rng.choice(
                    [
                        "(cd /tmp && ls)",
                        "(echo hi > sub.txt)",
                        "echo $'a\\nb\\tc'",
                        "echo $((1 + 2 * 3))",
                        "((x = 1 + 2))",
                    ]
                )
            else:
                cmd = "(echo a && echo b)"
        elif bucket == 7:
            env_tok = rng.choice(danger_envs)
            style = rng.randrange(7)
            if style == 0:
                cmd = f"{env_tok} ls"
            elif style == 1:
                cmd = f"FOO=1 {env_tok} git status"
            elif style == 2:
                cmd = f"export {env_tok}"
            elif style == 3:
                cmd = f"echo ok && {env_tok} ls"
            elif style == 4:
                cmd = f"declare -x {env_tok}"
            elif style == 5:
                cmd = f"{env_tok} FOO=1 ls"
            else:
                cmd = f"env {env_tok} FOO=1 ls"
        elif bucket == 8:
            # Interleaved redirections + environment assignments + command
            env_tok = rng.choice(danger_envs + safe_envs)
            op = rng.choice([">", ">>", ">|", "2>"])
            tgt = rng.choice(write_files)
            style = rng.randrange(5)
            if style == 0:
                cmd = f"{op}{tgt} {env_tok} ls"
            elif style == 1:
                cmd = f"FOO=1 {op}{tgt} {env_tok} ls"
            elif style == 2:
                cmd = f"{env_tok} {op}{tgt} git status"
            elif style == 3:
                cmd = f"2>&1 {env_tok} ls {op} {tgt}"
            else:
                cmd = f"<in.txt {env_tok} {op}{tgt} cat"
        elif bucket == 9:
            # Valid while / until / for / if / case / brace / func compound commands
            tgt = rng.choice(write_files)
            cmd = rng.choice(
                [
                    "if true; then echo ok; else echo no; fi",
                    "if true; then echo a; elif false; then echo b; fi",
                    f"if true; then echo ok > {tgt}; fi",
                    "while true; do echo ok; done",
                    f"while read -r line; do echo \"$line\" >| {tgt}; done < in.txt",
                    "until false; do echo ok; done",
                    'for x in a b; do echo "$x"; done',
                    'for x do echo "$x"; done',
                    'for ((i=0;i<2;i++)); do echo "$i"; done',
                    f"for x in a b; do {rng.choice(danger_envs)} ls; done",
                    'case "$x" in a) echo 1;; *) echo 2;; esac',
                    "{ echo a; echo b; }",
                    f"{{ echo a; }} > {tgt}",
                    "fn() { echo hi; }",
                    "while true; do if false; then echo a; fi; done",
                ]
            )
        elif bucket == 10:
            # Noclobber >| variants & edge-case operator combos
            tgt = rng.choice(write_files)
            cmd = rng.choice(
                [
                    f"echo hi >| {tgt}",
                    f"echo hi 2>| {tgt}",
                    f"echo hi >|{tgt} && ls",
                    f"echo hi >|{tgt} || echo fallback",
                    f"echo hi >|& {tgt}",
                    f"echo hi >>| {tgt}",
                    f"echo hi >|| {tgt}",
                    f"echo hi <>| {tgt}",
                    f"echo hi >&| {tgt}",
                ]
            )
        elif bucket == 11:
            # Compound parse errors (unclosed / mismatched / stray closers)
            cmd = rng.choice(
                [
                    "if true; then echo ok",
                    "if true; then echo ok; else echo no",
                    "if true; then if false; then echo a; fi",
                    "if true; fi",
                    "while true; do echo ok",
                    "while true; done",
                    "until false; do echo ok",
                    'for x in a b; do echo "$x"',
                    "for x in a b; done",
                    "if true; then echo ok; done",
                    "while true; do echo ok; fi",
                    "echo ok; fi",
                    "echo ok; done",
                    "{ echo a",
                    "{ echo a }",
                    "echo a; }",
                    'case "$x" in a) echo 1;;',
                    "echo ok; esac",
                ]
            )
        elif bucket == 12:
            # Backticks with embedded quotes, nested substitutions, and redirs
            tgt = rng.choice(write_files)
            cmd = rng.choice(
                [
                    f'echo `echo "a"` > {tgt}',
                    f"echo `echo 'a'` >| {tgt}",
                    'echo "`echo \\"nested\\"`" && ls',
                    "echo `echo 'unclosed` && ls",
                    f"echo `echo 'hi' > {tgt}`",
                    "echo `cat <<EOF\n$(id)\nEOF\n`",
                    f"FOO=`echo hi` {rng.choice(danger_envs)} ls",
                ]
            )
        else:
            # Lexer / syntax / multi-heredoc parse errors
            cmd = rng.choice(
                [
                    'echo "unclosed',
                    "echo 'unclosed",
                    "echo $(unclosed",
                    "cat <<EOF\nno end",
                    "cat <<EOF1 <<EOF2\nbody1\nEOF1\nmissing_end",
                    "(echo a",
                    "echo hi >",
                    "echo hi >>",
                    "echo hi >|",
                    "echo hi > ; ls",
                    "echo hi |",
                    "echo hi &&",
                    "echo hi ||",
                    "| echo hi",
                    "&& echo hi",
                    "; echo hi",
                    "echo hi ;; echo bye",
                ]
            )

        cases.append(
            {
                "id": f"fuzz_{idx:03d}_b{bucket}",
                "cmd": cmd,
                "variant": variant,
                "category": f"fuzz_b{bucket}",
            }
        )
    return cases


def test_live_shfmt_seeded_differential_fuzz() -> None:
    shfmt_bin = find_shfmt()
    if shfmt_bin is None:
        assert shfmt_bin is None
    else:
        fuzz_cases = _generate_fuzz_cases(seed=20261210, count=700)
        assert len(fuzz_cases) >= 500
        parsed_cases = parse_batch_with_shfmt(fuzz_cases, shfmt_bin=shfmt_bin)
        assert len(parsed_cases) == len(fuzz_cases)

        failures: List[str] = []
        for rec in parsed_cases:
            oracle = OracleSummary.from_dict(rec["oracle"])
            violations = _evaluate_soundness(rec["cmd"], oracle)
            if violations:
                failures.append(f"{rec['id']} ({rec['variant']}): {rec['cmd']!r} -> {violations}")

        assert not failures, "Fuzz soundness failures:\n" + "\n".join(failures[:20])
