"""Shell lexing, redirection extraction, wrapper unwrapping, and eval inspection."""
from __future__ import annotations

from functools import lru_cache
import os
from pathlib import Path
import re
import sys
from typing import Dict, FrozenSet, Iterator, List, NamedTuple, Optional, Sequence, Tuple

from guard.types import GuardState, HookPayload

from guard.constants import PROJECT_ROOT, TEST_CMD_START_RE, TRIVIAL_EVAL_CMD_RE, TRIVIAL_TEST_FLAG_RE
from guard.identity import _resolved_workspace_paths
from guard.path_guards import _is_artifact_path, _is_guard_plugin_cwd, _is_staging_or_tmp_path, _resolve_cmd_target, _sanitize_decoded_shell_token

SAFE_XARGS_READONLY_CMDS = frozenset({"grep", "egrep", "fgrep", "rg", "wc", "cat", "head", "tail", "ls", "stat", "file", "echo", "printf", "basename", "dirname", "md5sum", "sha256sum", "sha1sum", "cksum", "du", "realpath", "readlink"})
SAFE_READONLY_SHELL_VERBS = frozenset({"ls", "dir", "vdir", "pwd", "echo", "cat", "tac", "nl", "head", "tail", "wc", "grep", "egrep", "fgrep", "zgrep", "stat", "file", "basename", "dirname", "realpath", "readlink", "md5sum", "sha1sum", "sha256sum", "sha512sum", "cksum", "sum", "du", "df", "id", "whoami", "uname", "date", "which", "type", "true", "false", ":", "cut", "tr", "paste", "comm", "diff", "cmp", "rev", "fold", "fmt", "expand", "unexpand", "column", "strings", "od", "hexdump", "jq", "sleep", "printenv", "hostname", "uptime", "nproc", "getconf", "seq", "expr"})
_SHELL_WRAPPER_VERBS = frozenset({"sh", "bash", "dash", "zsh", "ksh", "ash", "csh", "tcsh", "fish", "mksh", "rbash", "eval", "source", "."})
_UNVERIFIABLE_WRAPPERS = frozenset({"flock", "script", "stdbuf", "parallel", "busybox", "strace", "ltrace", "chrt", "ionice", "taskset", "unshare", "nsenter", "chroot", "watch", "prlimit", "setarch", "linux32", "linux64", "numactl", "setsid", "ed", "ex", "uvx"})
_OPAQUE_EXEC_VERBS = _UNVERIFIABLE_WRAPPERS | {"bun", "deno", "expect", "tclsh", "wish", "rscript", "julia", "pwsh", "sqlite3"}
_SAFE_NPX_RUNNERS = frozenset({"jest", "vitest", "mocha", "ava", "tap", "playwright", "tsc", "pyright", "mypy"})
_DANGEROUS_ENV_VARS = frozenset({"GCONV_PATH", "HOSTALIASES", "LOCPATH", "NLSPATH", "ENV", "BASH_ENV", "CDPATH", "IFS", "PROMPT_COMMAND", "PS4", "FPATH", "ZDOTDIR", "SHELL", "PATH", "GLOBIGNORE", "GIT_EXTERNAL_DIFF", "GIT_EXEC_PATH", "GIT_TEMPLATE_DIR", "GIT_CONFIG", "GIT_CONFIG_PARAMETERS", "GIT_CONFIG_COUNT", "GIT_CONFIG_SYSTEM", "GIT_CONFIG_GLOBAL", "GIT_SSH", "GIT_SSH_COMMAND", "GIT_ASKPASS", "SSH_ASKPASS", "GIT_PROXY_COMMAND", "GIT_UPLOAD_PACK", "GIT_RECEIVE_PACK", "GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE", "GIT_OBJECT_DIRECTORY", "GIT_ALTERNATE_OBJECT_DIRECTORIES", "GIT_COMMON_DIR", "GIT_SSL_NO_VERIFY", "GIT_SSL_CAINFO", "GIT_SSL_CAPATH", "CURL_CA_BUNDLE", "SSL_CERT_FILE", "SSL_CERT_DIR", "GIT_ALLOW_PROTOCOL", "GNUPGHOME", "SSLKEYLOGFILE", "HTTPS_PROXY", "HTTP_PROXY", "ALL_PROXY", "NO_PROXY", "https_proxy", "http_proxy", "all_proxy", "EDITOR", "VISUAL", "PYTHONSTARTUP", "PYTHONHOME", "PYTHONEXECUTABLE", "PYTHONUSERBASE", "PYTHONINSPECT", "PYTHONWARNINGS", "PYTHONBREAKPOINT", "PYTHONCOERCECLOCALE", "PYTHONDEVMODE", "PYTHONMALLOC", "PYTHONPYCACHEPREFIX", "PERL5LIB", "PERLLIB", "PERL5OPT", "RUBYLIB", "RUBYOPT", "NODE_OPTIONS", "NODE_PATH", "AWKPATH", "AWKLIBPATH", "LUA_PATH", "LUA_CPATH", "HOME", "XDG_CONFIG_HOME", "XDG_DATA_HOME", "XDG_CACHE_HOME", "GIT_CONFIG_NOSYSTEM", "GIT_ATTR_SOURCE", "GIT_GRAFT_FILE", "GIT_NOTES_REF", "GIT_REPLACE_REF_BASE", "HISTFILE", "LESSOPEN", "LESSCLOSE", "MANPAGER", "BROWSER", "TMPDIR", "PYTEST_ADDOPTS", "PYTEST_PLUGINS", "GOFLAGS", "GOENV", "CC", "CXX", "LD", "AR", "AS", "RUSTC", "RUSTC_WRAPPER", "RUSTC_WORKSPACE_WRAPPER", "RUSTFLAGS", "RUSTDOCFLAGS", "CARGO_HOME", "CARGO_BUILD_RUSTC", "CARGO_BUILD_RUSTC_WRAPPER", "CARGO_BUILD_RUSTC_WORKSPACE_WRAPPER", "CARGO_TARGET_DIR", "CARGO_ENCODED_RUSTFLAGS", "RIPGREP_CONFIG_PATH", "PYLINTRC", "MYPY_CACHE_DIR", "RUFF_CACHE_DIR", "TOX_OVERRIDE", "TOX_CONF", "TOX_WORK_DIR"})
_DANGEROUS_ENV_PREFIXES = ("LD_", "DYLD_", "GIT_TRACE", "LUA_INIT", "NPM_CONFIG_", "YARN_", "PNPM_", "CARGO_TARGET_", "CARGO_REGISTRIES_", "CARGO_ALIAS_", "UV_", "PIP_", "POETRY_", "PIPENV_", "PYTEST_", "TOX_")
_SAFE_SYS_PATH_DIRS = frozenset({"/usr/local/bin", "/usr/local/sbin", "/usr/bin", "/usr/sbin", "/bin", "/sbin", "/snap/bin", "/usr/local/go/bin", "/opt/homebrew/bin", "/opt/homebrew/sbin", "/home/linuxbrew/.linuxbrew/bin"})
_SAFE_USER_PATH_SUFFIX_RE = re.compile(r"^(?:\.cargo/bin|\.local/bin|\.volta/bin|\.asdf/shims|\.mise/shims|\.rustup/toolchains/[A-Za-z0-9._-]+/bin|\.nvm/versions/node/[A-Za-z0-9._-]+/bin)$")
_SAFE_HOME_PREFIX_RE = re.compile(r"^(?:\$HOME|\$\{HOME\}|~|/root|/(?:home|Users)/[A-Za-z0-9._-]+)/(.+)$")
_SAFE_PATH_REFS = frozenset({"$PATH", "${PATH}"})
_SAFE_EXPORT_ENV_VARS = frozenset({"NO_COLOR", "CI", "CLICOLOR", "CLICOLOR_FORCE", "FORCE_COLOR", "TERM", "COLORTERM", "RUST_BACKTRACE", "RUST_LOG", "RUST_LOG_STYLE", "RUST_MIN_STACK", "CARGO_BUILD_JOBS", "CARGO_INCREMENTAL", "CARGO_NET_OFFLINE", "CARGO_NET_RETRY", "CARGO_HTTP_DEBUG", "NEXTEST_SHOW_PROGRESS", "NEXTEST_HIDE_PROGRESS_BAR", "NEXTEST_STATUS_LEVEL", "NEXTEST_FINAL_STATUS_LEVEL", "NEXTEST_NO_FAIL_FAST", "NEXTEST_COLOR", "NODE_ENV", "TZ", "LC_ALL", "LANG", "PYTHONUNBUFFERED"})
_SAFE_EXPORT_ENV_PREFIXES = ("CARGO_TERM_", "RUST_TEST_")
_SAFE_EXPORT_SCALAR_RE = re.compile(r"^[A-Za-z0-9._:,/@+= -]*$")
_NODE_CHECK_SAFE_FLAGS = frozenset({"--no-warnings", "--experimental-strip-types", "--experimental-vm-modules", "--enable-source-maps"})
_NODE_SAFE_INPUT_TYPES = frozenset({"module", "commonjs"})
_SAFE_GIT_EDITOR_VALS = frozenset({"", "true", "/bin/true", "/usr/bin/true", ":", "false", "/bin/false"})
_SAFE_PAGER_VALS = frozenset({"", "cat", "/bin/cat", "/usr/bin/cat", "true", "/bin/true", "/usr/bin/true", ":"})
_TOKEN_REDIR_OP_RE = re.compile(r"(?:&>>|&>|>>|>\||>&|<<<|<<-|<<|<>|<&|<(?!\()|>(?!\())")
_NAMED_FD_PREFIX_RE = re.compile(r"\{[A-Za-z_][A-Za-z0-9_]*(?:\[[^\]\s]+\])?\}")
_SHELL_MASKING_TAIL_RE = re.compile(r"^\s*(?:[A-Za-z_][A-Za-z0-9_]*\+?=\S+\s+)*(?:(?:(?:/(?:usr/)?bin/)?(?:true|echo|printf|cat|pwd|ls|sleep)|exit(?:\s+0)?)\b|:(?=$|\s))", re.I)
_LEADING_GROUPING_WORDS = frozenset({"(", "{", "!", "if", "while", "until", "then", "do", "else", "elif", "coproc"})
_TRAILING_GROUPING_TOKENS = frozenset({")", "}"})
_STANDALONE_END_WORDS = frozenset({"fi", "done", "esac"})
_PY_VERB_RE = re.compile(r"^(?:python(?:\d+(?:\.\d+)*)?|pypy(?:\d+(?:\.\d+)*)?)$")
_VENV_RUNNER_BIN_RE = re.compile(r"^(?:python|python3(?:\.\d+)?|pytest)$")
_VENV_DIR_NAMES = frozenset({".venv", "venv", ".local"})
_MUTATING_EVAL_VERBS = frozenset({"rm", "unlink", "shred", "mv", "cp", "tee", "touch", "truncate", "dd", "patch", "install", "ln", "chmod", "chown", "chgrp", "mkdir", "rmdir", "rsync", "split", "csplit", "link", "mktemp", "mkfifo", "mknod", "wget", "dos2unix", "unix2dos", "fallocate", "sponge", "tar", "unzip", "xargs"})
_INTERPRETER_EVAL_RE = re.compile(r"^(?:[gmn]?awk|sed|(?:perl|node|ruby|php|lua)(?:\d+(?:\.\d+)*)?)$")
_UNQUOTED_REDIR_OUT_RE = re.compile(r"(?:^|[^<])(?:[0-9]*>(?!&\d|\s*/dev/null(?=$|[\s;|&)]))|&>|>>|>\|)")
_TEST_FILE_UNARY_OPS = frozenset({"-e", "-d", "-f", "-L", "-h", "-s", "-r", "-w", "-x"})
_TRIVIAL_DU_FLAGS = frozenset({"--help", "--version", "-V"})


def _read_quoted_span(text: str, i: int) -> Tuple[str, int, bool]:
    """Read a $'...', '...', or "..." span starting at text[i]; return (decoded, next_idx, closed)."""
    n = len(text)
    if text[i : i + 2] == "$'":
        j = i + 2
        while j < n and text[j] != "'":
            j += 2 if (text[j] == "\\" and j + 1 < n) else 1
        return text[i + 2 : j], (j + 1 if j < n else n), j < n
    q, j, chars = text[i], i + 1, []
    while j < n and text[j] != q:
        if q == '"' and text[j] == "\\" and j + 1 < n and text[j + 1] in ('"', "\\", "$", "`", "\n"):
            if text[j + 1] != "\n": chars.append(text[j + 1])
            j += 2
        else:
            chars.append(text[j])
            j += 1
    return "".join(chars), (j + 1 if j < n else n), j < n


def _iter_shell_spans(text: str) -> Iterator[Tuple[str, int, int, bool]]:
    """Yield (kind, start, end, closed) across shell text; kind in {'esc','ansi','sq','dq','raw'}."""
    i, n = 0, len(text)
    while i < n:
        ch = text[i]
        if ch == "\\":
            yield "esc", i, min(n, i + 2), i + 1 < n
            i += 2
        elif text[i : i + 2] == "$'" or ch in ("'", '"'):
            _, end, closed = _read_quoted_span(text, i)
            yield ("ansi" if text[i] == "$" else ("sq" if ch == "'" else "dq")), i, end, closed
            i = end
        else:
            j = i + 1
            while j < n and (text[j] not in "\\'\"$" or (text[j] == "$" and (j + 1 >= n or text[j + 1] != "'"))):
                j += 1
            yield "raw", i, j, True
            i = j


def _fold_shell_line_continuations(text: str) -> str:
    """Fold unquoted and double-quoted shell \\\n line continuations while preserving '...' and $'...' verbatim."""
    if not text or "\\\n" not in text: return text
    return "".join(
        (re.sub(r"(?<!\\)((?:\\\\)*)\\\n", r"\1", text[s:e]) if k == "dq" else text[s:e])
        for k, s, e, _ in _iter_shell_spans(text)
        if not (k == "esc" and s + 1 < len(text) and text[s + 1] == "\n")
    )


_ANSI_NUL_SURR_RE = re.compile(
    r"(?<!\\)(?:\\\\)*\\(?:000|0{1,3}(?![0-7])|x00|x0(?![0-9a-fA-F])|u0000|u0{1,3}(?![0-9a-fA-F])|U00000000|U0{1,7}(?![0-9a-fA-F])|u[dD][89a-fA-F][0-9a-fA-F]{2}|U0{0,4}[dD][89a-fA-F][0-9a-fA-F]{2}|c[@ ])"
)


def _has_nul_or_surrogate_input(text: str) -> bool:
    """Return True if text contains raw NUL, lone UTF-16 surrogates, or ANSI-C NUL/surrogate escapes."""
    if not text: return False
    if not isinstance(text, str) or "\x00" in text or any(0xD800 <= ord(ch) <= 0xDFFF for ch in text): return True
    if "$" not in text or "'" not in text: return False
    folded = _fold_shell_line_continuations(text)
    return any(bool(_ANSI_NUL_SURR_RE.search(folded[s + 2 : e])) for kind, s, e, _ in _iter_shell_spans(folded) if kind == "ansi")


def _payload_has_raw_cr(cmd: str, payload: Optional[HookPayload]) -> bool:
    if not isinstance(payload, dict) or not isinstance(tc := payload.get("toolCall"), dict) or not isinstance(ar := tc.get("args"), dict): return False
    return isinstance(rc := ar.get("CommandLine"), str) and "\r" in rc and (not cmd or rc.strip() == cmd.strip())


def _preprocess_shell_heredocs_and_comments(cmd: str) -> Tuple[str, bool, bool]:
    """Strip unquoted shell comments and heredoc bodies, returning (cleaned_cmd, has_heredoc_cmd_subst, has_unclosed_syntax)."""
    if not cmd: return "", False, False
    out, pending, has_h_subst, has_unclosed, in_dq, i, n = [], [], False, ("\r" in cmd), False, 0, len(cmd)
    while i < n:
        ch = cmd[i]
        if ch == "\\":
            if i + 1 < n and cmd[i + 1] == "\n":
                i += 2
                continue
            has_unclosed = has_unclosed or (i + 1 >= n)
            out.append(cmd[i : i + 2])
            i += 2
        elif not in_dq and (cmd[i : i + 2] == "$'" or ch == "'"):
            _, end, closed = _read_quoted_span(cmd, i)
            has_unclosed = has_unclosed or not closed
            out.append(cmd[i:end])
            i = end
        elif ch == '"':
            in_dq = not in_dq
            out.append(ch)
            i += 1
        elif not in_dq and ch == "#" and (not out or out[-1] in " \t\n;|&()"):
            while i < n and cmd[i] != "\n":
                i += 1
        elif not in_dq and cmd[i : i + 3] == "<<<":
            out.append("<<<")
            i += 3
        elif not in_dq and cmd[i : i + 2] == "<<":
            out.append("<<")
            i += 2
            strip_tabs = i < n and cmd[i] == "-"
            if strip_tabs:
                out.append("-")
                i += 1
            while i < n and cmd[i] in " \t":
                out.append(cmd[i])
                i += 1
            dparts, was_q, bad_d = [], False, False
            while i < n and cmd[i] not in " \t\n;|&()<>":
                if cmd[i] == "\\" and i + 1 < n:
                    was_q = True
                    dparts.append(cmd[i + 1])
                    out.append(cmd[i : i + 2])
                    i += 2
                elif cmd[i : i + 2] == "$'" or cmd[i] in ("'", '"'):
                    dec, end, closed = _read_quoted_span(cmd, i)
                    was_q = True
                    bad_d = bad_d or not closed
                    dparts.append(dec)
                    out.append(cmd[i:end])
                    i = end
                else:
                    dparts.append(cmd[i])
                    out.append(cmd[i])
                    i += 1
            delim = "".join(dparts)
            if bad_d or not delim or (not was_q and ("$" in delim or "`" in delim)):
                has_unclosed = True
            else:
                if not was_q:
                    has_h_subst = True
                pending.append((delim, strip_tabs))
        elif not in_dq and ch == "\n":
            out.append("\n")
            i += 1
            for delim, strip_tabs in pending:
                matched = False
                while i < n:
                    le = cmd.find("\n", i)
                    raw_line, i = (cmd[i:], n) if le == -1 else (cmd[i:le], le + 1)
                    if (raw_line.lstrip("\t") if strip_tabs else raw_line) == delim:
                        matched = True
                        break
                has_unclosed = has_unclosed or not matched
            pending.clear()
        else:
            out.append(ch)
            i += 1
    return "".join(out), has_h_subst, has_unclosed or in_dq or bool(pending)


def _split_shell_commands(cmd: str) -> List[str]:
    return [s.raw for s in parse_shell_command(cmd).subcmds] if cmd else []


def _split_shell_tokens_raw_with_meta(text: str, *, _preprocessed: bool = False) -> List[Tuple[str, bool, bool]]:
    """Lex a shell string into (dequoted_token, is_unquoted_redir_op, is_unquoted_token) tuples."""
    if not _preprocessed: text = _fold_shell_line_continuations(_preprocess_shell_heredocs_and_comments(text)[0])
    if not text: return []
    tokens: List[Tuple[str, bool, bool]] = []
    current: List[str] = []
    has_token, saw_quote, i, n = False, False, 0, len(text)

    def _flush() -> None:
        nonlocal current, has_token, saw_quote
        if has_token:
            tokens.append((_sanitize_decoded_shell_token("".join(current)), False, not saw_quote))
            current, has_token, saw_quote = [], False, False

    while i < n:
        ch = text[i]
        if ch in " \t\n":
            _flush()
        elif ch == "\\" and i + 1 < n:
            if text[i + 1] != "\n":
                saw_quote = has_token = True
                current.append(text[i + 1])
            i += 2
            continue
        elif text[i : i + 2] == "$'" or ch in ("'", '"'):
            dec, i, _ = _read_quoted_span(text, i)
            current.append(dec)
            has_token = saw_quote = True
            continue
        elif ch in ("$", "<", ">") and i + 1 < n and text[i + 1] == "(":
            current.append(ch + "(")
            has_token, i = True, i + 2
            continue
        elif ch in ("(", ")"):
            _flush()
            tokens.append((ch, False, True))
        elif not has_token and ((ch in ("{", "}") and (i + 1 >= n or text[i + 1] in " \t\n()")) or (ch == "!" and (i + 1 >= n or text[i + 1] in " \t\n({"))):
            tokens.append((ch, False, True))
        elif ((ch in (">", "<") and not (i + 1 < n and text[i + 1] == "(")) or (ch == "&" and i + 1 < n and text[i + 1] == ">")) and (m_op := _TOKEN_REDIR_OP_RE.match(text, i)):
            op = m_op.group(0)
            prefix = "".join(current) if (has_token and not saw_quote and current) else ""
            if prefix and not op.startswith("&") and (prefix.isdigit() or _NAMED_FD_PREFIX_RE.fullmatch(prefix)):
                op, current, has_token, saw_quote = prefix + op, [], False, False
            else:
                _flush()
            tokens.append((op, True, True))
            i = m_op.end()
            continue
        else:
            current.append(ch)
            has_token = True
        i += 1
    _flush()
    return tokens


def _extract_redir_targets_from_raw(raw: List[Tuple[str, bool, bool]]) -> Tuple[str, ...]:
    targets: List[str] = []
    for idx, (op, is_redir, _) in enumerate(raw):
        if not is_redir or ">" not in op or idx + 1 >= len(raw): continue
        sink, sink_redir, sink_uq = raw[idx + 1]
        if sink_redir: continue
        is_fd_dup = op.endswith(">&") and sink_uq and (sink.isdigit() or sink == "-" or (sink.endswith("-") and sink[:-1].isdigit()))
        if not is_fd_dup and sink and sink != "/dev/null" and not (sink_uq and sink in {"&1", "&2"}): targets.append(sink)
    return tuple(targets)


def _extract_shell_redir_targets(cmd: str) -> List[str]:
    """Extract write targets from unquoted shell redirections (>, >>, >|, &>, N>)."""
    return list(parse_shell_command(cmd).redir_targets) if cmd else []


def _strip_redir_tokens_with_meta(raw_tokens: List[Tuple[str, bool, bool]]) -> Tuple[List[str], List[bool]]:
    cleaned, unquoted, skip_next = [], [], False
    for tok, is_redir, is_unquoted in raw_tokens:
        if skip_next:
            skip_next = False
        elif is_redir:
            skip_next = True
        else:
            cleaned.append(tok)
            unquoted.append(is_unquoted)
    return cleaned, unquoted


def _parse_leading_env_assignments(cmd: str) -> Tuple[List[Tuple[str, bool, str]], str]:
    """Parse leading shell KEY=VAL / KEY+=VAL assignments in a quote-aware manner."""
    assignments, i, n = [], 0, len(cmd)
    while i < n:
        while i < n and cmd[i] in " \t\n":
            i += 1
        if not (m := re.match(r"([A-Za-z_][A-Za-z0-9_]*)(\+?=)", cmd[i:])):
            break
        key, is_append, val_chars, i = m.group(1), m.group(2) == "+=", [], i + m.end()
        while i < n and cmd[i] not in " \t\n;|&<>()":
            if cmd[i : i + 2] == "$'" or cmd[i] in ("'", '"'):
                dec, i, _ = _read_quoted_span(cmd, i)
                val_chars.append(dec)
            elif cmd[i] == "\\" and i + 1 < n:
                if cmd[i + 1] != "\n":
                    val_chars.append(cmd[i + 1])
                i += 2
            else:
                val_chars.append(cmd[i])
                i += 1
        assignments.append((key, is_append, "".join(val_chars)))
    return assignments, cmd[i:].strip()


def _strip_leading_env_assignments(cmd: str) -> str:
    return _parse_leading_env_assignments(_fold_shell_line_continuations(cmd))[1] if cmd else ""


def _is_safe_path_segment(seg: str) -> bool:
    """Return True if a single colon-delimited PATH segment is a safe system, toolchain, or $PATH entry."""
    if not seg or ".." in seg or any(ch in seg for ch in "\x00\r\n\t *?[]`<>|&;()"):
        return False
    if seg in _SAFE_PATH_REFS:
        return True
    norm_seg = seg.rstrip("/")
    if norm_seg in _SAFE_SYS_PATH_DIRS:
        return True
    if norm_seg.startswith("/"):
        try:
            res_seg, proj, tmp = Path(norm_seg).resolve(), PROJECT_ROOT.resolve(), Path("/tmp").resolve()
            if res_seg == tmp or tmp in res_seg.parents or res_seg == proj or proj in res_seg.parents:
                return False
        except (OSError, ValueError):
            return False
    if m := _SAFE_HOME_PREFIX_RE.fullmatch(norm_seg):
        return bool(_SAFE_USER_PATH_SUFFIX_RE.fullmatch(m.group(1)))
    try:
        home_str = str(Path.home().resolve()).rstrip("/")
    except (OSError, RuntimeError, ValueError):
        return False
    if home_str and not home_str.startswith("/tmp") and norm_seg.startswith(home_str + "/"):
        return bool(_SAFE_USER_PATH_SUFFIX_RE.fullmatch(norm_seg[len(home_str) + 1 :]))
    return False


def _is_safe_path_env_val(val: str) -> bool:
    """Return True iff PATH assignment value only references safe system/toolchain bin dirs and $PATH."""
    if not val or _has_nul_or_surrogate_input(val):
        return False
    cleaned = val.replace("${PATH:-}", "$PATH")
    for suf in ("${PATH:+:$PATH}", "${PATH:+:${PATH}}"):
        if cleaned.endswith(suf):
            cleaned = cleaned[: -len(suf)]
            break
    for pre in ("${PATH:+$PATH:}", "${PATH:+${PATH}:}"):
        if cleaned.startswith(pre):
            cleaned = cleaned[len(pre) :]
            break
    return bool(cleaned) and all(_is_safe_path_segment(seg) for seg in cleaned.split(":"))


def _is_safe_cargo_bin_path(raw_tok: str) -> bool:
    """Return True if raw_tok is a safe user-toolchain ~/.cargo/bin/cargo executable path."""
    return bool(raw_tok and "/" in raw_tok and raw_tok.endswith("/.cargo/bin/cargo") and _is_safe_path_segment(raw_tok[: -len("/cargo")]))


def _is_dangerous_env_assignment(tok: str) -> bool:
    """Return True if a KEY=VAL or KEY+=VAL assignment injects preload/shell/git/interpreter code-exec risk."""
    name, eq, val = tok.partition("=")
    if not eq:
        return False
    is_append = name.endswith("+")
    name = name[:-1] if is_append else name
    if name.startswith("BASH_FUNC_"):
        return True
    if not name or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name):
        return False
    upper = name.upper()
    if is_append and (name in _DANGEROUS_ENV_VARS or upper in _DANGEROUS_ENV_VARS or upper.startswith(_DANGEROUS_ENV_PREFIXES) or name in {"PYTHONPATH", "GIT_EDITOR", "GIT_SEQUENCE_EDITOR", "GIT_PAGER", "PAGER"}):
        return True
    if name in {"GIT_EDITOR", "GIT_SEQUENCE_EDITOR"}:
        return val not in _SAFE_GIT_EDITOR_VALS
    if name in {"GIT_PAGER", "PAGER"}:
        return val not in _SAFE_PAGER_VALS
    if name == "PATH":
        return not _is_safe_path_env_val(val)
    return any(seg not in {"", "."} for seg in val.split(":")) if name == "PYTHONPATH" else (upper.startswith(_DANGEROUS_ENV_PREFIXES) or name in _DANGEROUS_ENV_VARS or upper in _DANGEROUS_ENV_VARS)


def _is_safe_export_subcmd(sub: ParsedSubcmd) -> bool:
    """Return True if sub is a clean `export VAR=val ...` setting only safe PATH or toolchain/CI scalar env vars."""
    if (
        sub.verb != "export" or not _is_canonical_cmd_path("export", sub.raw_verb)
        or sub.unwrap_unv or sub.opaque or sub.has_in_redir or sub.redir_targets or sub.has_named_fd
        or sub.is_piped_in or sub.subshell_opens or sub.subshell_closes
    ):
        return False
    args = list(sub.args[1:] if (sub.args and sub.args[0] == "--") else sub.args)
    if not args:
        return False
    for tok in args:
        name, eq, val = tok.partition("=")
        if not eq or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name):
            return False
        if name == "PATH":
            if not _is_safe_path_env_val(val):
                return False
        elif (
            (name not in _SAFE_EXPORT_ENV_VARS and not name.startswith(_SAFE_EXPORT_ENV_PREFIXES))
            or _is_dangerous_env_assignment(tok)
            or not _SAFE_EXPORT_SCALAR_RE.fullmatch(val)
        ):
            return False
    return True


class FlagSpec(NamedTuple):
    val_opts: FrozenSet[str] = frozenset()
    short_val_chars: str = ""
    bad_opts: FrozenSet[str] = frozenset()
    bad_short_chars: str = ""
    stop_at_dd: bool = True
    stop_at_first_pos: bool = False
    gnu_abbrev: bool = False


class FlagWalkResult(NamedTuple):
    positionals: Tuple[str, ...]
    opt_pairs: Tuple[Tuple[str, str], ...]
    flags_seen: Tuple[str, ...]
    bad_hit: bool
    missing_value: bool
    rest_index: int


def walk_cli_flags(args: Sequence[str], spec: FlagSpec) -> FlagWalkResult:
    """Declarative CLI flag walker supporting --opt=val, --opt val, short clusters, GNU abbreviations, --, and bad-flag detection."""
    pos, opt_pairs, flags_seen = [], [], []
    bad_hit, after_dd, skip_opt, rest_index = False, False, "", len(args)
    for i, tok in enumerate(args):
        if skip_opt:
            opt_pairs.append((skip_opt, tok))
            skip_opt = ""
        elif not after_dd and tok == "--":
            if spec.stop_at_dd:
                flags_seen.append("--")
                if spec.stop_at_first_pos:
                    rest_index = i + 1
                    break
                after_dd = True
            else:
                if tok in spec.bad_opts:
                    bad_hit = True
                if spec.stop_at_first_pos:
                    rest_index = i
                    break
                flags_seen.append(tok)
        elif not after_dd and tok.startswith("--"):
            opt, has_eq, val = tok.partition("=")
            matched_val: Optional[str] = opt if opt in spec.val_opts else None
            if matched_val is None and spec.gnu_abbrev and len(opt) >= 3:
                vm = [v for v in spec.val_opts if v.startswith("--") and v.startswith(opt)]
                if len(vm) == 1:
                    matched_val = vm[0]
            flags_seen.append(matched_val or opt)
            if opt in spec.bad_opts or (spec.gnu_abbrev and len(opt) >= 3 and any(b.startswith(opt) for b in spec.bad_opts if b.startswith("--"))):
                bad_hit = True
            if matched_val is not None:
                if has_eq:
                    opt_pairs.append((matched_val, val))
                else:
                    skip_opt = matched_val
        elif not after_dd and tok.startswith("-") and tok != "-":
            opt, has_eq, val = tok.partition("=")
            is_bad = tok in spec.bad_opts or opt in spec.bad_opts
            if is_bad:
                bad_hit = True
            if tok in spec.val_opts:
                flags_seen.append(tok)
                bad_hit = bad_hit or (len(tok) == 2 and tok[1] in spec.bad_short_chars)
                skip_opt = tok
            elif has_eq and len(opt) > 2 and opt in spec.val_opts:
                flags_seen.append(opt)
                opt_pairs.append((opt, val))
            elif is_bad and len(opt) > 2:
                flags_seen.append(opt)
            else:
                for k, ch in enumerate(tok[1:]):
                    flags_seen.append("-" + ch)
                    if ch in spec.bad_short_chars:
                        bad_hit = True
                    if ch in spec.short_val_chars:
                        if k < len(tok[1:]) - 1:
                            opt_pairs.append(("-" + ch, tok[1:][k + 1 :]))
                        else:
                            skip_opt = "-" + ch
                        break
        else:
            if not after_dd and tok == "-" and tok in spec.bad_opts:
                bad_hit = True
            if spec.stop_at_first_pos:
                rest_index = i
                break
            pos.append(tok)
    return FlagWalkResult(tuple(pos), tuple(opt_pairs), tuple(flags_seen), bad_hit, bool(skip_opt), rest_index)


def _is_workspace_venv_runner(
    raw_verb: str, cwd: str = "", payload: Optional[HookPayload] = None,
) -> bool:
    """Return True if raw_verb is an existing workspace-local venv python/pytest executable."""
    if not raw_verb or "/" not in raw_verb or raw_verb.startswith("~") or _has_nul_or_surrogate_input(raw_verb):
        return False
    try:
        base = Path(os.path.expanduser(cwd)) if cwd else PROJECT_ROOT
        if not base.is_absolute():
            base = PROJECT_ROOT / base
        raw_p = Path(raw_verb)
        cand = raw_p if raw_p.is_absolute() else (base / raw_p)
        norm_path = Path(os.path.normpath(str(cand)))
        if not _VENV_RUNNER_BIN_RE.fullmatch(norm_path.name):
            return False
        bin_dir = norm_path.parent
        venv_dir = bin_dir.parent
        ws_dir = venv_dir.parent
        if bin_dir.name != "bin" or venv_dir.name not in _VENV_DIR_NAMES:
            return False
        ws_res, venv_res, bin_res, cand_parent_res = ws_dir.resolve(), venv_dir.resolve(), bin_dir.resolve(), cand.parent.resolve()
    except (OSError, ValueError):
        return False
    if cand_parent_res != bin_res or not (venv_res == ws_res or ws_res in venv_res.parents) or not (bin_res == ws_res or ws_res in bin_res.parents):
        return False
    safe_pl = payload if isinstance(payload, dict) else {}
    allowed_ws = [PROJECT_ROOT.resolve(), *_resolved_workspace_paths(safe_pl.get("workspacePaths"))]
    matched_root = next((rt for rt in allowed_ws if ws_res == rt or rt in ws_res.parents), None)
    if matched_root is None or _is_guard_plugin_cwd(str(ws_res)) or _is_guard_plugin_cwd(str(bin_res)):
        return False
    try:
        rel_parts = bin_res.relative_to(matched_root).parts
    except ValueError:
        return False
    if any(part in {".agents", ".git"} for part in (*rel_parts, *ws_res.parts)):
        return False
    return os.path.isfile(norm_path)


def _is_canonical_cmd_path(
    verb: str, raw_tok: str, *, cwd: str = "", payload: Optional[HookPayload] = None,
) -> bool:
    """Return True if raw_tok is bare or in /bin, /usr/bin, /usr/local/bin (or sys.executable / workspace venv / ~/.cargo/bin)."""
    if "/" not in raw_tok:
        return True
    low = raw_tok.lower()
    if low in {f"/bin/{verb}", f"/usr/bin/{verb}", f"/usr/local/bin/{verb}"}:
        return True
    if verb == "cargo" and _is_safe_cargo_bin_path(raw_tok):
        return True
    if verb in {"pytest", "py.test"} or _PY_VERB_RE.match(verb):
        if bool(_PY_VERB_RE.match(verb)) and bool(sys.executable) and low == sys.executable.lower():
            return True
        return _is_workspace_venv_runner(raw_tok, cwd=cwd, payload=payload)
    return False


_SAFE_WRAPPER_SPECS: Dict[str, Tuple[frozenset[str], str, int]] = {"nohup": (frozenset(), "", 0), "command": (frozenset(), "", 0), "builtin": (frozenset(), "", 0), "exec": (frozenset({"-a"}), "a", 0), "nice": (frozenset({"-n", "--adjustment"}), "n", 0), "timeout": (frozenset({"-k", "--kill-after", "-s", "--signal"}), "sk", 1), "time": (frozenset({"-o", "--output", "-f", "--format"}), "of", 0)}
_RUNNER_GLOBAL_VAL_FLAGS = frozenset({"--directory", "-C", "--project", "--config-file", "--python", "-p", "--cache-dir", "--index", "--default-index", "--index-url", "--extra-index-url", "--find-links"})
_RUNNER_RUN_VAL_FLAGS = _RUNNER_GLOBAL_VAL_FLAGS | frozenset({"-w", "--with", "--with-editable", "--with-requirements", "--from", "--script", "-s", "--module", "-m", "--gui-script", "--env-file"})
_ENV_FLAG_SPEC = FlagSpec(val_opts=frozenset({"-u", "--unset", "-a", "--argv0"}), short_val_chars="ua", bad_opts=frozenset({"-S", "--split-string", "-C", "--chdir"}), bad_short_chars="SC", stop_at_dd=False, stop_at_first_pos=True, gnu_abbrev=True)
_SAFE_NPX_FLAGS = frozenset({"-y", "--yes", "-q", "--quiet", "--no", "--no-install", "--"})


def _unwrap_shell_command_tokens_with_raw(
    tokens: List[str], unquoted_flags: Optional[List[bool]] = None, out_arg_flags: Optional[List[bool]] = None, out_meta: Optional[Dict[str, bool]] = None,
) -> Tuple[str, str, List[str], bool]:
    """Strip grouping tokens, leading KEY=VAL env assignments, and safe prefix wrappers."""
    rem, flags, unv, opaque = list(tokens), (list(unquoted_flags) if unquoted_flags is not None else [True] * len(tokens)), False, False
    _pop = lambda front=True: (flags.pop(0 if front else -1) if flags else None, rem.pop(0 if front else -1))[1]

    def _consume_flags(val_flags: frozenset[str], short_vals: str, *, stop_dd: bool = True, bad_opts: frozenset[str] = frozenset(), bad_shorts: str = "", gnu_abbrev: bool = False) -> FlagWalkResult:
        nonlocal unv
        res = walk_cli_flags(rem, FlagSpec(val_opts=val_flags, short_val_chars=short_vals, bad_opts=bad_opts, bad_short_chars=bad_shorts, stop_at_dd=stop_dd, stop_at_first_pos=True, gnu_abbrev=gnu_abbrev))
        if res.bad_hit: unv = True
        del rem[: res.rest_index], flags[: res.rest_index]
        return res

    while rem:
        if (flags[0] and rem[0] in _LEADING_GROUPING_WORDS) or (flags[-1] and (rem[-1] in _TRAILING_GROUPING_TOKENS or (len(rem) == 1 and rem[-1] in _STANDALONE_END_WORDS))):
            while rem and flags[0] and rem[0] in _LEADING_GROUPING_WORDS: _pop()
            while rem and flags[-1] and (rem[-1] in _TRAILING_GROUPING_TOKENS or (len(rem) == 1 and rem[-1] in _STANDALONE_END_WORDS)): _pop(False)
            continue
        while rem and re.match(r"^[A-Za-z_][A-Za-z0-9_%-]*\+?=", rem[0]):
            if _is_dangerous_env_assignment(_pop()):
                unv = True
        if not rem or (flags[0] and rem[0] in _LEADING_GROUPING_WORDS): continue
        head = Path(rem[0]).name.lower()
        if head in _UNVERIFIABLE_WRAPPERS:
            unv = opaque = True
            break
        if (head == "env" or head in _SAFE_WRAPPER_SPECS or head in {"uv", "poetry", "pipenv", "npx", "bunx"}) and not _is_canonical_cmd_path(head, rem[0]):
            unv = opaque = True
            break
        if head == "env":
            _pop()
            while rem and rem[0] != "--":
                t = rem[0]
                if t == "-":
                    _pop()
                elif t.startswith("-"):
                    ew = walk_cli_flags(rem, _ENV_FLAG_SPEC)
                    if ew.bad_hit:
                        unv = opaque = True
                        break
                    del rem[: ew.rest_index], flags[: ew.rest_index]
                elif re.match(r"^[A-Za-z_][A-Za-z0-9_%-]*\+?=", t):
                    if _is_dangerous_env_assignment(_pop()):
                        unv = True
                else:
                    break
            if opaque:
                break
            if rem and rem[0] == "--":
                _pop()
        elif spec := _SAFE_WRAPPER_SPECS.get(head):
            _pop()
            res = _consume_flags(spec[0], spec[1], bad_opts=(frozenset({"-o", "--output"}) if head == "time" else frozenset()), bad_shorts=("o" if head == "time" else ""), gnu_abbrev=True)
            if head == "time" and res.bad_hit:
                opaque = True
            for _ in range(spec[2]):
                if rem:
                    _pop()
        elif head in {"uv", "poetry", "pipenv"}:
            raw_head = _pop()
            if rem and all(t in {"-V", "--version", "-h", "--help"} for t in rem):
                if out_arg_flags is not None:
                    out_arg_flags.extend(flags)
                if out_meta is not None:
                    out_meta["opaque"] = opaque
                return head, raw_head, rem, unv
            _consume_flags(_RUNNER_GLOBAL_VAL_FLAGS, "Cp", stop_dd=False, bad_opts=_RUNNER_GLOBAL_VAL_FLAGS - {"--cache-dir"}, bad_shorts="Cp", gnu_abbrev=True)
            if rem and rem[0] == "run":
                _pop()
                _consume_flags(_RUNNER_RUN_VAL_FLAGS, "Csmpw", bad_opts=_RUNNER_RUN_VAL_FLAGS - {"--cache-dir"}, bad_shorts="Csmpw", gnu_abbrev=True)
                continue
            unv = True
            if out_arg_flags is not None: out_arg_flags.extend(flags)
            if out_meta is not None: out_meta["opaque"] = opaque
            return head, raw_head, rem, unv
        elif head in {"npx", "bunx"}:
            _pop()
            res = _consume_flags(frozenset({"-c", "--call", "-p", "--package"}), "cp")
            unv = unv or any(f not in _SAFE_NPX_FLAGS for f in res.flags_seen) or not rem or Path(rem[0]).name.lower() not in _SAFE_NPX_RUNNERS
        else: break
    if out_meta is not None: out_meta["opaque"] = opaque
    if not rem or not rem[0]: return "", "", [], unv
    if out_arg_flags is not None: out_arg_flags.extend(flags[1:])
    return Path(rem[0]).name.lower(), rem[0], rem[1:], unv


def _parse_python_cli(arg_tokens: List[str]) -> Tuple[bool, str, str, List[str]]:
    """Parse Python interpreter CLI flags, returning (ok_flags, mode, target_or_code, rest_args)."""
    after_dd = skip_next = False
    for idx, tok in enumerate(arg_tokens):
        if skip_next:
            skip_next = False
        elif not after_dd and tok == "--":
            after_dd = True
        elif not after_dd and tok.startswith("-") and tok != "-":
            if tok in {"-W", "-X", "--check-hash-based-pycs"}:
                skip_next = True
            elif tok.startswith("--") and tok not in {"--version", "--help"}:
                return False, "none", "", []
            elif not tok.startswith("--"):
                for k, ch in enumerate(tok[1:]):
                    if ch in ("c", "m"):
                        rest = tok[1:][k + 1 :]
                        val = rest or (arg_tokens[idx + 1] if idx + 1 < len(arg_tokens) else "")
                        return bool(val), ch, val, arg_tokens[idx + (1 if rest else 2) :]
                    if ch in "WX":
                        skip_next = k == len(tok[1:]) - 1
                        break
                    if ch not in "BuOqsSEIvhV":
                        return False, "none", "", []
        else:
            return not skip_next, "script", tok, arg_tokens[idx + 1 :]
    return (False, "none", "", []) if skip_next else ((True, "meta", "", []) if (arg_tokens and all(t in {"--version", "-V", "--help", "-h"} for t in arg_tokens)) else (True, "none", "", []))


def _parse_node_cli(arg_tokens: List[str]) -> Tuple[bool, str, str, List[str]]:
    """Parse Node CLI flags, returning (ok, mode, target_or_code, rest_or_other_args)."""
    check_mode = saw_test = after_dd = skip_input_type = False
    script_safe = True
    non_code: List[str] = []
    pos: List[str] = []
    for idx, tok in enumerate(arg_tokens):
        if skip_input_type:
            if tok not in _NODE_SAFE_INPUT_TYPES:
                script_safe = False
            skip_input_type = False
            non_code.append(tok)
        elif not after_dd and tok == "--":
            after_dd = True
            non_code.append(tok)
        elif not after_dd and tok in {"-e", "--eval", "-p", "--print", "-pe", "-ep"}:
            code = arg_tokens[idx + 1] if idx + 1 < len(arg_tokens) else ""
            return bool(code), "eval", code, non_code + arg_tokens[idx + 2 :]
        elif not after_dd and tok.startswith(("--eval=", "--print=")):
            code = tok.split("=", 1)[1]
            return bool(code), "eval", code, non_code + arg_tokens[idx + 1 :]
        elif not after_dd and tok in {"-c", "--check"}:
            check_mode = True
            non_code.append(tok)
        elif not after_dd and tok.startswith("-") and tok != "-":
            opt, has_eq, val = tok.partition("=")
            if tok == "--test":
                saw_test = True
            elif tok in _NODE_CHECK_SAFE_FLAGS:
                pass
            elif opt == "--input-type":
                if has_eq:
                    if val not in _NODE_SAFE_INPUT_TYPES:
                        script_safe = False
                else:
                    skip_input_type = True
            else:
                script_safe = False
            non_code.append(tok)
        else:
            pos.append(tok)
            if not check_mode and len(pos) == 1:
                return (script_safe and not skip_input_type and tok != "-"), "script", tok, arg_tokens[idx + 1 :]
            non_code.append(tok)
    if check_mode:
        return (script_safe and not saw_test and not skip_input_type and bool(pos) and "-" not in pos), "check", (pos[0] if pos else ""), pos
    return False, "none", "", []


class ParsedSubcmd(NamedTuple):
    raw: str
    prec_delim: Optional[str]
    next_delim: Optional[str]
    unquoted: str
    group_delta: int
    subshell_opens: int
    subshell_closes: int
    is_piped_in: bool
    raw_tokens: Tuple[Tuple[str, bool, bool], ...]
    redir_targets: Tuple[str, ...]
    has_in_redir: bool
    tokens: Tuple[str, ...]
    token_uq: Tuple[bool, ...]
    env_assigns: Tuple[Tuple[str, bool, str], ...]
    stripped_env: str
    verb: str
    raw_verb: str
    args: Tuple[str, ...]
    arg_uq: Tuple[bool, ...]
    unwrap_unv: bool
    opaque: bool
    has_named_fd: bool = False


class ParsedCommand(NamedTuple):
    raw: str
    cleaned: str
    unquoted: str
    has_nul_surr: bool
    has_ansi_c: bool
    has_subshell: bool
    has_heredoc_subst: bool
    has_unclosed: bool
    has_cmd_subst: bool
    has_or: bool
    has_masking: bool
    redir_targets: Tuple[str, ...]
    subcmds: Tuple[ParsedSubcmd, ...]
    has_named_fd: bool = False


_COMPOUND_CLOSER_EXPECT: Dict[str, Tuple[str, ...]] = {
    "fi": ("then", "else"),
    "done": ("do",),
    "esac": ("case",),
    "}": ("{",),
}


def _has_unbalanced_compound_blocks(subcmds: Sequence[ParsedSubcmd]) -> bool:
    """Return True if unquoted compound-command keywords (if/fi, loop/do/done, case/esac, {/}) are unbalanced."""
    stack: List[str] = []

    def _mark_body_seen() -> None:
        if stack and stack[-1].endswith("_empty"):
            stack[-1] = stack[-1][:-6]

    for sub in subcmds:
        if sub.prec_delim in (";;", ";&", ";;&") and (not stack or stack[-1] != "case"):
            return True
        toks, uq = sub.tokens, sub.token_uq
        idx, n = 0, len(toks)
        saw_body = False
        while idx < n:
            if not uq[idx]:
                if stack and stack[-1] == "case":
                    rp = next((j for j in range(idx, n) if uq[j] and toks[j] == ")"), -1)
                    if rp >= 0:
                        idx = rp + 1
                        continue
                saw_body = True
                break
            tok = toks[idx]
            if tok in ("(", "!", "coproc"):
                _mark_body_seen()
                idx += 1
                continue
            if tok == "time":
                _mark_body_seen()
                idx += 1
                if idx < n and uq[idx] and toks[idx] == "-p":
                    idx += 1
                continue
            if tok in ("{", "if", "while", "until"):
                _mark_body_seen()
                stack.append("{_empty" if tok == "{" else ("if_empty" if tok == "if" else "loop_empty"))
                idx += 1
                continue
            if tok == "then":
                if not stack or stack[-1] not in ("if", "elif"):
                    return True
                stack[-1] = "then_empty"
                idx += 1
                continue
            if tok in ("elif", "else"):
                if not stack or stack[-1] != "then":
                    return True
                stack[-1] = f"{tok}_empty"
                idx += 1
                continue
            if tok in ("for", "select"):
                _mark_body_seen()
                stack.append("loop")
                idx += 1
                if idx + 1 < n and uq[idx + 1] and toks[idx + 1] == "do" and toks[idx] != "in":
                    stack[-1] = "do_empty"
                    idx += 2
                    continue
                break
            if tok == "do":
                if not stack or stack[-1] != "loop":
                    return True
                stack[-1] = "do_empty"
                idx += 1
                continue
            if tok == "case":
                _mark_body_seen()
                stack.append("case")
                idx += 1
                in_pos = next((j for j in range(idx, n) if uq[j] and toks[j] == "in"), -1)
                if in_pos >= 0:
                    rp = next((j for j in range(in_pos + 1, n) if uq[j] and toks[j] == ")"), -1)
                    if rp >= 0:
                        idx = rp + 1
                        continue
                    if in_pos + 1 == n - 1 and uq[n - 1] and toks[n - 1] == "esac":
                        stack.pop()
                        break
                break
            if expected_tops := _COMPOUND_CLOSER_EXPECT.get(tok):
                if not stack or stack[-1] not in expected_tops:
                    return True
                stack.pop()
                idx += 1
                while idx < n and uq[idx] and toks[idx] == ")":
                    idx += 1
                if idx < n:
                    return True
                break
            if tok == "function" and idx + 1 < n:
                _mark_body_seen()
                idx += 2
                if idx + 1 < n and uq[idx] and uq[idx + 1] and toks[idx] == "(" and toks[idx + 1] == ")":
                    idx += 2
                continue
            if idx + 2 < n and uq[idx + 1] and uq[idx + 2] and toks[idx + 1] == "(" and toks[idx + 2] == ")":
                _mark_body_seen()
                idx += 3
                continue
            if stack and stack[-1] == "case":
                rp = next((j for j in range(idx, n) if uq[j] and toks[j] == ")"), -1)
                if rp >= 0:
                    idx = rp + 1
                    continue
            saw_body = True
            break
        if saw_body or (idx == n and len(sub.raw_tokens) > n):
            _mark_body_seen()
    return bool(stack)


def _first_subcmd(sc: str, parsed_sub: Optional[ParsedSubcmd]) -> Optional[ParsedSubcmd]:
    if parsed_sub is not None: return parsed_sub
    subs = parse_shell_command(sc).subcmds
    return subs[0] if subs else None


@lru_cache(maxsize=64)
def parse_shell_command(cmd: str) -> ParsedCommand:
    """Single-pass cached shell parser producing immutable ParsedCommand / ParsedSubcmd IR."""
    if not cmd: return ParsedCommand(cmd if isinstance(cmd, str) else "", "", "", False, False, False, False, False, False, False, False, (), ())
    has_nul_surr = _has_nul_or_surrogate_input(cmd)
    cleaned, has_h_subst, has_unclosed = _preprocess_shell_heredocs_and_comments(cmd)
    if not cleaned: return ParsedCommand(cmd, "", "", has_nul_surr, False, False, has_h_subst, has_unclosed, has_h_subst, False, False, (), ())

    spans = list(_iter_shell_spans(cleaned))
    has_ansi_c = any(k == "ansi" for k, _, _, _ in spans)
    unquoted = "".join('""' if k == "dq" else ("''" if k in ("sq", "ansi") else cleaned[s:e]) for k, s, e, _ in spans)
    has_cmd_subst = has_h_subst or any(("`" in seg or "$(" in seg or (k == "raw" and ("<(" in seg or ">(" in seg))) for k, s, e, _ in spans if k in ("raw", "dq") for seg in (cleaned[s:e],))

    raw_parts: List[Tuple[Optional[str], str]] = []
    prec: Optional[str] = None
    last_start, skip_until, has_or = 0, 0, False
    for k, s, e, _ in spans:
        if k != "raw": continue
        for i in range(s, e):
            if i < skip_until: continue
            ch = cleaned[i]
            is_clobber_bar = (
                ch == "|"
                and i > s
                and cleaned[i - 1] == ">"
                and (i == s + 1 or cleaned[i - 2] not in (">", "<", "&"))
            )
            if is_clobber_bar:
                delim, step = None, 1
            elif cleaned[i : i + 3] == ";;&":
                delim, step = ";;&", 3
            elif cleaned[i : i + 2] in ("&&", "||", "|&", ";;", ";&"):
                delim, step = cleaned[i : i + 2], 2
            elif ch == "&" and not ((i > s and cleaned[i - 1] in (">", "<")) or (i + 1 < e and cleaned[i + 1] == ">")):
                delim, step = "&", 1
            elif ch in (";", "|", "\n"):
                delim, step = ch, 1
            else:
                delim, step = None, 1
            if delim is not None:
                if delim == "||":
                    has_or = True
                part = cleaned[last_start:i].strip()
                if not part and delim != "\n":
                    if delim not in (";;", ";&", ";;&") or prec != "\n":
                        has_unclosed = True
                if part or prec == "&":
                    raw_parts.append((prec, part))
                if not (ch == "\n" and part == "" and prec in (None, "|", "|&", "&&", "||")):
                    prec = delim
                last_start = skip_until = i + step
    tail = cleaned[last_start:].strip()
    if not tail and prec in ("|", "|&", "&&", "||", ";;", ";&", ";;&"):
        has_unclosed = True
    if tail or prec == "&":
        raw_parts.append((prec, tail))

    has_masking = any(d in ("||", "&") or (d in ("|", "|&", ";", "\n") and p and _SHELL_MASKING_TAIL_RE.match(p)) for d, p in raw_parts)
    subcmds: List[ParsedSubcmd] = []
    all_redirs: List[str] = []
    pipe_depth, subst_depth = 0, 0
    for idx, (p_delim, sc) in enumerate(raw_parts):
        if not sc: continue
        next_delim = raw_parts[idx + 1][0] if idx + 1 < len(raw_parts) else None
        sc_spans = list(_iter_shell_spans(sc))
        sc_uq = "".join('""' if k == "dq" else ("''" if k in ("sq", "ansi") else sc[s:e]) for k, s, e, _ in sc_spans)
        g_delta = opens = closes = 0
        for k, s, e, _ in sc_spans:
            if k == "raw":
                seg = sc[s:e]
                j, sn = 0, len(seg)
                while j < sn:
                    c2 = seg[j]
                    if c2 in ("$", "<", ">") and j + 1 < sn and seg[j + 1] == "(":
                        subst_depth += 1
                        j += 2
                        continue
                    if c2 == "(":
                        opens += 1
                        g_delta += 1
                    elif c2 == ")":
                        if subst_depth > 0:
                            subst_depth -= 1
                        else:
                            closes += 1
                            g_delta -= 1
                    elif c2 == "{":
                        g_delta += 1
                    elif c2 == "}":
                        g_delta -= 1
                    j += 1
        is_piped_in = (p_delim in ("|", "|&")) or pipe_depth > 0
        if is_piped_in:
            pipe_depth = max(0, pipe_depth + g_delta)
        folded = _fold_shell_line_continuations(sc)
        raw_toks = _split_shell_tokens_raw_with_meta(folded, _preprocessed=True)
        if any(is_r and (r_idx + 1 >= len(raw_toks) or raw_toks[r_idx + 1][1]) for r_idx, (_, is_r, _) in enumerate(raw_toks)):
            has_unclosed = True
        sc_named_fd = any(is_r and tok.startswith("{") for tok, is_r, _ in raw_toks)
        sc_redirs = _extract_redir_targets_from_raw(raw_toks)
        all_redirs.extend(sc_redirs)
        has_in = any(is_r and "<" in tok for tok, is_r, _ in raw_toks)
        toks, uq = _strip_redir_tokens_with_meta(raw_toks)
        env_assigns, stripped_env = _parse_leading_env_assignments(folded)
        arg_uq: List[bool] = []
        meta: Dict[str, bool] = {}
        verb, raw_verb, args_list, unwrap_unv = _unwrap_shell_command_tokens_with_raw(toks, uq, out_arg_flags=arg_uq, out_meta=meta)
        subcmds.append(ParsedSubcmd(sc, p_delim, next_delim, sc_uq, g_delta, opens, closes, is_piped_in, tuple(raw_toks), sc_redirs, has_in, tuple(toks), tuple(uq), tuple(env_assigns), stripped_env, verb, raw_verb, tuple(args_list), tuple(arg_uq), unwrap_unv, bool(meta.get("opaque")), sc_named_fd))
    if subst_depth != 0 or _has_unbalanced_compound_blocks(subcmds):
        has_unclosed = True
    has_subshell = any(s.subshell_opens or s.subshell_closes for s in subcmds)
    has_named_fd = any(s.has_named_fd for s in subcmds)
    return ParsedCommand(cmd, cleaned, unquoted, has_nul_surr, has_ansi_c, has_subshell, has_h_subst, has_unclosed, has_cmd_subst, has_or, has_masking, tuple(all_redirs), tuple(subcmds), has_named_fd)


def _has_unquoted_cmd_subst(cmd: str) -> bool:
    return bool(cmd) and parse_shell_command(cmd).has_cmd_subst


def _advance_effective_cwd(sc: str, current_cwd: str, *, parsed_sub: Optional[ParsedSubcmd] = None) -> Tuple[str, bool, bool]:
    if (sub := _first_subcmd(sc, parsed_sub)) is None or sub.verb not in {"cd", "pushd", "popd"}:
        return current_cwd, False, False
    if sub.unwrap_unv or sub.verb in {"pushd", "popd"} or not _is_canonical_cmd_path(sub.verb, sub.raw_verb): return current_cwd, True, True
    after_dd, pos = False, []
    for tok in sub.args:
        if not after_dd and tok == "--": after_dd = True
        elif not after_dd and tok.startswith("-") and tok != "-":
            if not re.fullmatch(r"-[LPe@]+", tok): return current_cwd, True, True
        else: pos.append(tok)
    if len(pos) != 1 or not pos[0] or pos[0] in {"-", "~"} or any(ch in pos[0] for ch in "$`*?[]~{}"): return current_cwd, True, True
    return _resolve_cmd_target(pos[0], current_cwd), True, False


def _cmd_enters_guard_plugin_cwd(sub_cmds: List[str], cwd: str, *, parsed: Optional[ParsedCommand] = None) -> bool:
    eff = cwd or str(PROJECT_ROOT)
    if _is_guard_plugin_cwd(eff): return True
    if parsed is not None and parsed.has_subshell: return True
    subs = parsed.subcmds if parsed is not None else tuple(s for sc in sub_cmds for s in parse_shell_command(sc).subcmds)
    for sub in subs:
        if sub.subshell_opens or sub.subshell_closes: return True
        eff, is_cd, cd_unv = _advance_effective_cwd(sub.raw, eff, parsed_sub=sub)
        if is_cd and (cd_unv or _is_guard_plugin_cwd(eff)): return True
    return False


def _parse_git_subcmd_tokens(sc: str, *, allow_config_flags: bool = True, parsed_sub: Optional[ParsedSubcmd] = None) -> Optional[Tuple[str, List[str]]]:
    if (sub := _first_subcmd(sc, parsed_sub)) is None: return None
    if any(is_app or not ((k in {"GIT_EDITOR", "GIT_SEQUENCE_EDITOR"} and v in _SAFE_GIT_EDITOR_VALS) or (k in {"GIT_PAGER", "PAGER"} and v in _SAFE_PAGER_VALS) or (k == "GIT_TERMINAL_PROMPT" and v in {"0", "1"}) or (k in {"LC_ALL", "LANG"} and v in {"C", "C.UTF-8", "en_US.UTF-8"})) for k, is_app, v in sub.env_assigns):
        return None
    toks = list(sub.tokens[len(sub.env_assigns) :])
    if not toks or Path(toks[0]).name.lower() != "git" or not _is_canonical_cmd_path("git", toks[0]): return None
    val_opts = {"-C", "--git-dir", "--work-tree"} | ({"-c", "--namespace", "--super-prefix", "--attr-source"} if allow_config_flags else set())
    bool_opts = {"--no-pager", "--paginate", "-p", "-P", "--bare", "--no-replace-objects", "--literal-pathspecs", "--glob-pathspecs", "--noglob-pathspecs", "--icase-pathspecs", "--no-optional-locks"}
    skip_next = False
    for idx, tok in enumerate(toks[1:], start=1):
        if skip_next: skip_next = False
        elif tok in val_opts: skip_next = True
        elif not (tok.startswith(tuple(o + "=" for o in val_opts if o.startswith("--"))) or (tok.startswith("-C") and len(tok) > 2) or (allow_config_flags and tok.startswith("-c") and len(tok) > 2 and not tok.startswith("--")) or tok in bool_opts):
            return None if tok.startswith("-") else (tok.lower(), toks[idx + 1 :])
    return ("", []) if not skip_next else None


def _is_git_only_command(cmd: str, *, parsed: Optional[ParsedCommand] = None, parsed_sub: Optional[ParsedSubcmd] = None) -> bool:
    if parsed_sub is not None:
        return not ("$(" in parsed_sub.raw or "`" in parsed_sub.raw or parsed_sub.redir_targets or parsed_sub.has_named_fd or "<(" in parsed_sub.unquoted or ">(" in parsed_sub.unquoted) and _parse_git_subcmd_tokens(parsed_sub.raw, allow_config_flags=True, parsed_sub=parsed_sub) is not None
    if not cmd or "$(" in cmd or "`" in cmd: return False
    p = parsed if parsed is not None else parse_shell_command(cmd)
    return bool(p.subcmds) and not (p.has_ansi_c or p.has_subshell or p.has_heredoc_subst or p.has_unclosed or p.has_named_fd or p.redir_targets or "<(" in p.unquoted or ">(" in p.unquoted) and all(_parse_git_subcmd_tokens(s.raw, allow_config_flags=True, parsed_sub=s) is not None for s in p.subcmds)


def _is_safe_git_inspection_command(cmd: str, *, parsed: Optional[ParsedCommand] = None, parsed_sub: Optional[ParsedSubcmd] = None) -> bool:
    p = None if parsed_sub is not None else (parsed if parsed is not None else (parse_shell_command(cmd) if cmd else None))
    subs = (parsed_sub,) if parsed_sub is not None else (p.subcmds if p is not None else ())
    redir_targets = parsed_sub.redir_targets if parsed_sub is not None else (p.redir_targets if p is not None else ())
    if not subs or redir_targets or not _is_git_only_command(cmd, parsed=p, parsed_sub=parsed_sub): return False
    bad_opts = frozenset({"-c", "--output", "--ext-diff", "--exec-path", "--config-env", "--no-index", "--upload-pack", "--receive-pack", "--open-files-in-pager"})
    for s in subs:
        if (git_p := _parse_git_subcmd_tokens(s.raw, allow_config_flags=False, parsed_sub=s)) is None or git_p[0] not in {"status", "diff", "log"}: return False
        pre = git_p[1][: (git_p[1].index("--") if "--" in git_p[1] else len(git_p[1]))]
        if any("ext::" in t.lower() or (t.startswith("-c") and not t.startswith("--")) for t in pre) or walk_cli_flags(pre, FlagSpec(bad_opts=bad_opts, stop_at_dd=False, gnu_abbrev=True)).bad_hit: return False
    return True


def _extract_inline_sh(verb: str, arg_tokens: List[str]) -> Optional[str]:
    if verb == "eval":
        args = arg_tokens[1:] if (arg_tokens and arg_tokens[0] == "--") else arg_tokens
        return " ".join(args) if args else None
    after_dd = skip_next = saw_c = False
    for idx, tok in enumerate(arg_tokens):
        if skip_next: skip_next = False
        elif not after_dd and tok == "--": after_dd = True
        elif not after_dd and ((tok.startswith("-") and tok != "-") or (tok.startswith("+") and len(tok) > 1)):
            if tok in {"-o", "+o", "-O", "+O", "--rcfile", "--init-file", "-p", "--profile", "-P", "--features"}: skip_next = True
            elif tok in {"--command", "--init-command"} or tok.startswith(("--command=", "--init-command=")):
                return tok.split("=", 1)[1] if "=" in tok else (arg_tokens[idx + 1] if idx + 1 < len(arg_tokens) else None)
            elif not tok.startswith("--") and "c" in tok[1:].lower(): saw_c = True
        else: return tok if saw_c else None
    return None


def _is_verified_pure_rm(parsed: ParsedCommand, wts: List[str], has_unv: bool) -> bool:
    """Return True iff parsed represents pure canonical `rm` subcommands with targets and no hazards or output redirs."""
    if (
        has_unv or not wts or parsed is None or not parsed.subcmds or parsed.has_subshell or parsed.has_cmd_subst
        or parsed.has_heredoc_subst or parsed.has_ansi_c or parsed.has_nul_surr or parsed.has_unclosed
        or parsed.has_named_fd or parsed.has_or or parsed.redir_targets or bool(_UNQUOTED_REDIR_OUT_RE.search(parsed.unquoted))
    ):
        return False
    return all(
        s.verb == "rm" and _is_canonical_cmd_path(s.verb, s.raw_verb) and not s.has_in_redir and not s.unwrap_unv
        and not s.opaque and not s.redir_targets and not s.has_named_fd and not s.subshell_opens and not s.subshell_closes
        for s in parsed.subcmds
    )


def _is_deletion_only_eval_subcmd(sub: Optional[ParsedSubcmd]) -> bool:
    """Return True if sub is a canonical deletion/inventory assertion (`test ! -e ...`, `[ ! -e ... ]`, `git status ...`, `du ...`)."""
    if (
        sub is None or sub.unwrap_unv or sub.opaque or sub.has_in_redir or sub.redir_targets or sub.has_named_fd
        or sub.subshell_opens or sub.subshell_closes or not sub.verb or not _is_canonical_cmd_path(sub.verb, sub.raw_verb)
    ):
        return False
    if sub.verb in {"test", "["}:
        args = list(sub.args)
        if sub.verb == "[":
            if len(args) < 4 or args[-1] != "]":
                return False
            args = args[:-1]
        if any(a in {"--help", "--version"} for a in args):
            return False
        idx = 0
        while idx + 2 < len(args) and args[idx] == "!" and args[idx + 1] in _TEST_FILE_UNARY_OPS and bool(args[idx + 2]):
            idx += 3
            if idx == len(args):
                return True
            if args[idx] != "-a":
                return False
            idx += 1
        return False
    if sub.verb == "git":
        gp = _parse_git_subcmd_tokens(sub.raw, allow_config_flags=False, parsed_sub=sub)
        return gp is not None and gp[0] == "status" and _is_safe_git_inspection_command(sub.raw, parsed_sub=sub) and not TRIVIAL_TEST_FLAG_RE.search(sub.stripped_env)
    if sub.verb == "du":
        return not any(t in _TRIVIAL_DU_FLAGS or t.startswith(("--help=", "--version=")) for t in sub.args)
    return False


def _is_deletion_only_eval_command(cmd: str) -> bool:
    """Return True if cmd consists solely of non-trivial deletion/inventory assertions (or &&-chains thereof)."""
    if not cmd or not cmd.strip():
        return False
    p = parse_shell_command(cmd)
    if p.has_or or p.has_masking or not p.subcmds or _is_unsafe_eval_command(cmd, parsed=p):
        return False
    if any(s.next_delim != "&&" for s in p.subcmds[:-1]) or p.subcmds[-1].next_delim is not None:
        return False
    saw_assertion = False
    for s in p.subcmds:
        if s.verb == "cd":
            _, is_cd, cd_unv = _advance_effective_cwd(s.stripped_env, str(PROJECT_ROOT), parsed_sub=(s if not s.env_assigns else None))
            if not is_cd or cd_unv:
                return False
            continue
        if not _is_deletion_only_eval_subcmd(s):
            return False
        saw_assertion = True
    return saw_assertion


def _is_trivial_eval_subcmd(subcmd: str, *, parsed_sub: Optional[ParsedSubcmd] = None) -> bool:
    if (sub := _first_subcmd(subcmd, parsed_sub)) is None: return True
    verb, args_t, stripped = sub.verb, list(sub.args), sub.stripped_env
    if not verb or TRIVIAL_EVAL_CMD_RE.match(" ".join([verb, *args_t])) or (verb == "cd" and len(args_t) == 1): return True
    from guard.ast_guard import _is_test_command
    if (TEST_CMD_START_RE.match(stripped) and not _is_test_command(stripped, parsed_sub=(sub if not sub.env_assigns else None))) or (_PY_VERB_RE.match(verb) and _parse_python_cli(args_t)[1] == "c"): return True
    if verb in (_SHELL_WRAPPER_VERBS - {"source", "."}) and (inner_sh := _extract_inline_sh(verb, args_t)): return _is_trivial_eval_command(inner_sh)
    if _is_deletion_only_eval_subcmd(sub): return False
    return bool(TRIVIAL_TEST_FLAG_RE.search(stripped))


def _is_trivial_eval_command(eval_cmd: str, *, parsed: Optional[ParsedCommand] = None) -> bool:
    if not eval_cmd or not eval_cmd.strip(): return True
    p = parsed if parsed is not None else parse_shell_command(eval_cmd)
    if p.has_or or p.has_masking: return True
    for s in p.subcmds:
        if not _is_trivial_eval_subcmd(s.raw, parsed_sub=s): return s.next_delim in ("|", "|&", ";", "\n", "||", "&")
    return True


_UNSAFE_EVAL_FLAG_OPTS: Dict[str, Tuple[frozenset[str], str]] = {
    "find": (frozenset({"-delete", "-fls", "-exec", "-execdir", "-ok", "-okdir"}), ""), "rg": (frozenset({"--pre"}), ""),
    "sort": (frozenset({"-o", "--output", "--compress-program"}), "o"), "iconv": (frozenset({"-o", "--output"}), "o"),
    "curl": (frozenset({"-o", "--output", "-O", "--remote-name", "--remote-name-all", "-K", "--config", "-D", "--dump-header", "-c", "--cookie-jar"}), "oOKDc"),
}


def _is_unsafe_eval_command(cmd_str: str, *, parsed: Optional[ParsedCommand] = None, parsed_sub: Optional[ParsedSubcmd] = None) -> bool:
    if parsed_sub is not None:
        if parsed_sub.redir_targets or parsed_sub.has_named_fd or parsed_sub.subshell_opens or parsed_sub.subshell_closes or bool(_UNQUOTED_REDIR_OUT_RE.search(parsed_sub.unquoted)): return True
        subs: Tuple[ParsedSubcmd, ...] = (parsed_sub,)
    else:
        if not cmd_str: return False
        p = parsed if parsed is not None else parse_shell_command(cmd_str)
        if p.has_nul_surr or p.has_ansi_c or p.has_subshell or p.has_heredoc_subst or p.has_unclosed or p.has_cmd_subst or p.has_named_fd or p.redir_targets or bool(_UNQUOTED_REDIR_OUT_RE.search(p.unquoted)): return True
        subs = p.subcmds
    for s in subs:
        if s.unwrap_unv or s.opaque: return True
        args_t = list(s.args)
        if s.verb and (
            s.verb in (_SHELL_WRAPPER_VERBS | _UNVERIFIABLE_WRAPPERS | _OPAQUE_EXEC_VERBS | _MUTATING_EVAL_VERBS | {"pushd", "popd"})
            or (_INTERPRETER_EVAL_RE.match(s.verb) and not (s.verb == "node" and bool(args_t) and args_t[0] == "--test" and _is_canonical_cmd_path("node", s.raw_verb)))
            or (s.verb in (SAFE_READONLY_SHELL_VERBS | set(_UNSAFE_EVAL_FLAG_OPTS) | {"git", "test", "["}) and not _is_canonical_cmd_path(s.verb, s.raw_verb))
            or (s.verb == "git" and not _is_safe_git_inspection_command(s.raw, parsed_sub=s))
            or (_PY_VERB_RE.match(s.verb) and (not _is_canonical_cmd_path(s.verb, s.raw_verb) or s.has_in_redir or not (py := _parse_python_cli(args_t))[0] or py[1] == "c"))
            or ((spec := _UNSAFE_EVAL_FLAG_OPTS.get(s.verb)) and (walk_cli_flags(args_t, FlagSpec(bad_opts=spec[0], bad_short_chars=spec[1], stop_at_dd=False, gnu_abbrev=True)).bad_hit or (s.verb == "find" and any(t.startswith("-fprint") for t in args_t))))
        ): return True
    return False


def _match_declared_eval_sub_pair(s: ParsedSubcmd, d_sub: ParsedSubcmd, *, is_last: bool, check_next: bool) -> bool:
    """Return True if parsed subcommand s safely matches declared subcommand d_sub."""
    if any(_is_dangerous_env_assignment(f"{k}{'+=' if is_app else '='}{v}") for k, is_app, v in s.env_assigns):
        return False
    stripped, decl_s = s.stripped_env, d_sub.stripped_env
    if not stripped or not decl_s:
        return False
    if is_last:
        if stripped != decl_s and not stripped.startswith(decl_s + " "):
            return False
        extra = stripped[len(decl_s) :]
    elif stripped != decl_s:
        return False
    else:
        extra = ""
    sub_for_stripped = s if not s.env_assigns else _first_subcmd(stripped, None)
    if _is_trivial_eval_subcmd(stripped, parsed_sub=sub_for_stripped):
        return False
    is_del = _is_deletion_only_eval_subcmd(sub_for_stripped)
    if extra and not is_del and TRIVIAL_TEST_FLAG_RE.search(extra):
        return False
    if extra and is_del and any(f in extra.split() for f in ("--help", "--version", "-V")):
        return False
    return not (check_next and is_last and s.next_delim in ("|", "|&", ";", "\n", "||", "&"))


def _is_declared_eval_command(cmd: str, state: GuardState, payload: HookPayload, *, parsed: Optional[ParsedCommand] = None, parsed_sub: Optional[ParsedSubcmd] = None) -> bool:
    """Return True if cmd invokes a non-trivial, non-mutating declared EVAL_CMD without shell-chaining bypasses."""
    subs: Tuple[ParsedSubcmd, ...]
    if parsed_sub is not None:
        if "$(" in parsed_sub.raw or "`" in parsed_sub.raw or _is_unsafe_eval_command(parsed_sub.raw, parsed_sub=parsed_sub): return False
        subs, check_next = (parsed_sub,), False
    else:
        if not cmd or "$(" in cmd or "`" in cmd: return False
        p = parsed if parsed is not None else parse_shell_command(cmd)
        if p.has_or or p.has_masking or _is_unsafe_eval_command(cmd, parsed=p) or not p.subcmds: return False
        subs, check_next = p.subcmds, True
    cid, raw_subs = str(payload.get("conversationId") or "").strip().lower(), state.get("subagents")
    sub_entry = raw_subs.get(cid) if isinstance(raw_subs, dict) else None
    declared = [
        (d, parse_shell_command(d).subcmds) for raw_d in (
            sub_entry.get("eval_cmd") if isinstance(sub_entry, dict) else None,
            (state.get("self_subagent_meta") or {}).get("eval_cmd") if isinstance(state.get("self_subagent_meta"), dict) else None,
            state.get("active_eval_cmd"), *(c.get("eval_cmd") for c in (state.get("cohorts") or {}).values() if isinstance(c, dict)),
        ) if isinstance(raw_d, str) and raw_d.strip() for d in (_strip_leading_env_assignments(raw_d),)
        if d and not _is_trivial_eval_command(d) and not _is_unsafe_eval_command(d)
    ]
    if not declared: return False
    safe_payload: HookPayload = payload if isinstance(payload, dict) else {}
    ws_roots = _resolved_workspace_paths(safe_payload.get("workspacePaths"))
    eval_roots = [PROJECT_ROOT.resolve(), *ws_roots]
    matched_eval, cur_eval_dir, idx = False, str(eval_roots[0]), 0
    while idx < len(subs):
        s = subs[idx]
        if any(_is_dangerous_env_assignment(f"{k}{'+=' if is_app else '='}{v}") for k, is_app, v in s.env_assigns): return False
        if not (stripped := s.stripped_env):
            idx += 1
            continue
        matched_len = 0
        for _, d_subs in declared:
            n_d = len(d_subs)
            if not n_d or idx + n_d > len(subs):
                continue
            chunk = subs[idx : idx + n_d]
            if n_d > 1 and (any(ds.next_delim != "&&" for ds in d_subs[:-1]) or any(cs.next_delim != "&&" for cs in chunk[:-1])):
                continue
            if all(_match_declared_eval_sub_pair(cs, ds, is_last=(j == n_d - 1), check_next=check_next) for j, (cs, ds) in enumerate(zip(chunk, d_subs))):
                matched_len = n_d
                break
        if matched_len:
            matched_eval = True
            idx += matched_len
            continue
        if s.verb == "export" and s.next_delim in ("&&", ";", "\n") and _is_safe_export_subcmd(s):
            idx += 1
            continue
        sub_for_stripped = s if not s.env_assigns else None
        next_dir, is_cd, cd_unv = _advance_effective_cwd(stripped, cur_eval_dir, parsed_sub=sub_for_stripped)
        if is_cd and not cd_unv:
            nd = Path(next_dir).resolve()
            in_ws = any(nd == r or r in nd.parents for r in ws_roots if r != Path("/tmp").resolve())
            ok_stage = (not _is_artifact_path(str(nd), safe_payload) and "brain" not in nd.parts and "scratch" not in nd.parts) if in_ws else (not _is_staging_or_tmp_path(str(nd), safe_payload))
            if any(nd == r or r in nd.parents for r in eval_roots) and ok_stage and not _is_guard_plugin_cwd(str(nd)):
                cur_eval_dir = str(nd)
                idx += 1
                continue
        return False
    return matched_eval
