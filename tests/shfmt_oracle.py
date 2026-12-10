"""Option B shfmt --to-json golden oracle prototype."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

GOLDEN_SNAPSHOT_PATH = Path(__file__).resolve().parent / "fixtures" / "shell_oracle_golden.jsonl"

_DISABLED_BIN_VALUES = frozenset({"", "none", "off", "0"})
_WRITE_REDIR_OPS = frozenset({">", ">>", ">|", "&>", "&>>", "<>", ">&"})
_IN_REDIR_OPS = frozenset({"<", "<&", "<>", "<<", "<<-", "<<<"})
_PIPE_BINARY_OPS = frozenset({"|", "|&"})

_OPERATOR_CACHE: Dict[str, Dict[str, Dict[Any, str]]] = {}


@dataclass(frozen=True)
class OracleSubcmd:
    static_words: Tuple[Optional[str], ...]
    has_dynamic_word: bool
    assigns: Tuple[Tuple[str, bool, Optional[str]], ...]
    redir_write_targets: Tuple[str, ...]
    has_dynamic_write_redir: bool
    has_named_fd_redir: bool
    has_in_redir: bool
    is_piped_in: bool

    def to_dict(self) -> Dict[str, Any]:
        return {
            "static_words": list(self.static_words),
            "has_dynamic_word": self.has_dynamic_word,
            "assigns": [[n, app, v] for n, app, v in self.assigns],
            "redir_write_targets": list(self.redir_write_targets),
            "has_dynamic_write_redir": self.has_dynamic_write_redir,
            "has_named_fd_redir": self.has_named_fd_redir,
            "has_in_redir": self.has_in_redir,
            "is_piped_in": self.is_piped_in,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "OracleSubcmd":
        return cls(
            static_words=tuple(data["static_words"]),
            has_dynamic_word=bool(data["has_dynamic_word"]),
            assigns=tuple((str(n), bool(app), v) for n, app, v in data["assigns"]),
            redir_write_targets=tuple(str(t) for t in data["redir_write_targets"]),
            has_dynamic_write_redir=bool(data["has_dynamic_write_redir"]),
            has_named_fd_redir=bool(data["has_named_fd_redir"]),
            has_in_redir=bool(data["has_in_redir"]),
            is_piped_in=bool(data["is_piped_in"]),
        )


@dataclass(frozen=True)
class OracleSummary:
    variant: str
    parse_error: bool
    has_or: bool
    has_subshell: bool
    has_cmd_subst: bool
    has_proc_subst: bool
    has_ansi_c: bool
    has_heredoc_cmd_subst: bool
    has_compound: bool
    has_arithm: bool
    has_dynamic_write_redir: bool
    has_named_fd_redir: bool
    redir_write_targets: Tuple[str, ...]
    subcmds: Tuple[OracleSubcmd, ...]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "variant": self.variant,
            "parse_error": self.parse_error,
            "has_or": self.has_or,
            "has_subshell": self.has_subshell,
            "has_cmd_subst": self.has_cmd_subst,
            "has_proc_subst": self.has_proc_subst,
            "has_ansi_c": self.has_ansi_c,
            "has_heredoc_cmd_subst": self.has_heredoc_cmd_subst,
            "has_compound": self.has_compound,
            "has_arithm": self.has_arithm,
            "has_dynamic_write_redir": self.has_dynamic_write_redir,
            "has_named_fd_redir": self.has_named_fd_redir,
            "redir_write_targets": list(self.redir_write_targets),
            "subcmds": [s.to_dict() for s in self.subcmds],
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "OracleSummary":
        return cls(
            variant=str(data["variant"]),
            parse_error=bool(data["parse_error"]),
            has_or=bool(data["has_or"]),
            has_subshell=bool(data["has_subshell"]),
            has_cmd_subst=bool(data["has_cmd_subst"]),
            has_proc_subst=bool(data["has_proc_subst"]),
            has_ansi_c=bool(data["has_ansi_c"]),
            has_heredoc_cmd_subst=bool(data["has_heredoc_cmd_subst"]),
            has_compound=bool(data["has_compound"]),
            has_arithm=bool(data["has_arithm"]),
            has_dynamic_write_redir=bool(data["has_dynamic_write_redir"]),
            has_named_fd_redir=bool(data["has_named_fd_redir"]),
            redir_write_targets=tuple(str(t) for t in data["redir_write_targets"]),
            subcmds=tuple(OracleSubcmd.from_dict(s) for s in data["subcmds"]),
        )


def _resolve_bin_spec(spec: str) -> Optional[str]:
    val = spec.strip()
    if val.lower() in _DISABLED_BIN_VALUES:
        return None
    if os.path.sep in val or (os.path.altsep and os.path.altsep in val):
        return val if os.path.isfile(val) and os.access(val, os.X_OK) else None
    return shutil.which(val)


def find_shfmt(explicit: Optional[str] = None) -> Optional[str]:
    """Locate shfmt binary respecting explicit arg and SHFMT_BIN env override."""
    if explicit is not None:
        return _resolve_bin_spec(explicit)
    if "SHFMT_BIN" in os.environ:
        return _resolve_bin_spec(os.environ["SHFMT_BIN"])
    return shutil.which("shfmt")


def _run_shfmt_json(cmd: str, *, variant: str, shfmt_bin: str) -> Tuple[Optional[Dict[str, Any]], bool, str]:
    """Invoke shfmt --to-json on a single script; return (ast_dict, parse_error, stderr)."""
    try:
        raw_bytes = cmd.encode("utf-8", errors="strict")
    except UnicodeEncodeError:
        return None, True, "unicode encode error"
    proc = subprocess.run(
        [shfmt_bin, "-ln", variant, "--to-json"],
        input=raw_bytes,
        capture_output=True,
        timeout=15,
    )
    stderr = proc.stderr.decode("utf-8", errors="replace").strip()
    if proc.returncode != 0:
        return None, True, stderr
    stdout = proc.stdout.decode("utf-8", errors="replace").strip()
    if not stdout:
        return {"Stmts": []}, False, stderr
    try:
        data = json.loads(stdout)
    except json.JSONDecodeError as exc:
        return None, True, f"json decode error: {exc}"
    if not isinstance(data, dict):
        return None, True, "unexpected non-object json"
    return data, False, stderr


def get_shfmt_version(shfmt_bin: str) -> str:
    """Return shfmt --version output string."""
    proc = subprocess.run([shfmt_bin, "--version"], capture_output=True, text=True, timeout=10)
    if proc.returncode != 0:
        raise RuntimeError(f"shfmt --version failed ({proc.returncode}): {proc.stderr.strip()}")
    return proc.stdout.strip()


def _find_first_node_with_key(obj: Any, target_type: Optional[str] = None, key: str = "Op") -> Optional[Dict[str, Any]]:
    """Breadth/depth-first search for a dict matching target_type (if given) and containing key."""
    if isinstance(obj, dict):
        if (target_type is None or obj.get("Type") == target_type) and key in obj:
            return obj
        for v in obj.values():
            hit = _find_first_node_with_key(v, target_type, key)
            if hit is not None:
                return hit
    elif isinstance(obj, list):
        for item in obj:
            hit = _find_first_node_with_key(item, target_type, key)
            if hit is not None:
                return hit
    return None


def _get_stmts(node: Dict[str, Any]) -> List[Dict[str, Any]]:
    stmts = node.get("Stmts")
    if isinstance(stmts, list):
        return [s for s in stmts if isinstance(s, dict)]
    stmt_list = node.get("StmtList")
    if isinstance(stmt_list, dict) and isinstance(stmt_list.get("Stmts"), list):
        return [s for s in stmt_list["Stmts"] if isinstance(s, dict)]
    return []


def probe_shfmt_operators(shfmt_bin: str) -> Dict[str, Dict[Any, str]]:
    """Dynamically probe shfmt --to-json operator enum/string encodings."""
    redir_probes = [
        (">", ": > f"),
        (">>", ": >> f"),
        (">|", ": >| f"),
        ("&>", ": &> f"),
        ("&>>", ": &>> f"),
        ("<>", ": <> f"),
        (">&", ": >&2"),
        ("<", ": < f"),
        ("<&", ": <&0"),
        ("<<<", ": <<< x"),
        ("<<", ": <<EOF\nx\nEOF\n"),
        ("<<-", ": <<-EOF\n\tx\nEOF\n"),
    ]
    binary_probes = [
        ("&&", "true && true"),
        ("||", "true || true"),
        ("|", "true | true"),
        ("|&", "true |& true"),
    ]
    proc_probes = [
        ("<(", "cat <(true)"),
        (">(", "cat >(true)"),
    ]

    redir_map: Dict[Any, str] = {}
    for sym, snippet in redir_probes:
        ast, err, stderr = _run_shfmt_json(snippet, variant="bash", shfmt_bin=shfmt_bin)
        if err or ast is None:
            raise RuntimeError(f"shfmt --to-json probe failed for redirect {sym!r}: {stderr}")
        stmts = _get_stmts(ast)
        redirs = stmts[0].get("Redirs") if stmts else None
        if not isinstance(redirs, list) or not redirs or "Op" not in redirs[0]:
            raise RuntimeError(f"Unexpected AST layout probing redirect {sym!r}: {ast}")
        redir_map[redirs[0]["Op"]] = sym

    binary_map: Dict[Any, str] = {}
    for sym, snippet in binary_probes:
        ast, err, stderr = _run_shfmt_json(snippet, variant="bash", shfmt_bin=shfmt_bin)
        if err or ast is None:
            raise RuntimeError(f"shfmt --to-json probe failed for binary {sym!r}: {stderr}")
        node = _find_first_node_with_key(ast, "BinaryCmd", "Op")
        if node is None:
            raise RuntimeError(f"Unexpected AST layout probing binary {sym!r}: {ast}")
        binary_map[node["Op"]] = sym

    proc_map: Dict[Any, str] = {}
    for sym, snippet in proc_probes:
        ast, err, stderr = _run_shfmt_json(snippet, variant="bash", shfmt_bin=shfmt_bin)
        if err or ast is None:
            raise RuntimeError(f"shfmt --to-json probe failed for proc_subst {sym!r}: {stderr}")
        node = _find_first_node_with_key(ast, "ProcSubst", "Op")
        if node is None:
            raise RuntimeError(f"Unexpected AST layout probing proc_subst {sym!r}: {ast}")
        proc_map[node["Op"]] = sym

    result = {"redirect": redir_map, "binary": binary_map, "proc_subst": proc_map}
    _OPERATOR_CACHE[shfmt_bin] = result
    return {k: dict(v) for k, v in result.items()}


def _decode_dbl_quoted_lit(val: str) -> str:
    """Decode bash double-quoted backslash escapes in a Lit value."""
    if "\\" not in val:
        return val
    out: List[str] = []
    i, n = 0, len(val)
    while i < n:
        if val[i] == "\\" and i + 1 < n and val[i + 1] in ('"', "\\", "$", "`", "\n"):
            if val[i + 1] != "\n":
                out.append(val[i + 1])
            i += 2
        else:
            out.append(val[i])
            i += 1
    return "".join(out)


def _decode_unquoted_lit(val: str) -> Tuple[str, bool]:
    """Decode bash unquoted backslash escapes in a Lit value; return (decoded, is_pure_unquoted)."""
    if "\\" not in val:
        return val, True
    out: List[str] = []
    i, n = 0, len(val)
    while i < n:
        if val[i] == "\\" and i + 1 < n:
            if val[i + 1] != "\n":
                out.append(val[i + 1])
            i += 2
        else:
            out.append(val[i])
            i += 1
    return "".join(out), False


def _is_fd_dup_target(op_sym: str, word_val: Optional[str], is_static_unquoted: bool) -> bool:
    if not op_sym.endswith(">&") or word_val is None:
        return False
    if not is_static_unquoted:
        return False
    return word_val.isdigit() or word_val == "-" or (word_val.endswith("-") and word_val[:-1].isdigit())


class _AstWalker:
    def __init__(self, op_maps: Dict[str, Dict[Any, str]]) -> None:
        self.redir_ops = op_maps["redirect"]
        self.binary_ops = op_maps["binary"]
        self.has_or = False
        self.has_subshell = False
        self.has_cmd_subst = False
        self.has_proc_subst = False
        self.has_ansi_c = False
        self.has_heredoc_cmd_subst = False
        self.has_compound = False
        self.has_arithm = False
        self.has_dynamic_write_redir = False
        self.has_named_fd_redir = False
        self.redir_write_targets: List[str] = []
        self.subcmds: List[OracleSubcmd] = []

    def walk_file(self, ast: Dict[str, Any]) -> None:
        for stmt in _get_stmts(ast):
            self.walk_stmt(stmt, is_piped_in=False)

    def _inspect_word(self, word: Any, *, in_dq: bool = False) -> Tuple[Optional[str], bool]:
        """Inspect a Word or WordPart list; return (static_text_or_None, is_purely_unquoted_lit)."""
        if not isinstance(word, dict):
            return None, False
        parts = word.get("Parts")
        if not isinstance(parts, list):
            if "Value" in word and word.get("Type") in (None, "Lit"):
                return str(word["Value"]), True
            return None, False

        static_chunks: List[str] = []
        is_static = True
        is_unquoted_lit = True

        for part in parts:
            if not isinstance(part, dict):
                is_static = False
                continue
            ptype = part.get("Type")
            if ptype == "Lit" or (ptype is None and "Value" in part and "Dollar" not in part):
                val = str(part.get("Value", ""))
                if in_dq:
                    val = _decode_dbl_quoted_lit(val)
                    is_unquoted_lit = False
                else:
                    val, lit_uq = _decode_unquoted_lit(val)
                    if not lit_uq:
                        is_unquoted_lit = False
                static_chunks.append(val)
            elif ptype == "SglQuoted":
                is_unquoted_lit = False
                if part.get("Dollar"):
                    self.has_ansi_c = True
                    is_static = False
                else:
                    static_chunks.append(str(part.get("Value", "")))
            elif ptype == "DblQuoted":
                is_unquoted_lit = False
                if part.get("Dollar"):
                    is_static = False
                dq_parts = part.get("Parts")
                if dq_parts is None:
                    pass
                elif isinstance(dq_parts, list):
                    sub_val, _ = self._inspect_word({"Parts": dq_parts}, in_dq=True)
                    if sub_val is None or part.get("Dollar"):
                        is_static = False
                    else:
                        static_chunks.append(sub_val)
                else:
                    is_static = False
            elif ptype == "CmdSubst":
                self.has_cmd_subst = True
                is_static = False
                is_unquoted_lit = False
                for st in _get_stmts(part):
                    self.walk_stmt(st, is_piped_in=False)
            elif ptype == "ProcSubst":
                self.has_proc_subst = True
                is_static = False
                is_unquoted_lit = False
                for st in _get_stmts(part):
                    self.walk_stmt(st, is_piped_in=False)
            elif ptype == "ArithmExp":
                self.has_arithm = True
                is_static = False
                is_unquoted_lit = False
                self._walk_arithm_expr(part.get("X"))
            elif ptype == "ParamExp":
                is_static = False
                is_unquoted_lit = False
                self._walk_any_nested(part)
            else:
                is_static = False
                is_unquoted_lit = False
                self._walk_any_nested(part)

        return ("".join(static_chunks) if is_static else None), (is_static and is_unquoted_lit)

    def _walk_any_nested(self, node: Any) -> None:
        if isinstance(node, dict):
            ntype = node.get("Type")
            if ntype == "CmdSubst":
                self.has_cmd_subst = True
                for st in _get_stmts(node):
                    self.walk_stmt(st, is_piped_in=False)
                return
            if ntype == "ProcSubst":
                self.has_proc_subst = True
                for st in _get_stmts(node):
                    self.walk_stmt(st, is_piped_in=False)
                return
            if ntype == "ArithmExp":
                self.has_arithm = True
            if ntype == "SglQuoted" and node.get("Dollar"):
                self.has_ansi_c = True
            if "Parts" in node and isinstance(node["Parts"], list):
                self._inspect_word(node)
                return
            for k, v in node.items():
                if k != "Type":
                    self._walk_any_nested(v)
        elif isinstance(node, list):
            for item in node:
                self._walk_any_nested(item)

    def _walk_arithm_expr(self, expr: Any) -> None:
        if isinstance(expr, dict):
            if "Parts" in expr and isinstance(expr["Parts"], list):
                self._inspect_word(expr)
                return
            for v in expr.values():
                self._walk_arithm_expr(v)
        elif isinstance(expr, list):
            for item in expr:
                self._walk_arithm_expr(item)

    def _inspect_hdoc(self, hdoc: Dict[str, Any]) -> None:
        parts = hdoc.get("Parts")
        if not isinstance(parts, list):
            return
        for part in parts:
            if not isinstance(part, dict):
                continue
            ptype = part.get("Type")
            if ptype in ("CmdSubst", "ProcSubst", "ArithmExp", "ParamExp"):
                self.has_heredoc_cmd_subst = True
            if ptype == "CmdSubst":
                self.has_cmd_subst = True
                for st in _get_stmts(part):
                    self.walk_stmt(st, is_piped_in=False)
            elif ptype == "ProcSubst":
                self.has_proc_subst = True
                for st in _get_stmts(part):
                    self.walk_stmt(st, is_piped_in=False)
            elif ptype == "ArithmExp":
                self.has_arithm = True
                self._walk_arithm_expr(part.get("X"))
            elif ptype not in ("Lit", None):
                self._walk_any_nested(part)

    def _process_redirs(self, redirs: Any) -> Tuple[Tuple[str, ...], bool, bool, bool]:
        if not isinstance(redirs, list):
            return (), False, False, False
        write_targets: List[str] = []
        has_dyn_write = False
        has_named_fd = False
        has_in = False

        for r in redirs:
            if not isinstance(r, dict):
                continue
            op_sym = self.redir_ops.get(r.get("Op"), "")
            is_write = op_sym in _WRITE_REDIR_OPS
            if op_sym in _IN_REDIR_OPS:
                has_in = True

            n_node = r.get("N")
            n_val = n_node.get("Value") if isinstance(n_node, dict) else None
            if is_write and isinstance(n_val, str) and n_val and not n_val.isdigit():
                has_named_fd = True
                self.has_named_fd_redir = True

            word = r.get("Word")
            target_val, is_uq_lit = self._inspect_word(word)

            if is_write:
                if target_val is None:
                    has_dyn_write = True
                    self.has_dynamic_write_redir = True
                elif _is_fd_dup_target(op_sym, target_val, is_uq_lit):
                    pass
                elif target_val and target_val != "/dev/null":
                    write_targets.append(target_val)
                    self.redir_write_targets.append(target_val)

            hdoc = r.get("Hdoc")
            if isinstance(hdoc, dict):
                self._inspect_hdoc(hdoc)

        return tuple(write_targets), has_dyn_write, has_named_fd, has_in

    def _extract_assigns(self, assign_nodes: Any) -> Tuple[Tuple[str, bool, Optional[str]], ...]:
        if not isinstance(assign_nodes, list):
            return ()
        out: List[Tuple[str, bool, Optional[str]]] = []
        for a in assign_nodes:
            if not isinstance(a, dict):
                continue
            name_node = a.get("Name")
            name = str(name_node.get("Value", "")) if isinstance(name_node, dict) else ""
            if not name:
                continue
            is_append = bool(a.get("Append"))
            if a.get("Array") is not None:
                self._walk_any_nested(a["Array"])
                val: Optional[str] = None
            elif a.get("Value") is not None:
                val, _ = self._inspect_word(a["Value"])
            elif a.get("Naked"):
                val = None
            else:
                val = ""
            if a.get("Index") is not None:
                self._walk_arithm_expr(a["Index"])
            out.append((name, is_append, val))
        return tuple(out)

    def walk_stmt(self, stmt: Dict[str, Any], *, is_piped_in: bool) -> None:
        if not isinstance(stmt, dict):
            return
        sc_redirs, sc_dyn_w, sc_named_fd, sc_in = self._process_redirs(stmt.get("Redirs"))
        cmd = stmt.get("Cmd")
        if not isinstance(cmd, dict):
            if sc_redirs or sc_dyn_w or sc_named_fd or sc_in:
                self.subcmds.append(
                    OracleSubcmd(
                        static_words=(),
                        has_dynamic_word=False,
                        assigns=(),
                        redir_write_targets=sc_redirs,
                        has_dynamic_write_redir=sc_dyn_w,
                        has_named_fd_redir=sc_named_fd,
                        has_in_redir=sc_in,
                        is_piped_in=is_piped_in,
                    )
                )
            return

        ctype = cmd.get("Type")
        if ctype == "CallExpr":
            assigns = self._extract_assigns(cmd.get("Assigns"))
            words: List[Optional[str]] = []
            has_dyn_word = False
            args = cmd.get("Args")
            if isinstance(args, list):
                for w in args:
                    val, _ = self._inspect_word(w)
                    words.append(val)
                    if val is None:
                        has_dyn_word = True
            self.subcmds.append(
                OracleSubcmd(
                    static_words=tuple(words),
                    has_dynamic_word=has_dyn_word,
                    assigns=assigns,
                    redir_write_targets=sc_redirs,
                    has_dynamic_write_redir=sc_dyn_w,
                    has_named_fd_redir=sc_named_fd,
                    has_in_redir=sc_in,
                    is_piped_in=is_piped_in,
                )
            )
        elif ctype == "DeclClause":
            variant_node = cmd.get("Variant")
            vname = str(variant_node.get("Value", "")) if isinstance(variant_node, dict) else ""
            assigns = self._extract_assigns(cmd.get("Args"))
            words_d: List[Optional[str]] = [vname] if vname else []
            has_dyn = False
            for name, is_app, val in assigns:
                if val is None:
                    words_d.append(None)
                    has_dyn = True
                else:
                    words_d.append(f"{name}{'+=' if is_app else '='}{val}")
            self.subcmds.append(
                OracleSubcmd(
                    static_words=tuple(words_d),
                    has_dynamic_word=has_dyn,
                    assigns=assigns,
                    redir_write_targets=sc_redirs,
                    has_dynamic_write_redir=sc_dyn_w,
                    has_named_fd_redir=sc_named_fd,
                    has_in_redir=sc_in,
                    is_piped_in=is_piped_in,
                )
            )
        elif ctype == "BinaryCmd":
            op_sym = self.binary_ops.get(cmd.get("Op"), "")
            if op_sym == "||":
                self.has_or = True
            y_piped = op_sym in _PIPE_BINARY_OPS
            if isinstance(cmd.get("X"), dict):
                self.walk_stmt(cmd["X"], is_piped_in=is_piped_in)
            if isinstance(cmd.get("Y"), dict):
                self.walk_stmt(cmd["Y"], is_piped_in=(y_piped or is_piped_in))
        elif ctype == "Subshell":
            self.has_subshell = True
            self.has_compound = True
            for st in _get_stmts(cmd):
                self.walk_stmt(st, is_piped_in=is_piped_in)
        elif ctype == "Block":
            self.has_compound = True
            for st in _get_stmts(cmd):
                self.walk_stmt(st, is_piped_in=is_piped_in)
        elif ctype == "IfClause":
            self.has_compound = True
            for key in ("Cond", "Then"):
                if isinstance(cmd.get(key), list):
                    for st in cmd[key]:
                        self.walk_stmt(st, is_piped_in=False)
            if isinstance(cmd.get("Else"), dict):
                self.walk_stmt({"Cmd": cmd["Else"]}, is_piped_in=False)
        elif ctype == "WhileClause":
            self.has_compound = True
            for key in ("Cond", "Do"):
                if isinstance(cmd.get(key), list):
                    for st in cmd[key]:
                        self.walk_stmt(st, is_piped_in=False)
        elif ctype == "ForClause":
            self.has_compound = True
            loop = cmd.get("Loop")
            if isinstance(loop, dict):
                if loop.get("Type") == "CStyleLoop":
                    self.has_arithm = True
                    self._walk_arithm_expr(loop)
                elif isinstance(loop.get("Items"), list):
                    for w in loop["Items"]:
                        self._inspect_word(w)
            if isinstance(cmd.get("Do"), list):
                for st in cmd["Do"]:
                    self.walk_stmt(st, is_piped_in=False)
        elif ctype == "CaseClause":
            self.has_compound = True
            self._inspect_word(cmd.get("Word"))
            items = cmd.get("Items")
            if isinstance(items, list):
                for item in items:
                    if not isinstance(item, dict):
                        continue
                    for pat in item.get("Patterns") or ():
                        self._inspect_word(pat)
                    for st in _get_stmts(item):
                        self.walk_stmt(st, is_piped_in=False)
        elif ctype == "FuncDecl":
            self.has_compound = True
            if isinstance(cmd.get("Body"), dict):
                self.walk_stmt(cmd["Body"], is_piped_in=False)
        elif ctype == "ArithmCmd":
            self.has_compound = True
            self.has_arithm = True
            self._walk_arithm_expr(cmd.get("X"))
        elif ctype == "LetClause":
            self.has_compound = True
            self.has_arithm = True
            for ex in cmd.get("Exprs") or ():
                self._walk_arithm_expr(ex)
        elif ctype == "TestClause":
            self.has_compound = True
            self._walk_any_nested(cmd.get("X"))
        elif ctype == "TimeClause":
            if isinstance(cmd.get("Stmt"), dict):
                self.walk_stmt(cmd["Stmt"], is_piped_in=is_piped_in)
        elif ctype == "CoprocClause":
            self.has_compound = True
            if isinstance(cmd.get("Stmt"), dict):
                self.walk_stmt(cmd["Stmt"], is_piped_in=False)
        else:
            self.has_compound = True
            self._walk_any_nested(cmd)


def parse_with_shfmt(cmd: str, *, variant: str = "bash", shfmt_bin: Optional[str] = None) -> OracleSummary:
    """Parse a single shell command using shfmt --to-json and normalize to OracleSummary."""
    bin_path = shfmt_bin or find_shfmt()
    if not bin_path:
        raise RuntimeError("shfmt binary not found (or disabled via SHFMT_BIN)")
    op_maps = _OPERATOR_CACHE.get(bin_path)
    if op_maps is None:
        op_maps = probe_shfmt_operators(bin_path)

    ast, parse_error, _ = _run_shfmt_json(cmd, variant=variant, shfmt_bin=bin_path)
    if parse_error or ast is None:
        return OracleSummary(
            variant=variant,
            parse_error=True,
            has_or=False,
            has_subshell=False,
            has_cmd_subst=False,
            has_proc_subst=False,
            has_ansi_c=False,
            has_heredoc_cmd_subst=False,
            has_compound=False,
            has_arithm=False,
            has_dynamic_write_redir=False,
            has_named_fd_redir=False,
            redir_write_targets=(),
            subcmds=(),
        )

    walker = _AstWalker(op_maps)
    walker.walk_file(ast)
    return OracleSummary(
        variant=variant,
        parse_error=False,
        has_or=walker.has_or,
        has_subshell=walker.has_subshell,
        has_cmd_subst=walker.has_cmd_subst,
        has_proc_subst=walker.has_proc_subst,
        has_ansi_c=walker.has_ansi_c,
        has_heredoc_cmd_subst=walker.has_heredoc_cmd_subst,
        has_compound=walker.has_compound,
        has_arithm=walker.has_arithm,
        has_dynamic_write_redir=walker.has_dynamic_write_redir,
        has_named_fd_redir=walker.has_named_fd_redir,
        redir_write_targets=tuple(walker.redir_write_targets),
        subcmds=tuple(walker.subcmds),
    )


def parse_batch_with_shfmt(
    cases: Sequence[Dict[str, Any]], *, shfmt_bin: str, max_workers: int = 8
) -> List[Dict[str, Any]]:
    """Parse a sequence of case dicts in parallel using ThreadPoolExecutor."""
    if shfmt_bin not in _OPERATOR_CACHE:
        probe_shfmt_operators(shfmt_bin)

    def _run_one(case: Dict[str, Any]) -> Dict[str, Any]:
        summary = parse_with_shfmt(
            case["cmd"],
            variant=case.get("variant", "bash"),
            shfmt_bin=shfmt_bin,
        )
        out = dict(case)
        out["oracle"] = summary.to_dict()
        return out

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        return list(pool.map(_run_one, cases))


def load_golden_snapshot(path: Path = GOLDEN_SNAPSHOT_PATH) -> List[Dict[str, Any]]:
    """Load deterministic JSONL golden snapshot records."""
    records: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if stripped:
                records.append(json.loads(stripped))
    return records


def save_golden_snapshot(records: Sequence[Dict[str, Any]], path: Path = GOLDEN_SNAPSHOT_PATH) -> None:
    """Save deterministic JSONL golden snapshot records (sort_keys=True, ensure_ascii=True)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps(rec, sort_keys=True, ensure_ascii=True) + "\n" for rec in records]
    path.write_text("".join(lines), encoding="utf-8")


def _case(
    case_id: str,
    cmd: str,
    *,
    variant: str = "bash",
    category: str = "general",
    expect_exact_parity: bool = True,
    known_gap: Optional[str] = None,
) -> Dict[str, Any]:
    return {
        "id": case_id,
        "cmd": cmd,
        "variant": variant,
        "category": category,
        "expect_exact_parity": expect_exact_parity,
        "known_gap": known_gap,
    }


CURATED_CASES: List[Dict[str, Any]] = [
    # --- Simple readonly commands (exact parity) ---
    _case("simple_ls", "ls -la", category="simple_readonly"),
    _case("simple_git_status", "git status -s", category="simple_readonly"),
    _case("simple_pytest", "pytest -q tests/test_foo.py", category="simple_readonly"),
    _case("simple_grep", 'grep -rn "pattern" src/', category="simple_readonly"),
    # --- Quoting and line continuations ---
    _case("quote_single_metachars", "echo 'hello > evil.txt | cat && false'", category="quoting"),
    _case("quote_double_escapes", r'echo "hello \"world\" \$HOME"', category="quoting"),
    _case("quote_line_continuation", "echo hello \\\nworld", category="quoting"),
    _case("quote_empty_arg", 'echo "" ok', category="quoting"),
    _case("comment_after_space", "echo ok # trailing comment", category="quoting"),
    _case("hash_inside_word", "echo foo#bar", category="quoting"),
    # --- Pipelines and chaining ---
    _case("pipe_three_stage", "cat foo.txt | grep bar | wc -l", category="pipelines"),
    _case("pipe_stderr_and", "cat foo.txt |& grep err", category="pipelines"),
    _case("chain_and", "ls -la && git diff --stat", category="chaining"),
    _case("chain_semicolon", "echo a ; echo b", category="chaining"),
    _case("chain_newline", "echo a\necho b", category="chaining"),
    # --- Static redirections ---
    _case("redir_gt", "echo hi > out.txt", category="redir_static"),
    _case("redir_append", "echo hi >> out.txt", category="redir_static"),
    _case(
        "redir_clobber",
        "echo hi >| out.txt",
        category="redir_static",
        known_gap="exact_parity: shell_tokens.py splits '>|' clobber redirect on '|' into two subcmds (redir_targets=[], len(subcmds)=2)",
    ),
    _case(
        "redir_clobber_readonly_sink",
        "echo hi >| ls",
        category="redir_static",
        expect_exact_parity=False,
        known_gap="S2: shell_tokens.py splits '>|' on '|' so 'ls' is parsed as piped readonly verb with redir_targets=[] and has_unv=False",
    ),
    _case("redir_amp_gt", "echo hi &> out.txt", category="redir_static"),
    _case("redir_amp_append", "echo hi &>> out.txt", category="redir_static"),
    _case("redir_fd2", "cat foo.txt 2> err.txt", category="redir_static"),
    _case("redir_nospace", "echo hi>out.txt", category="redir_static"),
    _case("redir_dev_null", "echo hi > /dev/null", category="redir_static"),
    _case("redir_fd_dup", "echo hi 2>&1", category="redir_static"),
    _case("redir_in_and_out", "cat < in.txt > out.txt", category="redir_static"),
    _case("redir_readwrite", "cat <> rw.txt", category="redir_static"),
    _case("redir_prefix_before_verb", "2>err.txt echo hi", category="redir_static"),
    # --- Heredocs & herestrings ---
    _case("heredoc_quoted_subst", "cat <<'EOF'\nhello $(whoami)\nEOF\n", category="heredoc"),
    _case("heredoc_bs_quoted", "cat <<\\EOF\nhello $(whoami)\nEOF\n", category="heredoc"),
    _case("heredoc_tab_strip_quoted", "cat <<-'EOF'\n\thello\nEOF\n", category="heredoc"),
    _case("herestring_static", 'cat <<< "hello world"', category="heredoc"),
    _case("heredoc_unquoted_cmd_subst", "cat <<EOF\nhello $(id)\nEOF\n", category="heredoc_subst", expect_exact_parity=False),
    _case("heredoc_unquoted_plain", "cat <<EOF\nplain text\nEOF\n", category="heredoc_subst", expect_exact_parity=False),
    # --- Env assignments ---
    _case("env_safe_prefix", "FOO=bar echo ok", category="env"),
    _case("env_append_safe", "FOO+=baz echo ok", category="env"),
    _case("env_lc_all_git", "LC_ALL=C git status", category="env"),
    _case("env_ld_preload", "LD_PRELOAD=/tmp/evil.so ls", category="env_dangerous", expect_exact_parity=False),
    _case("env_bash_env", "BASH_ENV=/tmp/evil.sh ls", category="env_dangerous", expect_exact_parity=False),
    _case("env_git_ssh_cmd", 'GIT_SSH_COMMAND="evil" git status', category="env_dangerous", expect_exact_parity=False),
    _case("env_export_ld_preload", "export LD_PRELOAD=/tmp/evil.so", category="env_dangerous", expect_exact_parity=False),
    # --- POSIX variant ---
    _case("posix_pipe", "echo 'a && b' | wc -c", variant="posix", category="posix"),
    _case("posix_redir", "ls -la > out.txt", variant="posix", category="posix"),
    # --- Adversarial / fail-closed constructs (S1-S5) ---
    _case("or_operator", "false || echo fallback", category="or_op", expect_exact_parity=False),
    _case("cmd_subst_dollar", "echo $(whoami)", category="cmd_subst", expect_exact_parity=False),
    _case("cmd_subst_backtick", "echo `id`", category="cmd_subst", expect_exact_parity=False),
    _case("cmd_subst_nested_redir", "echo $(echo hi > evil.txt)", category="cmd_subst", expect_exact_parity=False),
    _case("proc_subst_in", "diff <(ls a) <(ls b)", category="proc_subst", expect_exact_parity=False),
    _case("proc_subst_out_redir", "echo hi > >(cat)", category="proc_subst", expect_exact_parity=False),
    _case("subshell_cd", "(cd /tmp && ls)", category="subshell", expect_exact_parity=False),
    _case("ansi_c_newline", "echo $'hello\\nworld'", category="ansi_c", expect_exact_parity=False),
    _case("dyn_redir_var", "echo hi > $OUT_FILE", category="redir_dynamic", expect_exact_parity=False),
    _case("dyn_redir_glob", "echo hi > out_*.txt", category="redir_dynamic", expect_exact_parity=False),
    _case("named_fd_redir_file", "echo hi {fd}>out.txt", category="redir_named_fd", expect_exact_parity=False),
    _case(
        "named_fd_redir_dup",
        "echo hi {fd}>&2",
        category="redir_named_fd",
        expect_exact_parity=False,
        known_gap="S3: Bash named-FD duplication '{fd}>&2' is tokenized as arg '{fd}' + '>&' + '2' without setting has_unv=True",
    ),
    # --- Compound & arithmetic ---
    _case("compound_if", "if true; then echo ok; fi", category="compound", expect_exact_parity=False),
    _case("compound_for", 'for f in a b; do echo "$f"; done', category="compound", expect_exact_parity=False),
    _case("compound_case", 'case "$x" in a) echo 1;; esac', category="compound", expect_exact_parity=False),
    _case("compound_func", "foo() { echo hi; }", category="compound", expect_exact_parity=False),
    _case("arithm_exp", "echo $((1 + 2))", category="arithm", expect_exact_parity=False),
    _case("arithm_cmd", "((x = 1 + 2))", category="arithm", expect_exact_parity=False),
    # --- Parse errors (S1) ---
    _case("parse_err_unclosed_dq", 'echo "unclosed', category="parse_error", expect_exact_parity=False),
    _case("parse_err_unclosed_sq", "echo 'unclosed", category="parse_error", expect_exact_parity=False),
    _case(
        "parse_err_unclosed_if",
        "if true; then echo ok",
        category="parse_error",
        expect_exact_parity=False,
        known_gap="S1: unclosed compound 'if true; then echo ok' strips 'if'/'then' via _LEADING_GROUPING_WORDS without flagging has_unclosed=True or has_unv=True",
    ),
    _case("parse_err_unclosed_heredoc", "cat <<EOF\nhello", category="parse_error", expect_exact_parity=False),
    _case("parse_err_unclosed_subst", "echo $(unclosed", category="parse_error", expect_exact_parity=False),
]


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Generate or verify shfmt --to-json golden snapshot.")
    parser.add_argument("--generate", action="store_true", help="Regenerate tests/fixtures/shell_oracle_golden.jsonl")
    parser.add_argument("--shfmt", default=None, help="Explicit path to shfmt binary")
    parser.add_argument("--out", type=Path, default=GOLDEN_SNAPSHOT_PATH, help="Output JSONL path")
    args = parser.parse_args(argv)

    shfmt_bin = find_shfmt(args.shfmt)
    if not shfmt_bin:
        print("shfmt binary not found (or disabled)", file=sys.stderr)
        return 2
    records = parse_batch_with_shfmt(CURATED_CASES, shfmt_bin=shfmt_bin)
    if args.generate:
        save_golden_snapshot(records, args.out)
        print(f"Wrote {len(records)} records to {args.out}")
    else:
        print(f"Parsed {len(records)} curated cases using {shfmt_bin} ({get_shfmt_version(shfmt_bin)})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
