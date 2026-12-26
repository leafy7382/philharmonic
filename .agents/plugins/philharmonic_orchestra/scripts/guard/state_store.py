"""State persistence, JSON transactions, and per-process flock management."""
from __future__ import annotations

import contextlib, fcntl, json, os, re, threading, time
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple, cast

from guard.constants import MAX_STATE_INVOCATION_HISTORY, MAX_STATE_LIST_ENTRIES, PENDING_SPAWN_TTL_SECONDS, PROJECT_ROOT, SLASH_COMMAND_RE
from guard.types import CircuitBreakerState, GuardState, HookPayload, LockEntry, SubagentRecord, TestReceipt, TranscriptStartInfo

_SUBAGENT_CONTRACT_TASK_RE = re.compile(r"(?:^\s*|\bcontent=)TASK:\s*\S", re.M)
_SUBAGENT_CONTRACT_HDR_RE = re.compile(r"(?:^\s*|\bcontent=)(?:ALLOWED_FILES|REPORT FORMAT|RULES|REVIEW_LENS|SPEC_FILE):", re.M)
_SUBAGENT_SENDER_RE = re.compile(r"\bsender=([0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12})\b", re.I)

_LOCK_REGISTRY: Dict[str, LockEntry] = {}
_LOCK_REGISTRY_LOCK = threading.RLock()


def _state_file_path(payload: HookPayload) -> Path:
    artifact_dir = payload.get("artifactDirectoryPath")
    base = Path(artifact_dir) if artifact_dir else (PROJECT_ROOT / ".agents" / ".state")
    base.mkdir(parents=True, exist_ok=True)
    return base / "orchestrator_state.json"


def _resolve_state_path(payload_or_path: Any) -> Path:
    if isinstance(payload_or_path, Path):
        return payload_or_path
    return Path(payload_or_path) if isinstance(payload_or_path, str) else _state_file_path(payload_or_path)


def _current_invocation_key(payload: HookPayload, state: GuardState) -> str:
    """Return invocation key from payload (if non-zero) or persisted state from PreInvocation."""
    inv = payload.get("invocationNum")
    return str(inv) if (inv is not None and inv != 0 and inv != "0") else str(state.get("current_invocation_num", 0))


def _default_state() -> GuardState:
    return {
        "active": False,
        "session_evaluated": False,
        "isolation_reminded_invocations": [],
        "recorded_spawn_calls": [],
        "pending_spawns": [],
        "subagents": {},
        "stop_reminded_executions": [],
        "direct_budget": {},
        "test_receipt": {"mutation_epoch": 0},
        "circuit_breaker": {"failure_streak": 0, "tripped": False, "seen_failures": [], "last_error": "", "replan_count": 0},
        "plan_execute_phase": False,
        "plan_execute_consumed": False,
        "plan_execute_user_input": None,
        "plan_execute_turn_finished": False,
        "plan_allowed_files": None,
        "active_eval_cmd": None,
        "cohorts": {},
        "councils": {},
        "swarm_workers": {},
        "current_invocation_num": 0,
    }


def _prune_dict(bucket: Any, limit: int, key_fn: Callable[[Any], Any]) -> None:
    if isinstance(bucket, dict) and len(bucket) > limit:
        for old_key in sorted(bucket.keys(), key=key_fn)[:-limit]:
            bucket.pop(old_key, None)


def _trim_list(items: Any) -> None:
    if isinstance(items, list) and len(items) > MAX_STATE_LIST_ENTRIES:
        del items[:-MAX_STATE_LIST_ENTRIES]


def _created_at_sort_key(group: Dict[str, Any]) -> Callable[[Any], float]:
    return lambda k: float(group[k].get("created_at", 0) or 0) if isinstance(group.get(k), dict) else 0.0


def _prune_state(state: GuardState) -> None:
    """Bound per-invocation dictionaries and deduplication lists so state files cannot grow without limit."""
    _prune_dict(state.get("direct_budget"), MAX_STATE_INVOCATION_HISTORY, lambda k: int(k) if str(k).isdigit() else -1)
    _trim_list(state.get("isolation_reminded_invocations"))
    _trim_list(state.get("recorded_spawn_calls"))
    _trim_list(state.get("stop_reminded_executions"))

    if isinstance(pending := state.get("pending_spawns"), list):
        cutoff = time.time() - (PENDING_SPAWN_TTL_SECONDS * 5)
        filtered: List[SubagentRecord] = []
        for p in pending:
            if isinstance(p, dict) and "spawned_at" in p:
                try:
                    if float(p["spawned_at"]) < cutoff:
                        continue
                except (ValueError, TypeError):
                    pass
            filtered.append(p)
        state["pending_spawns"] = filtered[-MAX_STATE_LIST_ENTRIES:]

    cb = state.get("circuit_breaker")
    if isinstance(cb, dict):
        _trim_list(cb.get("seen_failures"))

    for group, inner_keys in (
        (state.get("cohorts"), ("succeeded", "failed")),
        (state.get("councils"), ("proposers", "judges", "synthesizers", "models")),
    ):
        if isinstance(group, dict):
            for entry in group.values():
                if isinstance(entry, dict):
                    for k in inner_keys:
                        _trim_list(entry.get(k))
            _prune_dict(group, MAX_STATE_INVOCATION_HISTORY, _created_at_sort_key(group))

    if isinstance(sw := state.get("swarm_workers"), dict) and len(sw) > MAX_STATE_LIST_ENTRIES:
        killed = sorted((k for k, v in sw.items() if isinstance(v, dict) and v.get("status") == "killed"), key=lambda k: float(sw[k].get("spawned_at", 0) or 0))
        for old_key in killed[: len(sw) - MAX_STATE_LIST_ENTRIES]:
            sw.pop(old_key, None)


def _safe_close_lock(fd: int, unlock: bool = False) -> None:
    if fd < 0:
        return
    for op in ((lambda: fcntl.flock(fd, fcntl.LOCK_UN),) if unlock else ()) + (lambda: os.close(fd),):
        try:
            op()
        except OSError:
            pass


def _acquire_file_lock(lock_path: Path, mode: int) -> int:
    """Open and flock lock_path with mode (LOCK_EX/LOCK_SH); return fd or -1 on OSError."""
    fd = -1
    try:
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(str(lock_path), os.O_RDWR | os.O_CREAT, 0o666)
        fcntl.flock(fd, mode)
        return fd
    except OSError:
        _safe_close_lock(fd)
        return -1


@contextlib.contextmanager
def state_transaction(payload_or_path: Any) -> Iterator[None]:
    """Re-entrant cross-process lock manager for state file read-modify-write transactions."""
    lock_path = _resolve_state_path(payload_or_path).with_suffix(".lock")
    canon_key = str(lock_path.resolve())
    with _LOCK_REGISTRY_LOCK:
        if (entry := _LOCK_REGISTRY.get(canon_key)) is not None:
            entry.depth += 1
        else:
            _LOCK_REGISTRY[canon_key] = LockEntry(fd=_acquire_file_lock(lock_path, fcntl.LOCK_EX), depth=1)
    try:
        yield
    finally:
        with _LOCK_REGISTRY_LOCK:
            if (entry := _LOCK_REGISTRY.get(canon_key)) is not None:
                entry.depth -= 1
                if entry.depth <= 0:
                    _safe_close_lock(entry.fd, unlock=True)
                    _LOCK_REGISTRY.pop(canon_key, None)


def _has_other_locked_path(payload_or_path: Any) -> bool:
    """Return True if a state_transaction lock is currently held for a different state file."""
    canon_key = str(_resolve_state_path(payload_or_path).with_suffix(".lock").resolve())
    with _LOCK_REGISTRY_LOCK:
        return any(k != canon_key for k in _LOCK_REGISTRY)


def _normalize_loaded_state(data: Any) -> GuardState:
    if not isinstance(data, dict):
        return _default_state()
    defaults = cast(Dict[str, Any], _default_state())
    for k, v in defaults.items():
        data.setdefault(k, v)
    for k in ("subagents", "direct_budget", "cohorts", "councils", "swarm_workers"):
        if not isinstance(data.get(k), dict):
            data[k] = {}
    for k in ("pending_spawns", "recorded_spawn_calls", "isolation_reminded_invocations", "stop_reminded_executions"):
        if not isinstance(data.get(k), list):
            data[k] = []
    if not isinstance(cb := data.get("circuit_breaker"), dict):
        data["circuit_breaker"] = defaults["circuit_breaker"]
    else:
        for int_key in ("failure_streak", "replan_count"):
            if not isinstance(val := cb.get(int_key), int) or isinstance(val, bool):
                cb[int_key] = 0
        if not isinstance(cb.get("seen_failures"), list):
            cb["seen_failures"] = []
    if not isinstance(tr := data.get("test_receipt"), dict):
        data["test_receipt"] = {"dirty": False, "verified": False, "last_test_cmd": "", "mutation_epoch": 0}
    else:
        for int_key in ("mutation_epoch", "audited_epoch"):
            if (int_key in tr or int_key == "mutation_epoch") and (not isinstance(val := tr.get(int_key), int) or isinstance(val, bool)):
                tr[int_key] = 0
    return cast(GuardState, data)


def _load_state(payload_or_path: Any) -> GuardState:
    path = _resolve_state_path(payload_or_path)
    if not path.exists():
        return _default_state()
    lock_path = path.with_suffix(".lock")
    with _LOCK_REGISTRY_LOCK:
        already_locked = str(lock_path.resolve()) in _LOCK_REGISTRY
    try:
        is_non_empty = path.stat().st_size > 0
    except OSError:
        is_non_empty = False

    def _read_locked() -> GuardState:
        try:
            with open(path, "r", encoding="utf-8") as fh:
                return _normalize_loaded_state(json.load(fh))
        except json.JSONDecodeError:
            if is_non_empty:
                corrupt = _default_state()
                corrupt["active"] = corrupt["session_evaluated"] = True
                return corrupt
            return _default_state()
        except OSError:
            return _default_state()

    if already_locked:
        return _read_locked()
    fd = _acquire_file_lock(lock_path, fcntl.LOCK_SH)
    if fd < 0:
        return _default_state()
    try:
        return _read_locked()
    finally:
        _safe_close_lock(fd, unlock=True)


def _save_state(payload_or_path: Any, state: GuardState) -> None:
    path = _resolve_state_path(payload_or_path)
    _prune_state(state)
    with state_transaction(path):
        try:
            import tempfile

            path.parent.mkdir(parents=True, exist_ok=True)
            fd, tmp_path = tempfile.mkstemp(prefix=".orch_state_", suffix=".tmp", dir=str(path.parent))
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as fh:
                    json.dump(state, fh, indent=2, sort_keys=True)
                    fh.flush()
                    os.fsync(fh.fileno())
                os.replace(tmp_path, path)
            except Exception:
                if os.path.exists(tmp_path):
                    try:
                        os.unlink(tmp_path)
                    except OSError:
                        pass
        except OSError:
            pass


def _get_circuit_breaker(state: GuardState, payload: Optional[HookPayload] = None) -> CircuitBreakerState:
    cb_root = state.get("circuit_breaker")
    if not isinstance(cb_root, dict) or "failure_streak" not in cb_root:
        cb_new: CircuitBreakerState = {"failure_streak": 0, "tripped": False, "seen_failures": [], "last_error": "", "replan_count": 0}
        state["circuit_breaker"] = cb_new
        cb_root = cb_new
    if not isinstance(cb_root.get("seen_failures"), list):
        cb_root["seen_failures"] = []
    cb_root.setdefault("replan_count", 0)
    return cb_root


def _get_test_receipt(state: GuardState, payload: Optional[HookPayload] = None) -> TestReceipt:
    receipt_root = state.get("test_receipt")
    if not isinstance(receipt_root, dict) or "dirty" not in receipt_root:
        prev_epoch = receipt_root.get("mutation_epoch", 0) if isinstance(receipt_root, dict) else 0
        receipt_new: TestReceipt = {"dirty": False, "verified": False, "last_mutated_file": "", "last_test_cmd": "", "mutation_epoch": prev_epoch}
        state["test_receipt"] = receipt_new
        receipt_root = receipt_new
    receipt_root.setdefault("mutation_epoch", 0)
    return receipt_root


def _inspect_transcript_start(payload: HookPayload) -> TranscriptStartInfo:
    """Return parsed start-of-transcript classification from first transcript record."""
    tp, art = payload.get("transcriptPath"), payload.get("artifactDirectoryPath")
    candidates = ([Path(tp)] if isinstance(tp, str) and tp.strip() else []) + ([Path(art) / ".system_generated" / "logs" / "transcript.jsonl"] if isinstance(art, str) and art.strip() else [])
    raw_bytes: Optional[bytes] = None
    for cand in candidates:
        try:
            if cand.is_file():
                with cand.open("rb") as fh: raw_bytes = fh.read(16384)
                break
        except (OSError, ValueError): continue
    if not raw_bytes:
        return TranscriptStartInfo(False, None, False)
    try:
        for line in raw_bytes.decode("utf-8", errors="replace").splitlines():
            if not (stripped := line.strip()): continue
            try: rec = json.loads(stripped)
            except (ValueError, json.JSONDecodeError): continue
            if isinstance(rec, dict) and rec.get("type") in {"SYSTEM_MESSAGE", "USER_INPUT"} and isinstance(content := rec.get("content"), str):
                is_contract = bool(_SUBAGENT_CONTRACT_TASK_RE.search(content) and _SUBAGENT_CONTRACT_HDR_RE.search(content) and not SLASH_COMMAND_RE.search(content))
                m = _SUBAGENT_SENDER_RE.search(content)
                is_root_user = rec.get("type") == "USER_INPUT" and not is_contract and not SLASH_COMMAND_RE.search(content) and "skills/philharmonic/SKILL.md" not in content
                return TranscriptStartInfo(is_contract, (m.group(1).lower() if m else None), is_root_user)
    except (OSError, ValueError, UnicodeError, json.JSONDecodeError):
        return TranscriptStartInfo(False, None, False)
    return TranscriptStartInfo(False, None, False)


def _extract_subagent_transcript_info(payload: HookPayload) -> Tuple[bool, Optional[str]]:
    info = _inspect_transcript_start(payload)
    return info.is_contract, info.sender_cid


def _transcript_starts_with_subagent_contract(payload: HookPayload) -> bool:
    return _inspect_transcript_start(payload).is_contract
