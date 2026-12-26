"""Shared TypedDict schemas and dataclass value objects for Philharmonic guard."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Literal, Optional, Tuple, TypedDict

Decision = Literal["allow", "deny", "ask", "continue"]


class ToolCallPayload(TypedDict, total=False):
    name: str
    args: Dict[str, Any]
    id: Any
    exitCode: Any
    output: Any
    result: Any


class HookPayload(TypedDict, total=False):
    artifactDirectoryPath: str
    conversationId: str
    error: Any
    executionNum: Any
    exitCode: Any
    fullyIdle: bool
    gitDiff: str
    invocationNum: Any
    isSubagent: bool
    lastUserInput: str
    modelName: str
    output: Any
    result: Any
    returnCode: Any
    sandboxError: Any
    stepIdx: Any
    terminationReason: str
    toolCall: ToolCallPayload
    toolOutput: Any
    transcriptPath: str
    workspacePaths: List[str]


class HookResponse(TypedDict, total=False):
    decision: Decision
    reason: str
    permissionOverrides: List[str]
    overwrite: Dict[str, Any]
    injectSteps: List[Dict[str, Any]]


class TestReceipt(TypedDict, total=False):
    dirty: bool
    verified: bool
    last_mutated_file: str
    last_test_cmd: str
    mutation_epoch: int
    audited_epoch: int
    code_dirty: bool


class CircuitBreakerState(TypedDict, total=False):
    failure_streak: int
    tripped: bool
    seen_failures: List[str]
    last_error: str
    replan_count: int


class SubagentRecord(TypedDict, total=False):
    type: str
    type_name: str
    name: str
    role: str
    model: str
    model_tier: str
    status: str
    allowed_files: Optional[List[str]]
    review_lens: Optional[str]
    workspace: str
    spec_file: Optional[str]
    mode: Optional[str]
    cohort: Optional[str]
    candidate_id: str
    council_id: Optional[str]
    council_role: Optional[str]
    stage: Optional[str]
    stage_history: List[str]
    spawned_at: float
    call_sig: str
    call_id: str
    spawned_mutation_epoch: int
    dispatch_epoch: int
    active_branch: bool
    active_worktree: bool
    reuse_count: int
    reuse_call_ids: List[str]
    eval_cmd: Optional[str]
    replan_if: str
    prompt_hash: str
    rule_count: int
    verification_contract: bool
    workspace_roots: List[str]
    root_conversation_id: str
    parent_conversation_id: str
    _swarm_name: str


class SwarmWorkerRecord(TypedDict, total=False):
    name: str
    base_name: str
    sharded: bool
    status: str
    workspace: str
    model: str
    mode: Optional[str]
    council_id: Optional[str]
    council_role: Optional[str]
    review_lens: Optional[str]
    allowed_files: Optional[List[str]]
    inv_key: str
    call_id: str
    spawned_at: float
    active_worktree: bool
    pre_kill_active: bool
    _prev_worker: Dict[str, Any]


class GuardState(TypedDict, total=False):
    active: bool
    active_eval_cmd: Optional[str]
    circuit_breaker: CircuitBreakerState
    cohorts: Dict[str, Dict[str, Any]]
    context_checkpoint_milestones: List[str]
    councils: Dict[str, Dict[str, Any]]
    current_invocation_num: Any
    direct_budget: Dict[str, Dict[str, Any]]
    is_subagent_session: bool
    isolation_reminded_invocations: List[str]
    pending_spawns: List[SubagentRecord]
    plan_allowed_files: Optional[List[str]]
    plan_execute_consumed: bool
    plan_execute_phase: bool
    plan_execute_turn_finished: bool
    plan_execute_user_input: Optional[str]
    recorded_spawn_calls: List[str]
    root_conversation_id: str
    root_model_name: str
    self_subagent_meta: SubagentRecord
    session_evaluated: bool
    stop_block_streaks: Dict[str, int]
    stop_reminded_executions: List[str]
    subagents: Dict[str, SubagentRecord]
    swarm_workers: Dict[str, SwarmWorkerRecord]
    test_receipt: TestReceipt
    transcript_offset: int
    workspace_roots: List[str]


class ModelEscalation(TypedDict):
    cid: str
    requested: str
    actual: str


class ModelAuditSummary(TypedDict):
    checked: int
    escalations: List[ModelEscalation]


class DoctorReport(TypedDict):
    healthy: bool
    pluginHooksPresent: bool
    modelTiers: Dict[str, str]
    highReasoningInherit: str
    issues: List[str]


@dataclass(frozen=True)
class ModelSettings:
    """Merged capability tiers, aliases, extra brand tokens, validation issues, and inherit policy."""

    tiers: Dict[str, str]
    aliases: Dict[str, str]
    extra_brands: Tuple[str, ...]
    issues: List[str]
    high_reasoning_inherit: str


@dataclass(frozen=True)
class ImplementerOverlap:
    """Conflicting ALLOWED_FILES pair across concurrent shared-workspace implementers."""

    ours: str
    theirs: str
    swarm_hint: str = ""


@dataclass(frozen=True)
class TranscriptStartInfo:
    """Parsed start-of-transcript classification for subagent contract detection."""

    is_contract: bool
    sender_cid: Optional[str]
    is_root_user_input: bool


@dataclass
class LockEntry:
    """In-process re-entrant flock tracking record."""

    fd: int
    depth: int
