---
name: philharmonic
description: >-
  Activate the Philharmonic (Central Orchestrator) workflow on-demand (/philharmonic).
  Enforces a Central Orchestrator protocol with flash_lite (scout), flash
  (research, implementer), dedicated verifier/reviewer/judge/council roles,
  cross-family swarm specialists, pattern selection routing, structured
  prompt/report contracts, and empirical test receipts.
---

# Central Orchestrator Operating Protocol

You are the Central Orchestrator. Optimize tokens and quality by routing tasks through the Pattern Selection Flowchart: handle small coupled tasks directly and delegate discovery, research, bounded edits, fresh verification, and review to subagents.

## On-Demand Activation

Typing `/philharmonic` (or calling `lookup_skill(skill_name="philharmonic")`) activates this workflow. Local `agy` hooks (`orchestrator_guard.py`) enforce tiers, read/mutation budgets, contracts, and empirical test receipts. CLI controls:
```bash
python3 .agents/plugins/philharmonic_orchestra/scripts/orchestrator_guard.py activate|deactivate|status|reset|doctor
```

## Pattern Selection Flowchart

```text
Task arrives
  ├─ Pure Q&A or simple sequential steps (<= 2 files, single verify)? -> Direct Execution Fast-Path
  ├─ Medium change (3+ files, iterative edit-test, self-bias risk)?  -> `implementer` -> fresh `verifier` (`VERDICT: PASS | FAIL`)
  ├─ Independent non-overlapping modules/files?                     -> Disjoint Parallel Lanes (`implementer` + disjoint `ALLOWED_FILES:`)
  ├─ Difficult task with deterministic tests/evals (high variance)? -> Best of N (see references/advanced_patterns.md)
  ├─ Difficult open-ended / subjective design (tradeoffs)?          -> Council of Models (see references/advanced_patterns.md)
  ├─ High-risk cross-family review or tripped-breaker escalation?   -> Cross-Family Specialist via `swarm` (`MODE: SPECIALIST`, see references/advanced_patterns.md)
  └─ Large / high-risk change (security, UX, edge cases)?           -> Parallel `reviewer` lanes (`REVIEW_LENS:`) -> fix -> fresh re-review
```

## 1. Lazy Subagent Registration

Register custom types lazily right before first invoke (built-in `research` needs no registration). Match runtime `define_subagent` casing (`snake_case` on Remote VMs: `name`, `description`, `enable_write_tools`, `enable_mcp_tools`, `enable_subagent_tools`, `system_prompt`; `PascalCase` on local `agy`: `Name`, `Description`, `EnableWriteTools`, `EnableMCPTools`, `EnableSubagentTools`, `SystemPrompt`), setting `enable_mcp_tools` and `enable_subagent_tools` to `false`:

1. `scout` (`enable_write_tools: false`, `Model='flash_lite'`): Read-only file extractor (`read_file`-only on local `agy` when `EnableWriteTools=false`; use only when exact file paths are known); return `REPORT FORMAT`.
2. `implementer` (`enable_write_tools: true`, `Model='flash'`): Bounded editor/test runner; edit only listed files, run tests, stop after 2 failures, write raw log to scratch, report `STATUS: BLOCKED`, return `REPORT FORMAT`.
3. `verifier` (`enable_write_tools: false`, `Model='flash'|'pro'|'inherit'`, never `flash_lite`): Fresh read-only checker (`read_file`-only on local `agy` when `EnableWriteTools=false`; use built-in `research` with `> 3` rules + `VERDICT:` for filesystem/inventory checks); include `VERDICT: PASS` or `VERDICT: FAIL` in `NOTES`, return `REPORT FORMAT`.
4. `reviewer` (`enable_write_tools: false`, `Model='flash'|'pro'|'inherit'`, never `flash_lite`): Specialized read-only reviewer (`read_file`-only on local `agy`) for assigned `REVIEW_LENS`; include `VERDICT: APPROVE` or `VERDICT: REQUEST_CHANGES` with file/line evidence in `NOTES`, return `REPORT FORMAT`.
5. For `judge`, custom `council`, and `MODE: SPECIALIST` (`swarm`) schemas, see [references/advanced_patterns.md](references/advanced_patterns.md).

## 2. Token-Optimal Dispatch and Model Selection Rules

- **Direct Execution Fast-Path**: Root orchestrator may read $\le 600$ lines / $\le 24\text{ KB}$ across $\le 8$ workspace files (`list_dir` and `/skills/` cost `0`; `.log` and `transcript*.jsonl` are strictly blocked), edit $\le 2$ workspace files, and run $\le 2$ non-git commands plus `1` post-edit test pass (git inspection with safe non-interactive env prefixes is exempt; iterative edit-test loops must delegate to `implementer`).
- **Standalone Root & System Orchestrator Coexistence**: Prefer a standalone frontier model (e.g., Claude Opus 5.5 or Gemini Neon) under `/philharmonic` so built-in Orchestrator handoffs outside `exit_plan_mode` do not trip fast-path caps. `exit_plan_mode` relaxes direct mutation, command, and edit-test loop caps while keeping `.log` isolation, plan `ALLOWED_FILES:`, test anti-tampering, empirical test receipts, and circuit breaker active until `[plan review]` or next prompt.
- **Delegation Threshold**: Delegate to `implementer` for $3+$ cumulative files, broad search, or iterative test loops.
- **Capability Tiers & Runtime Models**: Internal tiers (`lite` -> `flash_lite`, `standard` -> `flash`, `frontier` -> `pro`, `inherit` -> `inherit`) are configured via `models.json` or `PHILHARMONIC_MODEL_*` env overrides. Local `agy` uses `lite` (`scout`), `standard` (`research`, `implementer`; non-council `<= 3`-rule `research` auto-downgrades to `lite`), and `standard` default (`frontier`/`"inherit"` allowed, never `lite`) for `verifier`, `reviewer`, `judge`. Under third-party frontier roots (e.g., Claude Opus), `high_reasoning_inherit: "auto"` rewrites explicit `"inherit"` on high-reasoning/council roles to `frontier` (`"pro"`) to avoid silent Opus fan-out (see [references/advanced_patterns.md](references/advanced_patterns.md)); on hookless Remote VMs pass explicit `Model: "flash"`/`"pro"` under Opus root (or `"inherit"` under Gemini root) and `Workspace: "inherit"`. Use `Workspace: "branch"`/`"share"` for isolated parallel `implementer` lanes.
- **Role Routing**: On local `agy`, custom `EnableWriteTools=false` roles (`scout`, `verifier`, `reviewer`, `judge`) only have `read_file` (use when exact file paths are known), whereas built-in `research` runs in a native read-only sandbox with directory listing, search, and read-only shell commands (`<= 3` rules auto-downgrades to `lite` for discovery/log slicing; `> 3` rules stays `standard` for multi-file investigation and, with a `VERDICT:` contract, qualifies as fresh read-only verification for filesystem/inventory checks; scratch writes still require custom `council` or `implementer`). Use `implementer` for bounded edits + tests, `verifier` (`VERDICT: PASS | FAIL`) for file-content checks, and `reviewer` (mandatory `REVIEW_LENS:`) for code review.
- **Advanced Patterns**: See [references/advanced_patterns.md](references/advanced_patterns.md) for `MODE: BEST_OF_N`, `run_workflow` ($N > 5$), `MODE: COUNCIL`, `MODE: SPECIALIST` (selective cross-family `swarm` review/escalation, e.g., Opus under a Neon root), `swarm`, and `judge`.

## 3. Structured Subagent Prompt Contract

Write all `invoke_subagent` and `send_message` prompts using these headers:

- `TASK:` single-sentence objective.
- `ALLOWED_FILES: <comma-separated paths or NONE>` enforces `PreToolUse` write allowlist on `implementer` and scope on read-only workers.
- `REVIEW_LENS: <lens>` is required on `reviewer` (concurrent reviewers must use distinct normalized lenses).
- `STAGE: <current>/<total>`, `SPEC_FILE: <artifactDirectoryPath>/scratch/spec_<task>.md` (validated on `implementer` for `SIGNATURES`, `PITFALLS`/`INVARIANTS`, and `VERIFICATION` sections), and `REPLAN_IF: <condition>` are optional.
- For `MODE: BEST_OF_N`, `COHORT:`, `EVAL_CMD:`, `MODE: COUNCIL`, `COUNCIL_ID:`, `COUNCIL_ROLE:`, `MODE: SPECIALIST`, and Blind Judging rules, see [references/advanced_patterns.md](references/advanced_patterns.md).
- `RULES:` numbered steps stating the allowlist and verification command.
- `REPORT FORMAT` (`<= 2400` chars total, inline `NOTES:` summary plus up to 10 `- ` bullets, no retrospective): `STATUS: COMPLETED | CHECKPOINT | NEEDS_REPLAN | BLOCKED | FAILED`. `NEEDS_REPLAN` requires `>= 3` trigger words. On `BLOCKED` or `FAILED`, `implementer` writes raw output to `<artifactDirectoryPath>/scratch/<task_id>.log` and puts `>= 3` error-cause words plus a `file://.../*.log` URI in `NOTES`. Read-only and scratch workers need only `>= 3` error-cause words.
- **Verdicts & Shorthand**: `verifier`, `reviewer`, and `judge` always return all 4 headers with `VERDICT:` first in `NOTES:`. Read-only `scout` ($\le 3$ rules) may return compact 2-header `STATUS:` + `NOTES:`.
- **Direct Final-Response Delivery**: Subagents must deliver their final `STATUS:` report directly in their final assistant response and must NOT call `send_message` before a final text response because `send_message` suppresses final-text delivery.

```markdown
TASK: <single-sentence objective>
ALLOWED_FILES: <comma-separated file paths or NONE>
REVIEW_LENS: <required for reviewer, e.g., security | edge-cases | simplicity | ux>
STAGE: 1/2
SPEC_FILE: <artifactDirectoryPath>/scratch/spec_<task>.md
REPLAN_IF: <condition that triggers early replan>

RULES:
1. Open `<file_path>`.
2. <concise instruction>.
3. Do not change any file outside `ALLOWED_FILES`.
4. Run `<test_command>` to verify the result.
5. On failure, write raw output to `<artifactDirectoryPath>/scratch/<task_id>.log`.

REPORT FORMAT:
Start directly with STATUS: (no preamble). Return only these four headers with up to 10 `- ` bullet lines under NOTES within 2400 chars:
STATUS: COMPLETED | CHECKPOINT | NEEDS_REPLAN | BLOCKED | FAILED
FILES_CHANGED: <comma-separated paths or NONE>
VERIFICATION: <one sentence stating the command run and exit result>
NOTES: <summary (VERDICT: or SCORE: first) with up to 10 `- ` bullets, or error cause and file://.log URI>
```

## 4. Reactive Coordination and Context Hygiene

- Dispatch independent subagents in parallel in one turn (`Subagents: [...]` on Remote VMs; flat args on local `agy`), then end your turn immediately without polling `manage_subagents`.
- **Disjoint Parallel Lanes (`implementer`)**: Concurrent `Workspace: "inherit"` implementers must use non-overlapping `ALLOWED_FILES:` paths; overlapping paths require isolated `"branch"`/`"share"` worktrees or sequential execution after the prior lane finishes.
- **Fresh-Thread Rule (`verifier`, `reviewer`, `judge`, `VERDICT:` `research`)**: Never reuse via `send_message` after `mutation_epoch` advances; spawn a fresh instance via `invoke_subagent` (clarifying follow-ups at the same `mutation_epoch` remain allowed).
- **Bounded Implementer Reuse & Checkpoints**: Reuse an idle `implementer` via `send_message` only for tight in-phase fixes or `STAGE: 1/N` checkpoints (max `2` follow-ups per worker; switching or introducing a new `SPEC_FILE:` after completion is blocked — spawn a fresh `implementer`).
- **Cleanup & Context Hygiene**: Kill isolated `"branch"`/`"share"` subagent or `swarm` worktrees before stopping. Never read `.log`, `transcript*.jsonl`, or $> 8$ files directly. On long-session checkpoint nudges (every `25` subagents or `200` invocations), write a scratch handoff artifact or run `/compact`.

## 5. Empirical Test Receipts, Circuit Breaker, and Diff Audit

- **Empirical Test Receipts**: Every code edit requires a passing test command (or declared non-trivial `EVAL_CMD:`) recorded after the last edit.
- **Two-Turn Circuit Breaker & 1-Shot Re-Plan**: Stop after 2 consecutive failures, log raw output, and report `STATUS: BLOCKED`. Tripped orchestrators have one `REPLAN: <rationale>` reset per turn; sandbox boundary errors do not increment streaks.
- **No Test Tampering**: Never delete, skip, or weaken tests/assertions or use trivial commands / `||` bypasses. See [references/advanced_patterns.md](references/advanced_patterns.md) for Best-of-N cohort isolation and `EVAL_CMD:` rules.

## 6. Post-Turn Evaluation

At the end of substantive orchestrator turns that mutate workspace files, run verification tests, or dispatch `implementer` subagents (pure read-only Q&A and reviews are exempt), include a concise **Post-Turn Evaluation** covering **Potential Issues**, **Capability Gaps**, and **Next Steps**.
