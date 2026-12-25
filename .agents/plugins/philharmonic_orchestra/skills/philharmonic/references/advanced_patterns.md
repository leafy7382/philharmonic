# Philharmonic Advanced Orchestration Patterns

Detailed reference for `Best of N` and `Council of Models` workflows, extracted from [SKILL.md](../SKILL.md). Reading files under `/skills/` incurs zero root read budget.

## Best of N

Use **Best of N** for difficult tasks with deterministic tests or objective evals (high variance). Dispatch $N$ isolated `implementer` candidates in parallel, merge the winning worktree, clean up all worktrees, and re-verify in the root workspace.

### Prompt Contract & Headers

- **`MODE: BEST_OF_N` and `COHORT: <id>`**: Setting `COHORT:` implies `MODE: BEST_OF_N`; omitting `COHORT:` when `MODE: BEST_OF_N` is set auto-generates `best-of-n-<inv_key>`.
- **`EVAL_CMD: <command>`**: Optional non-trivial deterministic benchmark or eval script accepted alongside unit test runners for verification. Trivial/no-op commands (`true`, `:`, `echo`, `printf`, `pwd`, `ls`, `cat`, `exit`) and shell-chaining bypasses (`||`, `$(...)`, backticks) are rejected.
- **`SCORE: <metric>`**: Candidates must report `SCORE: <metric>` first inside `NOTES:` (under the 4-header `REPORT FORMAT`) so the orchestrator can compare candidates objectively.

### Runtime & Workspace Rules

- **Strict `implementer` Scope**: `MODE: BEST_OF_N` (and `COHORT:`) applies strictly to `implementer` candidates (`Model: "flash"` default, explicit `Model: "pro"` allowed; denied on all other subagent types).
- **Mandatory Isolated Worktrees**: Requires `Workspace: "branch"` or `"share"`. Overlapping `ALLOWED_FILES:` across isolated candidates in the same cohort is permitted.
- **Remote VM Limitation**: Because `MODE: BEST_OF_N` strictly requires `Workspace: "branch"` or `"share"`, it cannot run with `Workspace: "inherit"` on Remote VMs. Run Best-of-N locally with `"branch"`/`"share"` worktrees, or use Antigravity `run_workflow` with `EVAL_CMD:` instead.
- **Large Sweeps ($N > 5$)**: Prefer Antigravity `run_workflow` (`Cwd`/`ScriptPath` must stay within workspace roots; `Description` supports optional `EVAL_CMD:` with anti-tampering and 1-shot `REPLAN:` recovery when tripped).

### Receipt Isolation, Circuit Breaker & Cleanup

- **Isolated Candidate Receipts**: `MODE: BEST_OF_N` candidates isolate their `test_receipt` and `mutation_epoch` from the root brain. After merging the winning candidate's worktree, run a passing test command (or declared `EVAL_CMD:`) in the root workspace before finishing (`run_workflow` completions likewise do **not** auto-clear a dirty `test_receipt`).
- **Cohort Circuit Breaker Isolation**: Individual candidate failures are tracked per `COHORT:` and do not trip the root orchestrator's global circuit breaker unless $N \ge 2$ and all $N$ candidates fail (`0` succeeded).
- **Worktree Cleanup**: Stop completed or losing `Workspace: "branch"` and `"share"` subagent worktrees using `manage_subagents(Action="kill")` before stopping (`Stop` blocks while uncleaned isolated worktrees remain).

---

## Council of Models

Use **Council of Models** for difficult, open-ended, or subjective design tasks (architecture, tradeoffs): propose independent designs, hold a blind vote on anonymized drafts, synthesize a grounded `SPEC_FILE:`, and dispatch `implementer`.

### Prompt Contract & Headers

- **`MODE: COUNCIL`**, **`COUNCIL_ID: <id>`**, **`COUNCIL_ROLE: proposer | judge | synthesizer`**: Denied on `implementer`, and conflicting `BEST_OF_N` + `COUNCIL_*` headers are rejected.
- **Model Tier Unlocking**: Explicit `MODE: COUNCIL` unlocks `Model: "flash"`, `"pro"`, or `"inherit"` for `research` / `council` proposers without `"flash_lite"` downgrade (standard non-council `research` keeps its `<= 3` rule downgrade, even if `COUNCIL_ID:` appears without `MODE: COUNCIL`).
- **Implicit Activation**: Setting `COUNCIL_ID:` or `COUNCIL_ROLE:` implies `MODE: COUNCIL` for `council` / `judge`. Omitting `COUNCIL_ID:` when `MODE: COUNCIL` is set auto-generates `council-<inv_key>`.

### Lazy Subagent Registration (`judge` & `council`)

Match your runtime's `define_subagent` casing (`snake_case` in Remote VMs: `name`, `description`, `enable_write_tools`, `enable_mcp_tools`, `enable_subagent_tools`, `system_prompt`; `PascalCase` in local `agy` CLI: `Name`, `Description`, `EnableWriteTools`, `EnableMCPTools`, `EnableSubagentTools`, `SystemPrompt`):

1. `judge` (strict read-only; requires full 4-header `REPORT FORMAT` with `VERDICT: <winner/ranking>` in `NOTES:`):
   - `name` / `Name`: `"judge"`
   - `description` / `Description`: `"Blind read-only Council of Models judge. Invoke with Model='flash' (or 'pro'/'inherit'; never 'flash_lite')."`
   - `enable_write_tools` / `EnableWriteTools`: `false`
   - `enable_mcp_tools` / `EnableMCPTools`: `false`
   - `enable_subagent_tools` / `EnableSubagentTools`: `false`
   - `system_prompt` / `SystemPrompt`: `"You are a fresh, blind read-only council judge. Evaluate anonymized proposals (Proposal A/B/C) strictly on technical merit without model-identity bias. Never modify workspace files. Include 'VERDICT: <winner/ranking>' under NOTES. Return only the four fields listed in REPORT FORMAT."`
2. `council` (optional custom proposer when scratch markdown output is needed; requires full 4-header `REPORT FORMAT`):
   - Remote VM `MODE: COUNCIL` proposers may reuse built-in `research` (read-only), or register custom `"council"` (`enable_write_tools` / `EnableWriteTools`: `true`, `enable_mcp_tools: false`, `enable_subagent_tools: false`). The guard restricts any write-capable `"council"` worker to `<artifactDirectoryPath>/scratch/*.md`.

### Cross-Model `swarm` vs. Remote VM Fallback

- **Opt-In Cross-Model `swarm`**: When Antigravity `swarm` is available, call `swarm(action="models")` to inspect available models, spawn anonymous council workers (`proposer-a`, `proposer-b`, `proposer-c`, `judge-1`) via `swarm(action="add")` (using `workspace: "inherit"` for read-only/scratch proposals, or `"branch"`/`"share"` for isolated worktrees), and call `swarm(action="kill")` for any isolated `"branch"`/`"share"` worktrees before stopping (`workspace: "inherit"` swarm workers do not block `Stop`).
- **Remote VM `invoke_subagent` Fallback**: When `swarm` is unavailable, fall back to `invoke_subagent` with `MODE: COUNCIL` (`research`/`council` proposers and a fresh `judge`, passing `Workspace: "inherit"`, and explicit `Model: "pro"`/`"flash"` when root is Claude Opus on hookless Remote VMs or `Model: "inherit"` when root is Gemini).
- **Receipts**: Neither `swarm`, `judge`, nor `council` completions auto-clear a dirty `test_receipt` — run a passing test or declared `EVAL_CMD:` after code edits.

### Blind Judging Rules & Grounded `SPEC_FILE:`

- **Anonymize Proposals**: Never attribute model identities to proposals (e.g., `"Proposal A (Claude Opus)"`, `"Draft B by Gemini 4 Carbon"`, `"Claude Opus authored Proposal C"`) inside `judge` prompts, `swarm` judge briefs, or `swarm` council roster names (use anonymous IDs such as `proposer-a`, `proposer-b`, `proposer-c`, `judge-1`).
- **Fresh Judge Thread**: Never reuse a `judge` via `send_message` after `mutation_epoch` changes; spawn a fresh `judge` via `invoke_subagent` for each judging round.
- **Grounded Synthesis**: Present anonymized `Proposal A/B/C` drafts to `judge`, then synthesize the winning design into a grounded `SPEC_FILE:` (`<artifactDirectoryPath>/scratch/spec_<task>.md` containing `SIGNATURES`, `PITFALLS`/`INVARIANTS`, and `VERIFICATION` sections) before dispatching `implementer`.

---

## Cross-Family Specialist (`swarm`)

Use **Cross-Family Specialist** when your daily root orchestrator is one model family (e.g., **Gemini Neon**) and you want a single targeted consultation from another frontier family (e.g., **Claude Opus 5.5**) without moving routine `implementer`/`scout`/`research` loops onto `swarm`. (For multi-proposal design voting, use `MODE: COUNCIL` instead of `MODE: SPECIALIST`.)

### When to Use vs. Avoid

- **Use `MODE: SPECIALIST` for**:
  - **Adversarial cross-family review**: Pin one read-only Opus `swarm` reviewer (`workspace: "inherit"`, `REVIEW_LENS: security`, `ALLOWED_FILES: NONE`) on a high-risk diff alongside or after a Gemini `reviewer`.
  - **Circuit-breaker escalation (`REPLAN:`)**: After `flash` fails twice and trips the circuit breaker, include `REPLAN: <rationale>` in a single `swarm(action="add")` brief to diagnose the root cause (read-only in `"inherit"`) or produce an isolated competing fix (`workspace: "branch"` / `"share"`).
- **Do NOT use `swarm` for routine workers**: `invoke_subagent` is bounded to `inherit | flash_lite | flash | pro` and carries full `PreToolUse` `ALLOWED_FILES:`, `SPEC_FILE:`, read-only, and `Stop` report enforcement. Running routine edits or broad searches on an Opus `swarm` worker inverts token economics and bypasses subagent write/receipt guards.

### Guard Rules & Contract

- **`swarm`-Only Header**: `MODE: SPECIALIST` (alias `MODE: ESCALATION`) is accepted on `swarm(action="add")` and denied on `invoke_subagent`. Do not mix `MODE: SPECIALIST` with `COHORT:` or `COUNCIL_*` headers.
- **Explicit Concrete Model & No Sharding**: Requires a non-empty concrete `model` from `swarm(action="models", all=true)` (e.g., `"claude-opus-5-5-high"`), and rejects sharded fan-out (`n > 1` or multi-`tasks`) to prevent accidental frontier worker fan-out. `swarm(action="model")` likewise cannot clear a specialist's model or collide with a same-family active `REVIEW_LENS:`.
- **Read-Only Default & Mandatory Isolation for Edits**: Omit `ALLOWED_FILES:` or set `ALLOWED_FILES: NONE` for read-only reviews in `workspace: "inherit"`. Any `MODE: SPECIALIST` brief declaring mutable `ALLOWED_FILES:` must use `workspace: "branch"` or `"share"`. Non-specialist `inherit` `swarm` workers declaring `ALLOWED_FILES:` enforce bidirectional overlap checks against active `implementer`s (call `swarm(action="kill", name="<worker>")` to release).
- **Cross-Family `REVIEW_LENS:` Parity**: A `swarm` specialist may share a `REVIEW_LENS:` (e.g., `security`) with an `invoke_subagent` `reviewer` (cross-family adversarial check), while duplicate `REVIEW_LENS:` across active same-invocation `swarm` workers on the **same** model family is blocked.
- **Cleanup & Receipts**: Kill any `"branch"`/`"share"` specialist worktree via `swarm(action="kill")` before stopping. Because `swarm` completions never auto-clear a dirty `test_receipt`, run a passing root test command (or declared `EVAL_CMD:`) after merging any specialist patch.
