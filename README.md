# Philharmonic (`philharmonic_orchestra`)

A plugin for **Google Antigravity (`agy`)** that turns the main session into a lightweight coordinator and delegates research, edits, tests, and code reviews to focused subagents. Built with Python 3.8+ standard library only (zero external dependencies).

Instead of relying on prompt instructions alone, hook scripts enforce role boundaries, closed-world shell allowlists, isolated worktrees, blind judging, and test gates before work finishes.

---

## Quick Start

### 1. Try it in this repo

```bash
git clone https://github.com/leafy7382/philharmonic.git
cd philharmonic
agy
```

Type `/philharmonic` in chat to enable the workflow and hook checks for the current conversation. Inactive conversations stay zero-overhead (no `orchestrator_state.json` written on disk) until you activate it.

### 2. Copy into another project

```bash
mkdir -p /path/to/your-project/.agents/plugins
cp -r .agents/plugins/philharmonic_orchestra /path/to/your-project/.agents/plugins/
```

### 3. Install globally (Local CLI)

```bash
mkdir -p ~/.gemini/config/plugins
ln -s "$(pwd)/.agents/plugins/philharmonic_orchestra" ~/.gemini/config/plugins/philharmonic_orchestra
```

### 4. Use on Antigravity Cloud VMs

- **Save the skill** at `.agents/plugins/philharmonic_orchestra/skills/philharmonic` with `save_skill`, or copy (do not symlink) the plugin folder into `~/.gemini/config/plugins/`:
  ```bash
  mkdir -p ~/.gemini/config/plugins
  cp -r .agents/plugins/philharmonic_orchestra ~/.gemini/config/plugins/
  ```
- **Remote VM note**: Both local CLI and Cloud VM schemas are supported. Because Best-of-N runs require `"branch"` or `"share"` worktrees, use local worktrees or `run_workflow` with `EVAL_CMD:` instead of `Workspace: "inherit"`.

---

## How to Use It (Workflow Patterns)

Once `/philharmonic` is active, the main agent picks a workflow based on the size and risk of the task:

| Situation | Pattern | How it runs |
| :--- | :--- | :--- |
| Pure Q&A / repo-meta or tiny 1–2 file tweak | **Direct Fast-Path** | Main agent answers directly or reads up to 600 lines (24 KB) across 8 files, makes up to 2 edits, and runs 1 test check (`exit_plan_mode` relaxes edit/command caps while carrying out an approved plan). |
| Normal feature or bug fix | **Builder + Verifier** | Write a short spec in `scratch/`, assign one `implementer` to specific files, then spawn a fresh `verifier` (`VERDICT: PASS \| FAIL`) after edits land. |
| Independent modules | **Parallel Lanes** | Run multiple `implementer`s at the same time with non-overlapping file lists on `inherit`, or give each its own `"branch"`/`"share"` worktree. |
| Hard optimization / low first-pass odds | **Best of N** | Spawn competing `implementer`s in `"branch"`/`"share"` worktrees with `MODE: BEST_OF_N`, shared `COHORT:`, and an objective `EVAL_CMD:` (each reports `SCORE:`). For > 5 candidates, use `run_workflow`. Full rules in `references/advanced_patterns.md`. |
| Architecture / open-ended design | **Council of Models** | Collect independent drafts via `swarm` or `MODE: COUNCIL` (`research`/`council` proposers), let a blind `judge` pick a winner (`proposer-a`/`b`), write a spec, then build. Full rules in `references/advanced_patterns.md`. |
| High-risk cross-family review / stuck loop | **Cross-Family Specialist (`swarm`)** | Keep a fast daily root (e.g., Gemini Neon) and summon one targeted frontier `swarm` specialist (e.g., Claude Opus 5.5) with `MODE: SPECIALIST` for adversarial review (`workspace: "inherit"`, read-only) or a 1-shot `REPLAN:` escalation (`workspace: "branch"`/`"share"` for patches). Full rules in `references/advanced_patterns.md`. |
| Large diff or risky refactor | **Review Team** | Spawn parallel `reviewer`s, each with a different `REVIEW_LENS:` (e.g., `security-bypass`, `concurrency-and-state`), returning `APPROVE` or `REQUEST_CHANGES`. |

### Typical day-to-day flow

1. Start with `/philharmonic` and ask for what you want to build or fix.
2. Let the main agent gather context (`scout`/`research`) and write a spec under `scratch/`.
3. Let scoped `implementer` workers make the edits and run tests, followed by a fresh `verifier` or parallel `reviewer`s.
4. Clean up any temporary `"branch"`/`"share"` worktrees, then let the main agent stage, commit, and run safe non-force `git push` directly with `git add <files> && git commit -m "..."`.

---

## Roles and Execution Boundaries

Custom agents (`scout`, `implementer`, `verifier`, `reviewer`, `judge`, `council`) are defined lazily as needed; `research` is built in. On local `agy`, custom `define_subagent(..., EnableWriteTools=false)` roles (`scout`, `verifier`, `reviewer`, `judge`) only receive `read_file` (use when exact file paths are known), whereas built-in `research` runs in a native read-only sandbox with directory listing, search, and read-only shell commands (`<= 3` rules auto-downgrades to `lite` for discovery/log slicing; `> 3` rules stays `standard` and, with a `VERDICT:` contract, qualifies as fresh read-only verification for multi-file investigation or filesystem-metric checks).

| Role | Capability Tier (Default Wire Model) | File Access | Workspace | Job |
| :--- | :--- | :--- | :--- | :--- |
| `scout` | `lite` (`flash_lite`) | Read-only (`read_file`-only on local `agy`) | `inherit` | Targeted lookups (`<= 1` read call) when exact file paths are known |
| `research` | `standard` (`flash`; `<= 3` rules -> `lite`; `frontier`/`inherit` in `MODE: COUNCIL`) | Read-only native sandbox (built-in: list, search, read-only shell) | `inherit` | Discovery/log slicing (`<= 3` rules), multi-file investigation, `VERDICT:` filesystem-metric verification (`> 3` rules), and Council proposals |
| `council` | `standard` / `frontier` / `inherit` (`flash` / `pro` / `inherit`) | Scratch (`scratch/*.md`) | `inherit` | Scratch markdown notes and Council draft writing outside `swarm` (`EnableWriteTools: true`) |
| `implementer` | `standard` (`flash`; `frontier` only in `MODE: BEST_OF_N`) | Scoped by `ALLOWED_FILES:` | `inherit`, `branch`, or `share` | Editing code and running tests |
| `verifier` | `standard` / `frontier` / `inherit` (`flash` / `pro` / `inherit`) | Strict read-only (`read_file`-only on local `agy`) | `inherit` | Independent pass/fail file-content verification after edits |
| `reviewer` | `standard` / `frontier` / `inherit` (`flash` / `pro` / `inherit`) | Strict read-only (`read_file`-only on local `agy`) | `inherit` | Focused review with a unique `REVIEW_LENS:` |
| `judge` | `standard` / `frontier` / `inherit` (`flash` / `pro` / `inherit`) | Strict read-only (`read_file`-only on local `agy`) | `inherit` | Blind voting across anonymized Council drafts |

### Remapping model tiers & cross-family orchestration (Opus root / Neon root)

Internally, the guard enforces stable capability tiers (`lite`, `standard`, `frontier`, `inherit`) and resolves them to runtime wire model names at the `invoke_subagent` boundary via `.agents/plugins/philharmonic_orchestra/models.json` and optional `PHILHARMONIC_MODEL_*` / `PHILHARMONIC_HIGH_REASONING_INHERIT` environment variables (highest precedence):

```bash
# Example: collapse both lite and standard tiers to "hydrogen" once agy exposes it
export PHILHARMONIC_MODEL_LITE=hydrogen
export PHILHARMONIC_MODEL_STANDARD=hydrogen
# Control explicit Model="inherit" on verifier/reviewer/judge/council (default: "auto")
# auto: rewrites explicit "inherit" -> frontier ("pro") when root is a third-party frontier model (e.g., Claude Opus)
# off: keep "inherit" as-is | standard: rewrite to flash | frontier: always rewrite to pro
# export PHILHARMONIC_HIGH_REASONING_INHERIT=auto
# Optional: remap frontier or supply bulk JSON overrides
# export PHILHARMONIC_MODEL_FRONTIER=carbon
# export PHILHARMONIC_MODEL_TIERS='{"lite":"hydrogen","standard":"hydrogen"}'
# export PHILHARMONIC_MODEL_ALIASES='{"legacy_fast":"lite"}'
# export PHILHARMONIC_MODEL_BRAND_TOKENS='quartz'
```

- **Opus as root orchestrator**: Prefer standalone Claude Opus 5.5 rather than double-nesting Antigravity's built-in `Orchestrator`. Standard workers (`scout`/`research`/`implementer`) automatically route to `flash_lite`/`flash`; on high-reasoning roles (`verifier`/`reviewer`/`judge`/`council`), `high_reasoning_inherit: "auto"` rewrites explicit `Model: "inherit"` to `frontier` (`"pro"`, giving cross-family Gemini review instead of silent Opus fan-out), while `PHILHARMONIC_HIGH_REASONING_INHERIT=off|standard|frontier` lets you customize it. On hookless Remote VMs, pass explicit `Model: "flash"`/`"pro"` when root is Opus.
- **Neon as root + selective Opus `swarm` specialist**: Because `invoke_subagent` only accepts tier enums (`inherit | flash_lite | flash | pro`), use `swarm(action="add", model="claude-opus-5-5-high")` with `MODE: SPECIALIST` for targeted cross-family reviews or 1-shot `REPLAN:` escalations rather than general worker loops.
- **Many-to-one collapse safe**: Each subagent persists both its wire `model` and canonical `model_tier` in state, so collapsing `lite` and `standard` onto the same wire model (e.g., `"hydrogen"` or `"helium"`) still blocks sending code edits or `> 3`-rule tasks to `lite`-tier workers (`scout` and downgraded read-only `research`).
- **Automatic blind-judge protection**: Built-in codenames (`carbon`, `neon`, `argon`, `hydrogen`, `helium`, `opus`, `sonnet`, `haiku`, `fable`), configured custom wire model names, and `brand_tokens` are automatically folded into Council worker-name and blind-judge leak detection.
- **Runtime enum note**: Wire model values must match what your `agy` build accepts in the `invoke_subagent` `Model` enum (`orchestrator_guard.py status` and `doctor` display and validate the active `modelTiers` and `highReasoningInherit` policy, and `modelAudit` flags silent escalations across `lite`/`standard` subagents without false-flagging explicitly remapped standard wires).

### What the guard actually blocks and allows

Instead of playing catch-up with shell blacklists, shell and script checks are allowlist-based:

- **Main agent (`run_command`)**: Can run declarative read-only inspection verbs, `git` read commands (including `git worktree list`), non-interactive safe `git` workflow commands (`add <paths>`, `commit [--amend] -m/-F/--no-edit`, non-force `branch`/`switch`/`checkout`/`merge`/`cherry-pick`/`fetch`/`pull --ff-only`/`restore --staged`/`reset HEAD --`/`worktree add|remove|prune`, and non-force `push` — destructive, force, `--no-verify`, working-tree discard, custom-URL, and `.agents/` target operations remain blocked; plugin vs. state violations report distinct denial messages), `python3 -m py_compile`, real test/lint commands, `orchestrator_guard.py doctor|status`, and `scratch/` file commands. Inline `python3 -c`, shell wrappers (`bash -c`, `sh -c`, `eval`), `tar`/`unzip`/`find`/`xargs`, `awk`/`sed`, heredocs/`$()`/backticks, and mutating shell tools (`rm`, `mv`, `cp`, `rsync`, `patch`, `dd`) are denied and must be delegated to an `implementer`.
- **Read-only & scratch subagents**: Locked to the same read-only shell allowlist (plus `scratch/*.md` writes for custom `council` workers with `EnableWriteTools: true`; built-in `research` is read-only). Raw `.log` and `transcript*.jsonl` reads are blocked for the main agent and routed through `scout` (`<= 1` targeted slice), `research`, or `run_workflow`.
- **Implementers**: Can edit files, run benign `python3 <artifactDirectoryPath>/scratch/<script>.py` helpers (scripts referencing guard/state files or inline `python3 -c` remain denied), and run simple file-targeting shell commands (`sed -i`, `touch`, `cp`, `rm`, `mv`, `chmod`, `dd`) only inside their single-line `ALLOWED_FILES:` list (exact paths, directory prefixes, or simple globs; brace expansion `{a,b}` and POSIX classes `[:...:]` fail closed). Editing plugin files requires listing the exact file paths in `ALLOWED_FILES:`.
- **Workflow boundaries & paths**: `run_workflow` enforces role/scope gates (`scout`/`verifier`/`reviewer`/`judge`/`research`/`council`, `ALLOWED_FILES:`, plan scope), `EVAL_CMD:` safety, and `Cwd`/`ScriptPath` boundaries against allowed roots and guard files rather than AST-emulating script bodies. Lightweight workspace root checks (`..` escapes or outside paths) pair with OS sandbox confinement to prompt or deny out-of-workspace access.
- **Safety nets & scaling**: State is stored with file locking and atomic writes in `<artifactDirectoryPath>/orchestrator_state.json`. Verification goes stale whenever code changes, `implementer` reuse via `send_message` is capped at 2 follow-ups and blocked from crossing `SPEC_FILE:` phase boundaries, 2 consecutive failures trip a circuit breaker (with a 1-shot `REPLAN:` reset; isolated per candidate cohort in Best-of-N), consecutive `Stop` retries for `report` and `receipt` cap at 2 to prevent infinite loops, and uncleaned `"branch"`/`"share"` worktrees block `Stop`. Subagent context-isolation banners deduplicate once per dispatch (re-armed on `send_message`), long root sessions emit non-blocking context-checkpoint nudges every 25 subagents or 200 invocations, and memory or recursion exhaustion in the guard itself fails closed (`deny`).

---

## Subagent Prompt & Report Contract

Pass headers one per line when calling `invoke_subagent` or `send_message`:

```markdown
TASK: <one-sentence goal>
ALLOWED_FILES: <comma-separated file paths on one line, or NONE>
REVIEW_LENS: <required for reviewer, e.g. security-bypass | edge-cases>
MODE: BEST_OF_N | COUNCIL | SPECIALIST
COHORT: <cohort id for Best-of-N>
COUNCIL_ID: <council id>
COUNCIL_ROLE: proposer | judge | synthesizer
EVAL_CMD: <non-trivial, non-mutating benchmark command>
STAGE: 1/2
SPEC_FILE: <artifactDirectoryPath>/scratch/spec_<task>.md
REPLAN_IF: <condition to stop early and replan>

RULES:
1. Read `SPEC_FILE` or `<file_path>`.
2. Keep edits inside `ALLOWED_FILES`.
3. Run `<test_command>` and report real output.
4. Write failure logs to `<artifactDirectoryPath>/scratch/<task_id>.log`.

REPORT FORMAT:
STATUS: COMPLETED | CHECKPOINT | NEEDS_REPLAN | BLOCKED | FAILED
FILES_CHANGED: <comma-separated paths or NONE>
VERIFICATION: <command run and result>
NOTES: <summary (VERDICT: ... or SCORE: ..., up to 10 `- ` bullets, <= 2400 chars total), or error + file://.log URI if BLOCKED/FAILED>
```

Quick rules that trip people up:
- **`ALLOWED_FILES:` must be on one comma-separated line** — multi-line YAML bullet lists are ignored by the header parser.
- **`SPEC_FILE:` needs three sections** (synonyms accepted): `SIGNATURES` (`API`, `INTERFACES`, `CONTRACTS`), `PITFALLS`/`INVARIANTS` (`EDGE CASES`, `RISKS`, `CONSTRAINTS`), and `VERIFICATION` (`TESTS`, `TESTING`, `ACCEPTANCE`).
- **Direct final-response delivery**: Subagents must start directly with `STATUS:` (no preamble), deliver their final `STATUS:` report in their final assistant response (`<= 2400` chars), and must not split payload data into `send_message` followed by final text.
- **Anonymous Councils**: Never mention model/provider names (`claude`, `gpt`, `gemini`, `flash`, `helium`, `hydrogen`, `carbon`, `neon`, `argon`, or configured custom model names) inside `judge` prompts, `swarm` briefs, or council roster names (`proposer-a`, `judge-1` are fine).
- **Failure reports**: `implementer` `BLOCKED`/`FAILED` reports require both a reason and a `file://.../*.log` link; read-only and scratch roles only need a short explanation. `scout` can reply with just `STATUS:` and `NOTES:`.

---

## CLI & Tests

```bash
# Inspect or manage guard state for the current workspace
# (`status` includes `modelAudit`; `doctor` flags silent flash -> heavy-model escalations)
python3 .agents/plugins/philharmonic_orchestra/scripts/orchestrator_guard.py status
python3 .agents/plugins/philharmonic_orchestra/scripts/orchestrator_guard.py doctor
python3 .agents/plugins/philharmonic_orchestra/scripts/orchestrator_guard.py activate
python3 .agents/plugins/philharmonic_orchestra/scripts/orchestrator_guard.py deactivate
python3 .agents/plugins/philharmonic_orchestra/scripts/orchestrator_guard.py reset

# Run the unit test suite
python3 -m pytest -q
# Or with stdlib unittest:
python3 -m unittest discover -s tests
```

---

## Repository Structure

```text
.
├── README.md
├── .agents/
│   └── plugins/
│       └── philharmonic_orchestra/
│           ├── hooks.json                      # Hook bindings (pre-invocation, pre-tool, post-tool, stop)
│           ├── models.json                     # Capability-tier -> wire model mappings, aliases & brand tokens
│           ├── plugin.json
│           ├── scripts/
│           │   ├── orchestrator_guard.py       # Hook entrypoint (fail-closed on memory/recursion errors)
│           │   └── guard/
│           │       ├── __init__.py             # Public guard package exports
│           │       ├── cli.py                  # status (with modelAudit) | activate | deactivate | reset | doctor
│           │       ├── constants.py            # Shared patterns, heading synonyms, and limits
│           │       ├── model_tiers.py          # Tier registry, models.json/env overrides & dynamic leak patterns
│           │       ├── state_store.py          # Locked atomic JSON state persistence and pruning
│           │       ├── identity.py             # Session/subagent binding, transcript checks, and checkpoint nudges
│           │       ├── path_guards.py          # Allowlist, scratch, simple glob, and protected-path checks
│           │       ├── ast_guard.py            # Test command and test-runner argument checks
│           │       ├── shell_tokens.py         # Shell tokenizer, env unwrapping, and EVAL_CMD checks
│           │       ├── shell_targets.py        # Shell write-target extraction for implementers
│           │       ├── root_allowlist.py       # Declarative closed-world allowlists for main agent & read-only roles
│           │       ├── subagent_policy.py      # Subagent, swarm, council, budget, scratch-py & workflow policies
│           │       ├── verification.py         # Post-tool ID pairing, test receipts, capped stop gates & diff auditing
│           │       └── policies.py             # Pre-tool policy dispatcher and guard plugin/state self-protection
│           └── skills/
│               └── philharmonic/
│                   ├── SKILL.md                # Slim core coordinator instructions and pattern flowchart
│                   └── references/
│                       └── advanced_patterns.md # On-demand Best-of-N and Council of Models specifications
└── tests/
    ├── fixtures/
    │   └── shell_oracle_golden.jsonl           # Golden shfmt AST/tokenizer oracle fixtures
    ├── shfmt_oracle.py                         # Differential shfmt oracle runner and normalizer
    ├── test_orchestrator_guard.py              # Full guard unit test suite
    └── test_shell_oracle.py                    # Shell parser differential oracle & fuzz tests
```
