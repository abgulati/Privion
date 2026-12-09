# Task: Readability Cleanup (Judgment Goals Only — Formatters Handle Mechanics)

## Context
You are cleaning up code in the LARS-Enterprise project: a Flask web app with a
Python backend in `web_app/` and a vanilla-JS frontend in `web_app/static/js/`.
The codebase grew through rapid iteration on an ultrawide monitor, producing
verbose comments, redundant error handling, scattered try/except blocks, and
stale type hints.

Mechanical style (line length, wrapping, quotes, spacing) is now owned by
formatters configured in this repo:
- Python: `ruff` (config: `ruff.toml` at repo root)
- JS: `prettier` (config: `web_app/.prettierrc`) (ignore for now, not yet setup, 
only ruff in scope)

Your job is the judgment work the formatters can't do. For reference on the
established cleanup style (error-message phrasing, comment conventions, legacy
banners), inspect these commits: `92214e7`, `921cb44`, `5ec6a96`, `4292b5a`,
`620df8b`, `a951be4`, `7524897`.

## Prime Directive
**Zero behavior change.** Do not refactor logic, change control flow, rename
public symbols, alter API routes, config keys, or env vars, or "improve"
anything beyond the goals below. If applying a goal would change runtime
behavior, skip it and note it in your report.

## Workflow: Autonomous Execution, Atomic Edits
Understand the task from the context and reference commits above, then work
**autonomously** through the entire provided Scope until all cleanup and
verification checks are complete.
- **Do NOT pause for approval** between batches or propose a plan and wait for
  sign-off — proceed directly to completion.
- **Keep individual edit calls small**: edit one large method or a handful of
  small related functions per tool call (never attempt to rewrite an entire
  large file in a single edit call).
- **Do NOT run any mutating Git commands** (`git add`, `git commit`, `git push`,
  `git checkout`, `git reset`, etc.). Leave all changes in the working tree for
  me to review and commit.

## Step 0 — Mechanical Pass & Baseline (do this first, before any manual edits)
1. Python files in scope: run `ruff format <files>`, then `ruff check <files>`
   (read-only, no `--fix`) to get the baseline list of `F401`/`F841`/`E501`
   findings.
2. JS files in scope (run from `web_app/`): run `npx prettier --write <files>`,
   then `npm run lint:js` (read-only) to get the baseline ESLint findings.

## Cleanup Goals (judgment work, applied after Step 0)

### 1. Comments & Docstrings
- Keep the knowledge, trim the verbosity: shorten wordy comments, never delete
  substance.
- Long inline `#` / `//` comments that can't fit the line → convert to block
  comments: `'''...'''` in Python, `/* ... */` in JS, placed above (or below)
  the code they describe. `'''` blocks are also acceptable as mid-function
  block comments, matching existing style.
- Trailing comments on `def` lines (e.g., return-type notes) → move into a
  short docstring as the first statement of the function body.
- Remove comments that merely restate the code.
- Preserve all TODOs verbatim (reformat for line length only).

### 2. Error Handling
This codebase uses central error handlers defined in `app.py`. Preserve their
use and audit that each call site uses the correct one:
- `handle_local_error(message, e)` — local (non-route) code where failure
  should halt execution. Logs, then re-raises the original exception
  (preserving the traceback) if `e` is passed, else raises
  `RuntimeError(message)`.
- `handle_api_error(message, e)` — Flask API route handlers. Logs and returns
  a 500 JSON error response; the route should `return handle_api_error(...)`.
- `handle_error_no_return(message, e)` — non-blocking log-and-proceed cases
  where execution must continue after the error.

Audit for and fix misuses:
- API routes that raise (or print) instead of `return handle_api_error(...)`.
- Local code that swallows a fatal error via `handle_error_no_return` or a
  bare print where `handle_local_error` is appropriate.
- Direct `raise Exception(msg)` → `raise RuntimeError(msg) from e` (preserve
  the original exception and traceback).
- Re-raising a caught exception unchanged → bare `raise`.

Additionally:
- Consolidate adjacent try/except blocks guarding one logical unit into a
  single try block; remove redundant nested try/except when an outer block
  already covers the failure.
- Shorten verbose error messages; standardize on a concise `"Error <action>: "`
  prefix. Drop "when attempting to <function_name>()" and "encountered error:"
  phrasing.
- Remove redundant status prints (e.g., "Created directory X" when
  `mkdir(exist_ok=True)` already guarantees it, or if/else exists/created print
  pairs → a single `mkdir(parents=True, exist_ok=True)`).

### 3. Type Hints
- Add missing type hints to function parameters and return values where the
  type is unambiguous from the code.
- Audit existing type hints for correctness — some may be stale or wrong after
  refactors; correct them to match the actual runtime type.
- Prefer built-in generics (`list`, `dict`, `tuple`, `set`) and types already
  importable in the module's scope.
- Exception for `typing` / `collections.abc`: you may import from `typing`
  (e.g. `Any`, `Optional`, `Union`) or `collections.abc` (e.g. `Iterable`,
  `Iterator`, `Generator`, `Callable`, `Sequence`, `Mapping`) when needed —
  use `Any` only for genuinely dynamic values (e.g. arbitrary JSON payloads)
  or as a placeholder for optional-package types, not as a shortcut.
- Do NOT add hints referencing optional / possibly-uninstalled packages (e.g.,
  ExLlamaV2 types) — leave those untyped or use `Any`.

### 4. Redundancy & Naming
- Remove redundant intermediate variables when a value is used exactly once
  (e.g., unpacking `read_return['key']` into a local only to use it once →
  use `config['key']` directly).
- Rename noisy locals to concise ones (`read_return` → `config`).
- Remove redundant `str()` casts and redundant `.exists()` checks before
  `mkdir(exist_ok=True)`.
- Remove unused imports flagged by `ruff check` (`F401`) when unambiguously
  unused (skip `try/except ImportError` availability checks or intentional
  re-exports, and note them in the report).
- Remove clearly-dead unused local variables in JS (per ESLint `no-unused-vars`
  findings) only when removal is unambiguously safe.

### 5. Dead Code
- Remove small commented-out code fragments.
- Large legacy blocks kept for reference: do NOT delete — add a clear banner
  comment marking them LEGACY and why (match the existing banner style in
  `tool-support.js`).

## Hard Constraints
- No behavior, logic, or control-flow changes.
- No renaming of functions, classes, routes, config keys, or env vars.
- Do not add new imports, **except** stdlib `typing` / `collections.abc`
  imports needed for Goal 3. Unused imports flagged by `ruff check` (`F401`)
  may be removed per Goal 4.
- Type hints may be added/corrected per Goal 3, but must not introduce new
  non-`typing`/`collections.abc` imports or references to optional packages.
- Preserve all TODOs and the substance of all comments.
- Do not fight the formatters: your manual edits must stay within the
  formatter's rules (~80 char lines, configured quote style). If in doubt,
  re-run the formatter on the file after editing.
- Do not touch files outside the provided scope.
- No Git commits, pushes, or staging.

## Verification (all must pass before reporting done)
- `ruff format --check <python files>` — clean
- `ruff check <python files>` — clean (or only intentionally skipped items
  noted in the report)
- `npx prettier --check <js files>` — clean
- `node --check <js files>` — clean
- `npm run lint:js` — report findings; fix only unambiguous in-scope
  `no-unused-vars`
- Self-review `git diff`: every hunk must be explainable as one of the goals
  above. Flag anything you're unsure about rather than guessing.

## Scope
[TO BE PROVIDED — module/method level]

## Report
When done, list:
1. Files changed, split into (a) formatter-only hunks and (b) judgment hunks.
2. Which goals were applied per file.
3. Error-handler misuses found and fixed.
4. Type hints added/corrected.
5. Linter findings intentionally skipped or left for my (user) review (e.g., guarded
   availability imports, ESLint items).
6. Any spots you skipped because a goal would have changed behavior.