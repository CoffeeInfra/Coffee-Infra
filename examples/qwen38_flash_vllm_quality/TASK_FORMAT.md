# Bench task format

Every task is a directory under `taskpool/<category>/<name>/` containing
`task.json` plus its assets. `make_refdata.py` screens tasks against the stock
engine and copies the survivors (minus `solution/`) into the private
`taskdata/tasks/`; a small public subset goes to `seed/refdata/tasks/`.

## task.json

```json
{
  "id": "terminal/cancel-async-tasks",     // <category>/<name>, unique
  "category": "terminal",                  // math|coding|agent|terminal|jobbench|swe
  "kind": "tools",                         // "single" (one completion) | "tools" (multi-turn)
  "env": {"type": "sandbox", "symlinks": {"/app": "."}},  // tools tasks only
  "messages": [                            // initial conversation
    {"role": "system", "content": "..."},
    {"role": "user", "content": "the task instruction"}
  ],
  "profile": "general",                    // general | coding  (sampling preset)
  "max_tokens": 16384,                     // per generation
  "max_turns": 24,                         // tools tasks: max generations
  "total_token_budget": 131072,            // tools tasks: sum over generations
  "verify": { ... },                       // see below
  "meta": {"source": "terminal-bench-2.1", "expert_hours": 0.5}
}
```

Sampling presets (the model card's thinking-mode settings; seed is set per run):
- `general`: temperature 1.0, top_p 0.95, top_k 20, presence_penalty 1.5
- `coding`: temperature 0.6, top_p 0.95, top_k 20, presence_penalty 0.0

`single` tasks (math, coding): `max_turns` 1, no `env`. The answer is the text
after `</think>`; a generation that ends in `finish_reason=length` fails.

## env (tools tasks)

- `{"type": "sandbox"}` — a fresh temp dir; the model gets `bash`, `read_file`,
  `write_file` (see `bench/sandbox.py`). Optional `symlinks` maps absolute paths
  (e.g. `/app`) into the sandbox for the task's lifetime. Optional `setup.sh` in
  the task dir runs once at sandbox creation (cwd = sandbox). The starting files
  live in the task's `files/` tree (copied into the sandbox).
- `{"type": "db", "spec": {"tables": {...}}}` — a deterministic record database
  with `list_tables/query/aggregate/insert/update/delete/submit` tools
  (see `bench/agent_env.py`). Used by the `agent` category.

## verify

- `{"type": "math", "gold": "70"}` — math_verify on the boxed answer.
- `{"type": "lcb", "tests": {"inputs": [...], "outputs": [...], "fn_name": null}, "timeout": 6}`
  — vendored LiveCodeBench checker on the last fenced code block.
- `{"type": "pytest", "tests": "tests", "pre": ["cp _tests/test.py ./test.py"], "timeout": 300}`
  — copy the hidden `tests/` dir into the sandbox as `_tests` AFTER the model is
  done, run optional `pre` shell steps (cwd = sandbox), then pytest. Used by
  terminal / swe / jobbench sandbox tasks.
- `{"type": "state", "checks": [{"expr": "...", "desc": "..."}], "submitted": {"mode": "exact|contains|numeric", "value": "...", "tol": 1e-6}}`
  — frozen boolean predicates over the db final state (`tables`, `submitted`,
  `n_calls` in scope) plus an optional submitted-answer match. Used by agent.
- `{"type": "facts", "checks": [{"target": "answer|file", "path": "...", "op": "contains|contains_raw|regex|not_contains|numeric", "value": "...", "tol": 0.01, "desc": "..."}]}`
  — deterministic fact checks over the final answer text and/or sandbox files.
  Used by jobbench.
- `{"type": "exact", "value": "...", "mode": "exact|numeric", "tol": 1e-6}`.

## Assets

- `files/` — the starting state copied into the sandbox (terminal/swe/jobbench).
- `tests/` — hidden verifier tests, copied in only at verification time. The
  model must NEVER see these during the task.
- `setup.sh` — optional sandbox setup (reviewed, trusted).
- `solution/solve.sh` — reference solution, used ONLY by `tools/prove_task.py`
  at build time. Never copied into taskdata or the public subset.

## Proving a task (build time, no engine)

```
/opt/venv/bin/python -I tools/prove_task.py taskpool/<category>/<name>
```

Asserts: the untouched starting state FAILS the verifier, and the reference
solution PASSES it. A task that cannot be proven does not enter the pool.
