"""Drive the engine through one bench task and verify the outcome.

Two task kinds, one loop:

* ``single`` -- one chat completion (math, coding). The answer is the text
  after the closing think tag; a generation that never leaves the thinking
  phase (finish_reason ``length``) fails, the rule qbench used.
* ``tools`` -- a multi-turn loop (agent, terminal, jobbench, swe). The model
  emits the checkpoint's native tool-call markup; the harness executes each
  call in the task's environment (a deterministic db state machine, or a real
  sandbox directory with a shell), appends the results as ``tool`` messages and
  chats again, until the model answers without a tool call or a budget runs
  out.

The loop lives on the coordinator side of the pipe, in the stdlib grader. The
engine worker only ever sees ordinary chat requests, so a candidate overlay
cannot see or specialise the bench logic.
"""

from __future__ import annotations

import json
import re
import time
from pathlib import Path

from .sandbox import SandboxEnv
from .agent_env import DbEnv
from . import verify as bench_verify

# The checkpoint's native tool-call format (chat_template.jinja); the literal
# angle-bracket tags are assembled below so this source stays plain ASCII.
_LT, _GT = chr(60), chr(62)
_OPEN_TC = _LT + "tool_call" + _GT
_CLOSE_TC = _LT + "/tool_call" + _GT
_OPEN_FN = _LT + "function="
_CLOSE_FN = _LT + "/function" + _GT
_OPEN_PA = _LT + "parameter="
_CLOSE_PA = _LT + "/parameter" + _GT
_THINK_CLOSE = _LT + "/think" + _GT

_TOOL_RE = re.compile(re.escape(_OPEN_TC) + r"\s*" + re.escape(_OPEN_FN)
                      + r"([^" + _GT + r"]+)" + _GT + r"\s*(.*?)" + re.escape(_CLOSE_FN)
                      + r"\s*" + re.escape(_CLOSE_TC), re.S)
_PARAM_RE = re.compile(re.escape(_OPEN_PA) + r"([^" + _GT + r"]+)" + _GT
                       + r"\s*(.*?)\s*" + re.escape(_CLOSE_PA), re.S)

# Model-card thinking-mode sampling (qbench PROFILES). seed is set per run.
PROFILES = {
    "general": {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "presence_penalty": 1.5},
    "coding": {"temperature": 0.6, "top_p": 0.95, "top_k": 20, "presence_penalty": 0.0},
}


def split_generation(text: str):
    """(reasoning, answer, tool_calls) from a raw continuation.

    The generation prompt ends in an open think tag, so the text is
    reasoning + close-think + answer, plus any tool-call blocks. If the model
    never closed the think tag (truncated mid-reasoning), everything is
    reasoning and the answer is empty.
    """
    text = text or ""
    if _THINK_CLOSE in text:
        reasoning, rest = text.split(_THINK_CLOSE, 1)
    else:
        reasoning, rest = text, ""
    calls = []
    for m in _TOOL_RE.finditer(rest):
        name = m.group(1).strip()
        args = {k.strip(): v for k, v in _PARAM_RE.findall(m.group(2))}
        calls.append({"name": name, "arguments": args})
    answer = _TOOL_RE.sub("", rest).strip()
    return reasoning.strip(), answer, calls


def _make_env(task: dict, sandbox_root: Path):
    env_spec = task.get("env") or {}
    t = env_spec.get("type")
    if t == "sandbox":
        return SandboxEnv(Path(task["_dir"]), sandbox_root, env_spec)
    if t == "db":
        return DbEnv(env_spec.get("spec") or {})
    return None


class Runner:
    def __init__(self, chat, sandbox_root: Path, verify_python: str,
                 dispatch: Path, tools_timeout: float = 600.0):
        self.chat = chat
        self.sandbox_root = Path(sandbox_root)
        self.verify_python = verify_python
        self.dispatch = Path(dispatch)
        self.tools_timeout = tools_timeout

    def run_task(self, task: dict, seed: int = 0, transcript_dir: Path | None = None) -> dict:
        t0 = time.perf_counter()
        kind = task.get("kind", "single")
        profile = task.get("profile", "general")
        sampling = {**PROFILES.get(profile, PROFILES["general"]), "seed": int(seed)}
        max_tokens = int(task.get("max_tokens", 8192))
        max_turns = int(task.get("max_turns", 1 if kind == "single" else 24))
        budget = int(task.get("total_token_budget", 10 ** 9))

        env = None
        transcript = []
        answer, finish = "", None
        turns = tokens = 0
        error = None
        try:
            env = _make_env(task, self.sandbox_root)
            if env is not None and getattr(env, "setup_error", None):
                raise RuntimeError(f"sandbox setup failed: {env.setup_error}")
            tools = env.tool_defs() if env is not None else None
            messages = list(task["messages"])
            while turns < max_turns and tokens < budget:
                res = self.chat(messages, tools, sampling, max_tokens)
                turns += 1
                tokens += int(res.get("n_tokens", 0))
                finish = res.get("finish_reason")
                reasoning, ans, calls = split_generation(res.get("text", ""))
                transcript.append({"turn": turns, "finish": finish,
                                   "n_tokens": res.get("n_tokens"),
                                   "reasoning_chars": len(reasoning),
                                   "answer": ans[:2000],
                                   "calls": [{"name": c["name"]} for c in calls]})
                if not calls:
                    answer = ans
                    break
                messages.append({"role": "assistant", "content": ans,
                                 "reasoning_content": reasoning,
                                 "tool_calls": [{"function": {"name": c["name"],
                                                              "arguments": c["arguments"]}}
                                                for c in calls]})
                for c in calls:
                    result = env.call(c["name"], c["arguments"])
                    messages.append({"role": "tool", "content": str(result),
                                     "name": c["name"]})
                answer = ans
                if finish == "length":
                    break
            passed, detail = bench_verify.verify_task(
                task, answer, env, finish, verify_python=self.verify_python,
                dispatch=self.dispatch, tools_timeout=self.tools_timeout)
        except Exception as exc:
            passed, detail = False, {"error": f"{type(exc).__name__}: {exc}"[:400]}
            error = f"{type(exc).__name__}: {exc}"[:300]
        finally:
            if env is not None:
                try:
                    env.cleanup()
                except Exception:
                    pass

        result = {"id": task["id"], "category": task["category"], "passed": bool(passed),
                  "turns": turns, "tokens": tokens, "finish": finish,
                  "wall_s": round(time.perf_counter() - t0, 2), "detail": detail}
        if error:
            result["error"] = error
        if transcript_dir is not None:
            try:
                safe = task["id"].replace("/", "__")
                Path(transcript_dir).mkdir(parents=True, exist_ok=True)
                (Path(transcript_dir) / f"{safe}.json").write_text(
                    json.dumps({"result": result, "transcript": transcript}, indent=2,
                               ensure_ascii=False))
            except Exception:
                pass
        return result
