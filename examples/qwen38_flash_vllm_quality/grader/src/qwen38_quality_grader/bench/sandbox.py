"""A real sandbox directory for terminal-bench / swe / jobbench tasks.

Each task ships a ``files/`` tree (the starting state) and an optional
``setup.sh`` (run once, reviewed by the task author, to arrange permissions,
symlinks, git repos, ...). The model gets three tools -- ``bash``,
``read_file``, ``write_file`` -- and works in the sandbox exactly as it would
in a terminal. Verification runs afterwards, against the final state.

Containment is practical, not a security boundary: this host runs as root
without user namespaces, and the framework's own agents already execute
arbitrary code on it. What the sandbox does guarantee:

* a fresh directory per task, deleted afterwards;
* every command runs with cwd inside it, a scrubbed environment (no NAS
  credentials, no engine paths), a wall-clock timeout and RLIMIT_CPU / FSIZE;
* a denylist of catastrophic patterns (``rm -rf /``, ``mkfs``, ``dd`` onto a
  device, shutdown/reboot, fork bombs) -- a degraded engine must not be able
  to take the host down through a bench task;
* ``read_file`` / ``write_file`` resolve inside the sandbox.

The model's commands are otherwise unrestricted: that is the benchmark.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

#: Patterns that end the task immediately (and fail it) instead of running.
_DENY = [
    r"\brm\s+(-[a-z]*[rf][a-z]*\s+)+(/|/\*|~|\$HOME)(\s|$)",
    r"\bmkfs\b", r"\bfdisk\b", r"\bshutdown\b", r"\breboot\b", r"\bhalt\b",
    r"\bpoweroff\b", r"\bdd\b[^|;&]*\bof=/dev/", r">\s*/dev/[sh]d",
    r":\(\)\s*\{.*\};\s*:", r"\bkill\s+(-9\s+)?-1\b", r"\bchmod\s+-R\s+777\s+/\s*$",
    r"\b(useradd|userdel|usermod|passwd|visudo)\b", r"\biptables\b", r"\bmount\b",
    r"\b(pkill|killall)\b", r"\b(curl|wget)\b[^|;&]*\|\s*(ba)?sh",
]
_DENY_RE = [re.compile(p) for p in _DENY]

_SCRUB_ENV_KEYS = ("PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV", "HF_TOKEN",
                   "HUGGING_FACE_HUB_TOKEN", "AWS_SECRET_ACCESS_KEY", "OPENAI_API_KEY")


#: The tools interpreter's bin dir leads the sandbox PATH so `python`/`python3`
#: resolve to /opt/venv's python -- which has numpy/scipy/pandas/eigenpy/rdflib
#: etc. that several terminal-bench tasks need. The system python3 has none of
#: these, and the sandbox scrubs PYTHONPATH, so without this the model could
#: not import them. Running model code under /opt/venv is the same trust model
#: as the rest of the harness (root, fresh sandbox dir, resource limits).
TOOLS_BIN = "/opt/venv/bin"
SANDBOX_PATH = TOOLS_BIN + ":/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"


def _clean_env(sandbox: Path) -> dict:
    env = {k: v for k, v in os.environ.items() if k not in _SCRUB_ENV_KEYS}
    env.update({
        "HOME": str(sandbox),
        "PWD": str(sandbox),
        "PATH": SANDBOX_PATH,
        "LANG": "C.UTF-8",
        "TERM": "dumb",
        "PYTHONDONTWRITEBYTECODE": "1",
    })
    return env


def _limits():
    import resource

    def set_limits():
        resource.setrlimit(resource.RLIMIT_CPU, (120, 120))
        resource.setrlimit(resource.RLIMIT_FSIZE, (256 * 1024 * 1024, 256 * 1024 * 1024))
        resource.setrlimit(resource.RLIMIT_NPROC, (512, 512))

    return set_limits


class SandboxEnv:
    """One task's working directory plus the bash/read/write tool surface.

    ``spec`` (the task's ``env``) may declare ``symlinks``: absolute paths
    (``/app`` for terminal-bench tasks) that point into the sandbox for the
    task's lifetime, so the original instructions and verifiers keep their
    paths. Only one sandbox task may run at a time -- the grader holds the GPU
    lock and runs tasks serially, and the symlinks are removed on cleanup.
    """

    def __init__(self, task_dir: Path, sandbox_root: Path, spec: dict | None = None,
                 setup_timeout: float = 300.0):
        self.task_dir = Path(task_dir)
        self.root = Path(tempfile.mkdtemp(prefix="q38q_", dir=str(sandbox_root)))
        self.log: list[dict] = []
        self._symlinks: list[Path] = []
        spec = spec or {}
        for link, target in (spec.get("symlinks") or {}).items():
            lp = Path(link)
            dst = (self.root / target).resolve()
            if lp.exists() or lp.is_symlink():
                if lp.is_symlink() and lp.resolve() == dst:
                    continue
                raise RuntimeError(f"symlink path {link} already exists; "
                                   "a previous sandbox task leaked it")
            lp.symlink_to(dst)
            self._symlinks.append(lp)
        files = self.task_dir / "files"
        if files.is_dir():
            shutil.copytree(files, self.root, dirs_exist_ok=True)
        setup = self.task_dir / "setup.sh"
        self.setup_error = None
        if setup.is_file():
            r = subprocess.run(["bash", str(setup)], cwd=str(self.root),
                               capture_output=True, text=True, timeout=setup_timeout,
                               env=_clean_env(self.root))
            if r.returncode != 0:
                self.setup_error = f"setup.sh rc={r.returncode}: {r.stderr[-800:]}"

    # ------------------------------------------------------------------ tools

    def tool_defs(self) -> list[dict]:
        return [
            {"type": "function", "function": {
                "name": "bash",
                "description": "Run a bash command in the task working directory and return its exit code, stdout and stderr. Use it for anything a terminal can do.",
                "parameters": {"type": "object", "properties": {
                    "command": {"type": "string", "description": "The bash command to run."},
                    "timeout": {"type": "integer", "description": "Optional wall-clock timeout in seconds (default 120, max 600)."}},
                    "required": ["command"]}}},
            {"type": "function", "function": {
                "name": "read_file",
                "description": "Read a text file relative to the task working directory. Returns up to 40000 characters.",
                "parameters": {"type": "object", "properties": {
                    "path": {"type": "string"}}, "required": ["path"]}}},
            {"type": "function", "function": {
                "name": "write_file",
                "description": "Write (create or overwrite) a text file relative to the task working directory. Parent directories are created.",
                "parameters": {"type": "object", "properties": {
                    "path": {"type": "string"},
                    "content": {"type": "string"}}, "required": ["path", "content"]}}},
        ]

    def call(self, name: str, args: dict) -> str:
        try:
            if name == "bash":
                return self._bash(str(args.get("command", "")), args.get("timeout"))
            if name == "read_file":
                return self._read(str(args.get("path", "")))
            if name == "write_file":
                return self._write(str(args.get("path", "")), str(args.get("content", "")))
            return f"error: unknown tool {name!r}"
        except Exception as exc:
            return f"error: {type(exc).__name__}: {exc}"

    def _bash(self, command: str, timeout=None) -> str:
        for pat in _DENY_RE:
            if pat.search(command):
                self.log.append({"tool": "bash", "command": command[:2000], "denied": True})
                return ("error: this command is blocked by the sandbox policy. "
                        "Work inside the task directory; do not touch the host system.")
        try:
            t = min(600.0, max(1.0, float(timeout))) if timeout else 120.0
        except (TypeError, ValueError):
            t = 120.0
        self.log.append({"tool": "bash", "command": command[:2000]})
        try:
            r = subprocess.run(["bash", "-c", command], cwd=str(self.root),
                               capture_output=True, text=True, timeout=t,
                               env=_clean_env(self.root), preexec_fn=_limits())
        except subprocess.TimeoutExpired:
            return f"error: command timed out after {t:.0f}s"
        out = (r.stdout or "")[-8000:]
        err = (r.stderr or "")[-4000:]
        return f"exit_code: {r.returncode}\nstdout:\n{out}\nstderr:\n{err}"

    def _resolve(self, path: str) -> Path:
        p = (self.root / path).resolve()
        if not str(p).startswith(str(self.root.resolve())):
            raise ValueError("path escapes the task directory")
        return p

    def _read(self, path: str) -> str:
        p = self._resolve(path)
        if not p.is_file():
            return f"error: {path} is not a file"
        data = p.read_bytes()[:40000]
        try:
            return data.decode("utf-8")
        except UnicodeDecodeError:
            return f"error: {path} is not UTF-8 text ({len(p.read_bytes())} bytes)"

    def _write(self, path: str, content: str) -> str:
        p = self._resolve(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")
        return f"wrote {len(content)} characters to {path}"

    # ------------------------------------------------------------- lifecycle

    def state(self) -> dict:
        return {"sandbox": str(self.root)}

    def cleanup(self):
        for lp in self._symlinks:
            try:
                if lp.is_symlink():
                    lp.unlink()
            except OSError:
                pass
        shutil.rmtree(self.root, ignore_errors=True)


#: The system prompt every sandbox task gets. Short and factual: the task's
#: own instruction carries the specifics.
SANDBOX_SYSTEM = (
    "You are an expert engineer working in a Linux terminal. You have bash, "
    "read_file and write_file tools, all operating in the task working "
    "directory. Solve the task completely by acting on the environment: "
    "inspect first, then make the changes, then verify your work with the "
    "tools before you finish. When everything is done, reply with a short "
    "summary and no tool call. Do not ask questions; make reasonable "
    "assumptions and proceed."
)
