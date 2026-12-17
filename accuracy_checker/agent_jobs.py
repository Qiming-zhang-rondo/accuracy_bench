"""Private FIFO of diagnostic CLI jobs for the local Agent API.

Only status metadata survives a restart. A new worker never retries a request
whose original input (intentionally held only in memory) is unavailable.
"""

from __future__ import annotations

import copy
import json
import os
import re
import signal
import stat
import subprocess
import sys
import tempfile
import threading
import uuid
from collections import OrderedDict
from datetime import datetime, timezone
from pathlib import Path


_ID = re.compile(r"[0-9a-f]{32}")
_METADATA = frozenset({
    "mode", "model", "issue_mode", "parent_id", "input_hash", "profile_hash",
    "activation_profile", "activation_quant", "sampling_trace_steps", "target_layers",
    "lm_head_activation_quant",
})
_PENDING = {"queued", "running"}
_TERMINAL = {"succeeded", "failed", "cancelled", "interrupted"}
_MAX_WAITING = 32
_ERRORS = {
    "start": "Unable to start the diagnostic process.",
    "exit": "The diagnostic process returned an error.",
    "report": "The diagnostic process did not produce a report.",
    "storage": "Job storage is unavailable.",
}


def _now():
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


def _metadata(data):
    # Request validation lives in the API. Keep a separate persistence allowlist
    # so new fields (in particular request content) are private by default.
    result = {}
    for key in _METADATA.intersection(data):
        value = data[key]
        if isinstance(value, (str, int, bool)) or value is None:
            result[key] = value
        elif key == "target_layers" and isinstance(value, (list, tuple)) and all(type(i) is int for i in value):
            result[key] = list(value)
    return result


def _real_dir(path):
    return not path.is_symlink() and path.is_dir()


def _regular(path):
    return not path.is_symlink() and path.is_file()


_PROGRESS = re.compile(
    r"(?:\[Sharded L1\][ \t]+)?(?:处理[ \t]+)?shard[ \t]+([0-9]{1,9})/([0-9]{1,9})\b"
    r"|\[([1-6])/6\]"
    r"|\[generate\][ \t]+([0-9]{1,12})[ \t]+tokens?\b"
)


def _progress(log):
    """Read a bounded tail of a private log. Return only known numeric counters."""
    if not _regular(log):
        return None
    size = 16 * 1024
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    try:
        fd = os.open(log, flags)
        try:
            info = os.fstat(fd)
            if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                return None
            os.lseek(fd, max(0, info.st_size - size), os.SEEK_SET)
            tail = os.read(fd, size)
        finally:
            os.close(fd)
    except OSError:
        return None
    for line in reversed(tail.decode("utf-8", errors="replace").splitlines()):
        match = _PROGRESS.match(line.lstrip())
        if match:
            current, total, step, tokens = match.groups()
            if tokens is not None:
                return {"stage": "generation", "current": int(tokens)}
            if step is not None:
                return {"stage": "step", "current": int(step), "total": 6}
            if 0 < int(current) <= int(total):
                return {"stage": "shard", "current": int(current), "total": int(total)}
    return None


def _write(path, state):
    """Replace a status snapshot atomically without exposing temporary files."""
    if not _real_dir(path.parent) or path.is_symlink():
        raise OSError("Unsafe job directory")
    fd, temp = tempfile.mkstemp(dir=path.parent, prefix=".status-")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as out:
            json.dump(state, out, ensure_ascii=False, allow_nan=False)
        os.replace(temp, path)
    finally:
        Path(temp).unlink(missing_ok=True)


def _signal(proc, force=False):
    try:
        if os.name == "posix":
            # A diagnostic may spawn helper processes holding accelerator memory.
            os.killpg(proc.pid, signal.SIGKILL if force else signal.SIGTERM)
        elif force:
            proc.kill()
        else:
            proc.terminate()
    except ProcessLookupError:
        pass


class JobQueue:
    """Serialize inference work; submit/get/list/cancel may run on many HTTP threads."""

    def __init__(self, root: Path, *, python=sys.executable, script=None):
        root = Path(root).expanduser()
        if root.is_symlink():
            raise ValueError("Job root must not be a symlink")
        root.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.root = root.resolve(strict=True)
        self._python = os.fspath(python)
        if os.sep in self._python:
            self._python = os.path.abspath(self._python)  # preserve venv links
        path = Path(script) if script is not None else Path(__file__).resolve().parents[1] / "run_accuracy_check.py"
        self._script = str(path.resolve())
        self._condition = threading.Condition()
        self._jobs = {}
        self._waiting = OrderedDict()
        self._active = None
        self._stop_reason = None
        self._closed = False
        self._lock_fd = None
        self._worker = threading.Thread(target=self._run, name="accuracy-agent", daemon=True)
        try:
            if os.name == "posix":
                # A second API on the same root must not mark live jobs interrupted.
                import fcntl
                self._lock_fd = os.open(self.root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
                try:
                    fcntl.flock(self._lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError as exc:
                    raise RuntimeError("The job directory is already in use") from exc
            self._recover()
            self._worker.start()
        except BaseException:
            self._release_lock()
            raise

    def _release_lock(self):
        if self._lock_fd is not None:
            os.close(self._lock_fd)
            self._lock_fd = None

    def _recover(self):
        for folder in self.root.iterdir():
            path = folder / ".job.json"
            if not _ID.fullmatch(folder.name) or not _real_dir(folder) or not _regular(path):
                continue
            try:
                raw = json.loads(path.read_text(encoding="utf-8"))
                if (not isinstance(raw, dict) or raw.get("id") != folder.name
                        or raw.get("status") not in _PENDING | _TERMINAL
                        or not isinstance(raw.get("metadata"), dict)
                        or not isinstance(raw.get("created_at"), str)
                        or not isinstance(raw.get("updated_at"), str)):
                    continue
                state = {k: raw[k] for k in ("id", "status", "created_at", "updated_at")}
                state["metadata"] = _metadata(raw["metadata"])
                state["returncode"] = raw.get("returncode") if type(raw.get("returncode")) is int else None
                if state["status"] == "failed" and raw.get("error") in _ERRORS.values():
                    state["error"] = raw["error"]
                if state["status"] in _PENDING:
                    state.update(status="interrupted", updated_at=_now(), returncode=None)
                    _write(path, state)
                self._jobs[folder.name] = state
            except (OSError, ValueError, TypeError):
                # A single malformed archive must not disable the service.
                continue

    def _lookup(self, job_id):
        if not isinstance(job_id, str) or not _ID.fullmatch(job_id) or job_id not in self._jobs:
            raise KeyError(job_id)
        folder = self.root / job_id
        if not _real_dir(self.root) or not _real_dir(folder) or not _regular(folder / ".job.json"):
            raise KeyError(job_id)
        return self._jobs[job_id]

    def _update(self, job_id, status, returncode=None, error=None):
        job = self._jobs[job_id]
        job.update(status=status, returncode=returncode, updated_at=_now())
        if error:
            job["error"] = _ERRORS[error]
        try:
            if not _real_dir(self.root):
                raise OSError("Unsafe root")
            _write(self.root / job_id / ".job.json", job)
        except OSError:
            job.update(status="failed", error=_ERRORS["storage"])

    def submit(self, argv: list[str], stdin: str, metadata: dict, *, cache_id=None) -> dict:
        if (not isinstance(stdin, str) or not isinstance(argv, list)
                or not isinstance(metadata, dict)
                or any(not isinstance(a, str) or "\x00" in a or a.split("=", 1)[0] in
                       {"--", "--output_dir", "--cache_dir", "--clean_cache"} for a in argv)):
            raise ValueError("Invalid arguments or reserved job options")
        with self._condition:
            if self._closed:
                raise RuntimeError("Job queue is closed")
            if len(self._waiting) >= _MAX_WAITING:
                raise RuntimeError("Job queue is full")
            if not _real_dir(self.root):
                raise RuntimeError(_ERRORS["storage"])
            if cache_id is not None:
                self._lookup(cache_id)
                if (self.root / cache_id / ".cache").is_symlink():
                    raise KeyError(cache_id)
            job_id = uuid.uuid4().hex
            folder = self.root / job_id
            folder.mkdir(mode=0o700)
            now = _now()
            state = dict(id=job_id, status="queued", metadata=_metadata(metadata),
                         created_at=now, updated_at=now, returncode=None)
            _write(folder / ".job.json", state)
            self._jobs[job_id] = state
            self._waiting[job_id] = (argv.copy(), stdin, cache_id or job_id)
            self._condition.notify_all()
            return copy.deepcopy(state)

    def get(self, job_id) -> dict:
        with self._condition:
            result = copy.deepcopy(self._lookup(job_id))
        if result["status"] == "running":
            progress = _progress(self.root / job_id / ".job.log")
            if progress is not None:
                result["progress"] = progress
        return result

    def list(self, limit=20) -> list[dict]:
        with self._condition:
            result = []
            for job in sorted(self._jobs.values(), key=lambda j: j["created_at"], reverse=True):
                if len(result) >= limit:
                    break
                try:
                    result.append(copy.deepcopy(self._lookup(job["id"])))
                except KeyError:
                    continue
            return result

    def _stop(self, job_id, reason):
        if job_id in self._waiting:
            del self._waiting[job_id]
            self._update(job_id, reason)
        elif self._active is not None and self._active[0] == job_id:
            process = self._active[1]
            self._stop_reason = self._stop_reason or reason
            _signal(process)
            # Wait without holding the lock required by the worker to reap it.
            def stopped():
                return self._active is None or self._active[0] != job_id
            if not self._condition.wait_for(stopped, timeout=2):
                _signal(process, force=True)
                self._condition.wait_for(stopped)

    def cancel(self, job_id) -> dict:
        with self._condition:
            job = self._lookup(job_id)
            self._stop(job_id, "cancelled")
            return copy.deepcopy(job)

    def close(self):
        with self._condition:
            self._closed = True
            for job_id in tuple(self._waiting):
                self._stop(job_id, "interrupted")
            if self._active:
                self._stop(self._active[0], "interrupted")
            self._condition.notify_all()
        self._worker.join()
        with self._condition:
            self._release_lock()

    def _launch(self, job_id, argv, cache_id):
        self._lookup(job_id)
        self._lookup(cache_id)
        folder = self.root / job_id
        report = folder / "report"
        cache = self.root / cache_id / ".cache"
        report.mkdir(mode=0o700)
        cache.mkdir(mode=0o700, exist_ok=True)
        if not _real_dir(cache):
            raise OSError("Unsafe cache")
        cmd = [self._python, self._script, *argv, "--output_dir", str(report), "--cache_dir", str(cache)]
        env = os.environ.copy()
        env.pop("ACCURACY_BENCH_TOKEN", None)
        env["ACCURACY_BENCH_PRIVATE_RUN"] = "1"
        # Boundary's temporary chat request is private even on cancellation.
        env["TMPDIR"] = str(folder)
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
        with os.fdopen(os.open(folder / ".job.log", flags, 0o600), "wb") as log:
            return subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=log, stderr=subprocess.STDOUT,
                                    cwd=folder, env=env, shell=False, start_new_session=(os.name == "posix"))

    def _finish(self, job_id, rc):
        report = self.root / job_id / "report"
        if self._stop_reason:
            self._update(job_id, self._stop_reason, rc)
        elif rc:
            self._update(job_id, "failed", rc, "exit")
        elif (_real_dir(self.root) and _real_dir(report.parent) and _real_dir(report)
              and any(_regular(report / name) for name in ("report_data.json", "boundary_result.json"))):
            self._update(job_id, "succeeded", rc)
        else:
            self._update(job_id, "failed", rc, "report")

    def _run(self):
        while True:
            with self._condition:
                self._condition.wait_for(lambda: self._closed or self._waiting)
                if self._closed:
                    return
                job_id, (argv, stdin, cache_id) = self._waiting.popitem(last=False)
                self._update(job_id, "running")
                if self._jobs[job_id]["status"] != "running":
                    continue
                try:
                    process = self._launch(job_id, argv, cache_id)
                except (OSError, ValueError, KeyError, subprocess.SubprocessError):
                    self._update(job_id, "failed", error="start")
                    continue
                self._active = (job_id, process)
                self._stop_reason = None
            try:
                # communicate drains stdin even for inputs above the argv or pipe limit.
                process.communicate(input=stdin.encode("utf-8"))
            except (OSError, ValueError):
                _signal(process, force=True)
                process.wait()
            finally:
                del argv, stdin
                with self._condition:
                    self._finish(job_id, process.returncode)
                    self._active = None
                    self._condition.notify_all()
