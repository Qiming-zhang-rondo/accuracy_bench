"""Private FIFO orchestration without a model, serving framework or GPU."""

import json
import os
import stat
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from accuracy_checker.agent_jobs import JobQueue


@pytest.fixture
def script(tmp_path):
    child = tmp_path / "fake diagnostic.py"
    child.write_text("""
import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument('--action', default='ok')
p.add_argument('--arg')
p.add_argument('--output_dir', type=Path)
p.add_argument('--cache_dir', type=Path)
a = p.parse_args()
cwd = Path.cwd()
assert a.output_dir == cwd / 'report' and not list(a.output_dir.iterdir())
assert a.cache_dir.name == '.cache' and a.cache_dir.is_dir()
assert 'ACCURACY_BENCH_TOKEN' not in os.environ
assert os.environ['ACCURACY_BENCH_PRIVATE_RUN'] == '1'
if a.action == 'wait':
    Path('started').touch()
    while not Path('go').exists():
        time.sleep(.01)
data = sys.stdin.buffer.read()
print('private log secret content')
print('private stderr', file=sys.stderr)
if a.action == 'fail':
    sys.exit(12)
if a.action == 'empty':
    sys.exit(0)
report = a.output_dir / ('boundary_result.json' if a.action == 'boundary' else 'report_data.json')
if a.action == 'symlink':
    report.symlink_to(Path(__file__))
    sys.exit(0)
report.write_text(json.dumps(dict(
    digest=hashlib.sha256(data).hexdigest(), arg=a.arg, cwd=str(cwd),
    cache=str(a.cache_dir), pythonpath=os.environ.get('PYTHONPATH'),
    # A diagnostic execution can succeed even when the classification is invalid.
    boundary_result='INVALID_RUN',
)))
""", encoding="utf-8")
    return child


@pytest.fixture
def queue(tmp_path, script):
    q = JobQueue(tmp_path / "jobs", python=sys.executable, script=script)
    try:
        yield q
    finally:
        q.close()


def _until(predicate, seconds=8):
    start = time.monotonic()
    while time.monotonic() - start < seconds:
        value = predicate()
        if value:
            return value
        time.sleep(.01)
    pytest.fail("Timed out waiting for job state")


def _finish(q, job):
    def terminal():
        data = q.get(job["id"])
        return data if data["status"] not in ("running", "queued") else None
    return _until(terminal)


def _block(q, stdin=""):
    job = q.submit(["--action", "wait"], stdin, {"mode": "l1"})
    _until((q.root / job["id"] / "started").exists)
    assert q.get(job["id"])["status"] == "running"
    return job


def test_private_submission_and_cache_reuse(queue, monkeypatch):
    import hashlib
    monkeypatch.setenv("ACCURACY_BENCH_TOKEN", "bearer-should-not-leak")
    monkeypatch.setenv("PYTHONPATH", str(queue.root / "custom-env"))
    msg = "stdin中文*" * 100_000
    literal = "$(touch unwanted); private-argument"
    metadata = {"mode": "l1", "model": "pair", "target_layers": [1, 3],
                "argv": ["secret"], "prompt": "private prompt", "token": "secret",
                "request": {"data": "private request"}}
    job = queue.submit(["--arg", literal], msg, metadata)
    assert job["status"] == "queued" and job["returncode"] is None
    assert len(job["id"]) == 32 and int(job["id"], 16) >= 0
    metadata["target_layers"].append(5)
    job["metadata"]["model"] = "do not mutate"
    final = _finish(queue, job)
    assert final["status"] == "succeeded" and final["returncode"] == 0
    assert final["metadata"] == {"mode": "l1", "model": "pair", "target_layers": [1, 3]}
    assert final["updated_at"] >= final["created_at"]
    folder = queue.root / job["id"]
    assert not (folder / "unwanted").exists()
    report = json.loads((folder / "report" / "report_data.json").read_text())
    assert report["digest"] == hashlib.sha256(msg.encode()).hexdigest()
    assert report["arg"] == literal and report["pythonpath"] == os.environ["PYTHONPATH"]
    assert Path(report["cwd"]) == folder and Path(report["cache"]) == folder / ".cache"
    state = (folder / ".job.json").read_text()
    assert json.loads(state) == final
    assert all(s not in state for s in ("private", "secret", "stdin", "bearer"))
    log = folder / ".job.log"
    assert "private log" in log.read_text() and "private stderr" in log.read_text()
    if os.name == "posix":
        assert stat.S_IMODE(log.stat().st_mode) == 0o600
        assert stat.S_IMODE((folder / ".job.json").stat().st_mode) == 0o600
    child = queue.submit([], "", {"mode": "l2", "parent_id": job["id"]}, cache_id=job["id"])
    assert _finish(queue, child)["status"] == "succeeded"
    l2 = json.loads((queue.root / child["id"] / "report" / "report_data.json").read_text())
    assert l2["cache"] == report["cache"]
    assert [j["id"] for j in queue.list()] == [child["id"], job["id"]]
    assert queue.list(limit=1) == [queue.get(child["id"])]
    assert queue.list(0) == []


@pytest.mark.parametrize("action,returncode,status", [
    ("fail", 12, "failed"), ("empty", 0, "failed"), ("boundary", 0, "succeeded"),
    pytest.param("symlink", 0, "failed", marks=pytest.mark.skipif(os.name != "posix", reason="needs symlinks")),
])
def test_completion_criteria_and_safe_error(queue, action, returncode, status):
    job = queue.submit(["--action", action], "", {"mode": "boundary"})
    final = _finish(queue, job)
    assert final["status"] == status and final["returncode"] == returncode
    assert ("error" in final) == (status == "failed")
    assert "private" not in json.dumps(final)
    assert queue.cancel(job["id"]) == final


def test_concurrent_submit_respects_fifo_and_waiting_bound(queue):
    running = _block(queue)
    with ThreadPoolExecutor(max_workers=8) as pool:
        waiting = list(pool.map(lambda i: queue.submit([], "", {"model": str(i)}), range(32)))
    assert len({x["id"] for x in waiting}) == 32
    assert all(queue.get(j["id"])["status"] == "queued" for j in waiting)
    with pytest.raises(RuntimeError, match="full"):
        queue.submit([], "", {})
    assert queue.cancel(waiting[0]["id"])["status"] == "cancelled"
    assert queue.submit([], "", {})["status"] == "queued"
    assert not (queue.root / waiting[0]["id"] / ".job.log").exists()
    queue.close()
    assert queue.get(running["id"])["status"] == "interrupted"
    assert queue.get(waiting[-1]["id"])["status"] == "interrupted"
    with pytest.raises(RuntimeError, match="closed"):
        queue.submit([], "", {})


def test_cancel_while_input_pipe_is_full(queue):
    blocked = _block(queue, "x" * 2_000_000)
    first = queue.submit(["--action", "wait"], "", {})
    second = queue.submit([], "", {})
    assert queue.cancel(blocked["id"])["status"] == "cancelled"
    _until((queue.root / first["id"] / "started").exists)
    assert queue.get(second["id"])["status"] == "queued"
    (queue.root / first["id"] / "go").touch()
    assert _finish(queue, first)["status"] == "succeeded"
    assert _finish(queue, second)["status"] == "succeeded"


def test_restart_is_read_only_for_terminal_and_never_replays_input(queue, script):
    done = _finish(queue, queue.submit([], "", {"mode": "full"}))
    if os.name == "posix":
        with pytest.raises(RuntimeError, match="already in use"):
            JobQueue(queue.root, script=script)
    queue.close()
    for i, status in enumerate(("queued", "running")):
        folder = queue.root / (str(i) * 32)
        folder.mkdir()
        data = dict(done, id=folder.name, status=status, returncode=None, argv=["private"])
        (folder / ".job.json").write_text(json.dumps(data))
    malformed = queue.root / ("f" * 32)
    malformed.mkdir()
    (malformed / ".job.json").write_text("broken")
    second = JobQueue(queue.root, script=script)
    try:
        assert second.get(done["id"]) == done
        assert len(second.list()) == 3
        for i in ("0", "1"):
            folder = queue.root / (i * 32)
            assert second.get(folder.name)["status"] == "interrupted"
            assert json.loads((folder / ".job.json").read_text()) == second.get(folder.name)
            assert not (folder / ".job.log").exists()
    finally:
        second.close()


def test_invalid_id_and_reserved_flags(queue):
    for invalid in ("../outside", "F" * 32, "b" * 32, "", "abc", [1], None):
        with pytest.raises(KeyError):
            queue.get(invalid)
        with pytest.raises(KeyError):
            queue.cancel(invalid)
        if invalid is not None:
            with pytest.raises(KeyError):
                queue.submit([], "", {}, cache_id=invalid)
    for opt in ("--output_dir", "--cache_dir=../../reports", "--", "--clean_cache"):
        with pytest.raises(ValueError):
            queue.submit([opt], "", {})


@pytest.mark.skipif(os.name != "posix", reason="needs symlinks")
def test_refuse_linked_root_cache_state_and_jobs(queue, tmp_path, script):
    linked = tmp_path / "linked"
    linked.symlink_to(queue.root, target_is_directory=True)
    with pytest.raises(ValueError):
        JobQueue(linked, script=script)
    terminal = _finish(queue, queue.submit([], "", {}))
    folder = queue.root / terminal["id"]
    cache = folder / ".cache"
    cache.rmdir()
    cache.symlink_to(tmp_path, target_is_directory=True)
    with pytest.raises(KeyError):
        queue.submit([], "", {}, cache_id=terminal["id"])
    status = folder / ".job.json"
    status.rename(folder / "backup")
    status.symlink_to(folder / "backup")
    with pytest.raises(KeyError):
        queue.get(terminal["id"])
    queue.close()
    (queue.root / ("a" * 32)).symlink_to(folder, target_is_directory=True)
    reopened = JobQueue(queue.root, script=script)
    try:
        assert reopened.list() == []
        with pytest.raises(KeyError):
            reopened.get("a" * 32)
    finally:
        reopened.close()


def test_launch_error_does_not_expose_os_path(tmp_path, script):
    q = JobQueue(tmp_path / "jobs", python=str(tmp_path / "private-not-installed"), script=script)
    try:
        result = _finish(q, q.submit([], "private-stdin", {}))
        assert result["status"] == "failed" and result["returncode"] is None
        assert "private" not in json.dumps(result)
    finally:
        q.close()


def test_only_running_get_reads_numeric_progress_from_bounded_tail(queue):
    job = _block(queue)
    folder = queue.root / job["id"]
    log = folder / ".job.log"
    with log.open("a", encoding="utf-8") as stream:
        for line, expected in [
            ("[2/6] 创建模型骨架...", dict(stage="step", current=2, total=6)),
            ("[Sharded L1] 处理 shard 12/30: layers 22-23", dict(stage="shard", current=12, total=30)),
            ("shard 13/30", dict(stage="shard", current=13, total=30)),
            ("  [generate] 0 tokens, 0.00 token-step/s", dict(stage="generation", current=0)),
            ("  [generate] 128 tokens, 1.63 token-step/s", dict(stage="generation", current=128)),
        ]:
            stream.write(line + "\nprivate log message\n")
            stream.flush()
            result = queue.get(job["id"])
            assert result["progress"] == expected and "private" not in json.dumps(result)
        assert "progress" not in queue.list()[0]
        assert "progress" not in json.loads((folder / ".job.json").read_text())
        stream.write("x" * 16384 + "\n[8/6] ignored\nshard 42/10\n")
        stream.flush()
        assert "progress" not in queue.get(job["id"])
    if os.name == "posix":
        other = folder / "other"
        other.write_text("[generate] 200 tokens\n")
        log.unlink()
        log.symlink_to(other)
        assert "progress" not in queue.get(job["id"])
    assert "progress" not in queue.cancel(job["id"])
