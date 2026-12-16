"""Run a harness binary on many inputs, surviving crashes and hangs on individual inputs."""

from __future__ import annotations

import os
import queue
import subprocess
import sys
import threading
import time
from dataclasses import dataclass

MARK = "#dp#"


@dataclass
class Outcome:
    status: str  # ok | panic | crash | timeout
    tokens: list[str]
    detail: str = ""  # stderr excerpt for a crash or panic


def _limits():  # pragma: no cover - runs in the child
    import resource
    resource.setrlimit(resource.RLIMIT_CPU, (120, 120))
    if sys.platform.startswith("linux") and os.environ.get("DIFFPORT_RLIMIT_AS"):
        cap = int(os.environ["DIFFPORT_RLIMIT_AS"])
        resource.setrlimit(resource.RLIMIT_AS, (cap, cap))


def run_batch(binary: str, lines: list[str], timeout: float = 5.0, retry_factor: float = 6.0,
              max_retries: int = 3) -> list[Outcome]:
    """One Outcome per input line. A crash or a hang marks that input and restarts after it.

    `timeout` bounds the wait for each single output line, not the whole batch. An input that
    timed out is run once more alone with `retry_factor` times the limit before it counts as a hang
    (for the first `max_retries` such inputs; more hangs than that are taken at their word).
    """
    results: list[Outcome] = []
    while len(results) < len(lines):
        start = len(results)
        results.extend(_run_from(binary, lines[start:], timeout))
    hangs = [i for i, o in enumerate(results) if o.status == "timeout"]
    for i in hangs[:max_retries]:  # a busy machine can stall a run: give a hang one long retry
        results[i] = _run_from(binary, [lines[i]], timeout * retry_factor)[0]
    return results


def _run_from(binary: str, lines: list[str], timeout: float) -> list[Outcome]:
    env = {"PATH": os.environ.get("PATH", ""), "ASAN_OPTIONS": "detect_leaks=0:abort_on_error=0",
           "UBSAN_OPTIONS": "print_stacktrace=0", "RUST_BACKTRACE": "0"}
    proc = subprocess.Popen([binary], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            env=env, text=True, preexec_fn=_limits, cwd=os.path.dirname(binary) or ".")
    out_q: queue.Queue = queue.Queue()
    err_chunks: list[str] = []

    def pump_out():
        for line in proc.stdout:
            out_q.put(line)
        out_q.put(None)

    def pump_err():
        err_chunks.append(proc.stderr.read())

    def feed():
        try:
            proc.stdin.write("".join(x + "\n" for x in lines))
            proc.stdin.close()
        except (BrokenPipeError, OSError):
            pass

    threads = [threading.Thread(target=f, daemon=True) for f in (pump_out, pump_err, feed)]
    for t in threads:
        t.start()
    got: list[Outcome] = []
    status = None
    while len(got) < len(lines):
        try:
            line = out_q.get(timeout=timeout)
        except queue.Empty:
            status = "timeout"
            break
        if line is None:
            status = "crash"
            break
        if MARK not in line:
            continue  # the function's own printing
        line = line[line.rindex(MARK) + len(MARK):].strip()
        if line.startswith("panic"):
            got.append(Outcome("panic", [], line[5:].strip()))
        elif line.startswith("ok"):
            got.append(Outcome("ok", line.split()[1:]))
        else:
            status = "crash"
            break
    if status is None:
        proc.stdin and _close(proc)
        _reap(proc)
        return got
    proc.kill()
    _reap(proc)
    for t in threads[:2]:
        t.join(timeout=2)
    err = "".join(err_chunks)
    detail = err if len(err) <= 2000 else err[:1200] + "\n...\n" + err[-700:]  # sanitizer headers come first
    if status == "crash" and proc.returncode == 0 and len(got) < len(lines):
        status, detail = "crash", detail or "exited early"
    got.append(Outcome(status, [], detail))
    return got


def _close(proc):
    try:
        proc.stdin.close()
    except OSError:
        pass


def _reap(proc, wait: float = 5.0):
    deadline = time.time() + wait
    while proc.poll() is None and time.time() < deadline:
        time.sleep(0.01)
    if proc.poll() is None:
        proc.kill()
        proc.wait()
