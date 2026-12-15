"""The source program as oracle: sanitized builds, noise screening and the input pools.

The C++ gold function is built twice with AddressSanitizer and UBSan, at -O0 and at -O2. An input
counts only when both builds finish it without a sanitizer report and agree on the output. Signed
overflow, out-of-bounds access, bad shifts and division by zero make the C++ behaviour undefined,
so there is nothing to be equivalent to; those inputs are discarded and counted, never scored.
Disagreement between -O0 and -O2 flags undefined behaviour the sanitizers missed.

A function is dropped as noisy when its own dataset tests are not all valid by this rule.
"""

from __future__ import annotations

import json
import os
import random
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from .ctypes import decode, encode, same
from .dataset import Case
from .harness import cpp_program
from .inputs import generate, infer
from .runner import Outcome, run_batch
from .toolchain import build_cpp, sha, work_dir

ORACLE_VERSION = "1"


@dataclass
class Pool:
    rows: list[list] = field(default_factory=list)
    lines: list[str] = field(default_factory=list)
    outs: list[list[str]] = field(default_factory=list)  # oracle output tokens per input


@dataclass
class Oracle:
    name: str
    status: str  # ok | dropped
    reason: str = ""
    dataset: Pool = field(default_factory=Pool)
    feedback: Pool = field(default_factory=Pool)
    eval: Pool = field(default_factory=Pool)
    invalid: dict = field(default_factory=dict)  # why generated inputs were discarded

    def to_json(self) -> dict:
        return {"name": self.name, "status": self.status, "reason": self.reason, "invalid": self.invalid,
                **{k: vars(getattr(self, k)) for k in ("dataset", "feedback", "eval")}}

    @classmethod
    def from_json(cls, d: dict) -> Oracle:
        return cls(d["name"], d["status"], d["reason"], *(Pool(**d[k]) for k in ("dataset", "feedback", "eval")),
                   d.get("invalid", {}))


def line_of(case: Case, row: list) -> str:
    return " ".join(tok for (_, t), v in zip(case.params, row) for tok in encode(t, v))


def _classify(o: Outcome) -> str:
    if o.status == "timeout":
        return "timeout"
    text = o.detail
    if "runtime error:" in text:
        msg = text.split("runtime error:", 1)[1].strip().split("\n")[0]
        for key in ("signed integer overflow", "shift", "division by zero", "out of bounds", "negation",
                    "is outside the range of representable values", "load of", "null pointer"):
            if key in msg:
                return f"ub: {key}"
        return "ub: other"
    if "AddressSanitizer" in text:
        for key in ("stack-overflow", "heap-buffer-overflow", "stack-buffer-overflow", "SEGV", "allocation-size",
                    "out of memory", "requested allocation size"):
            if key in text:
                return f"asan: {key}"
        return "asan: other"
    return "crash"


class Builds:
    """The two sanitized builds of one case's C++ program."""

    def __init__(self, case: Case, timeout: float):
        self.case, self.timeout = case, timeout
        d = work_dir() / "oracle-bin" / sha(cpp_program(case))[:16]
        d.mkdir(parents=True, exist_ok=True)
        self.bins = {}
        for opt in ("-O0", "-O2"):
            out = d / f"gold{opt}"
            if not out.exists():
                ok, err = build_cpp(cpp_program(case), out, opt)
                if not ok:
                    raise RuntimeError(f"C++ build failed ({opt}): {err[:300]}")
            self.bins[opt] = str(out)

    def run(self, lines: list[str], retry_factor: float = 2.0) -> list[tuple[str, list[str]]]:
        """(verdict, tokens) per line; verdict is 'ok' or the reason the input is invalid."""
        if not lines:
            return []
        a = run_batch(self.bins["-O0"], lines, self.timeout, retry_factor)
        b = run_batch(self.bins["-O2"], lines, self.timeout, retry_factor)
        schema = self.case.output_schema()
        res = []
        for x, y in zip(a, b):
            if x.status != "ok" or y.status != "ok":
                res.append((_classify(x if x.status != "ok" else y), []))
                continue
            try:
                agree = same(decode(schema, x.tokens), decode(schema, y.tokens))
            except (ValueError, IndexError):
                agree = False
            res.append(("ok", x.tokens) if agree else ("unstable: -O0 and -O2 disagree", []))
        return res


def prepare(case: Case, k_eval: int = 100, k_feedback: int = 30, timeout: float = 5.0,
            max_tries: int = 6, max_timeouts: int = 8) -> Oracle:
    """Screen a case and build its disjoint feedback and evaluation pools. Cached on disk."""
    key = sha(ORACLE_VERSION, json.dumps(case.to_json(), sort_keys=True), str(k_eval), str(k_feedback))[:20]
    cache = work_dir() / "oracle" / f"{case.name}-{key}.json"
    if cache.exists():
        try:
            return Oracle.from_json(json.loads(cache.read_text()))
        except (json.JSONDecodeError, KeyError):
            pass  # written by a concurrent run that had not finished: recompute
    orc = _prepare(case, k_eval, k_feedback, timeout, max_tries, max_timeouts)
    cache.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(orc.to_json()))
    tmp.replace(cache)
    return orc


def _prepare(case, k_eval, k_feedback, timeout, max_tries, max_timeouts) -> Oracle:
    orc = Oracle(case.name, "ok")
    try:
        builds = Builds(case, timeout)
    except RuntimeError as e:
        return Oracle(case.name, "dropped", f"gold program does not build: {e}"[:300])
    lines = [line_of(case, row) for row in case.tests]
    verdicts = builds.run(lines, retry_factor=6.0)
    bad = Counter(v for v, _ in verdicts if v != "ok")
    if bad:
        reason = ", ".join(f"{k} ({n})" for k, n in bad.most_common())
        return Oracle(case.name, "dropped", f"dataset tests invalid on the gold program: {reason}")
    orc.dataset = Pool(case.tests, lines, [t for _, t in verdicts])
    seen = set(lines)
    invalid: Counter = Counter()
    domain = infer(case)
    for pool_name, k in (("feedback", k_feedback), ("eval", k_eval)):
        rng = random.Random(f"{case.name}:{pool_name}")
        pool = Pool()
        widen = 1
        for _ in range(max_tries):
            need = k - len(pool.lines)
            if need <= 0 or invalid["timeout"] >= max_timeouts:
                break
            rows = []
            for row in generate(case, need * 2, rng, domain, widen):
                ln = line_of(case, row)
                if ln not in seen:
                    seen.add(ln)
                    rows.append(row)
            if len(rows) < need:  # the domain is nearly exhausted: widen it
                widen *= 4
            for row, (verdict, toks) in zip(rows, builds.run([line_of(case, r) for r in rows])):
                if verdict != "ok":
                    invalid[verdict] += 1
                elif len(pool.lines) < k:
                    pool.rows.append(row)
                    pool.lines.append(line_of(case, row))
                    pool.outs.append(toks)
        setattr(orc, pool_name, pool)
    orc.invalid = dict(invalid)
    if len(orc.eval.lines) < k_eval or len(orc.feedback.lines) < k_feedback:
        orc.status = "dropped"
        orc.reason = (f"too few valid random inputs (eval {len(orc.eval.lines)}/{k_eval}, "
                      f"feedback {len(orc.feedback.lines)}/{k_feedback})")
    return orc


def load(path: Path) -> Oracle:
    return Oracle.from_json(json.loads(path.read_text()))
