"""Gate and test one Rust candidate: rustc + Clippy, then the same inputs as the C++ oracle.

Gate: the port must compile under `-D clippy::correctness` (Clippy's deny-by-default group of
lints for code that is outright wrong). Other warnings in the model's code (Clippy lints and rustc's
own warnings, counted apart) are recorded, not gated.

Differential test: the port runs on the dataset's ten inputs, the feedback pool and the held-out
evaluation pool. Rust is built with overflow checks on, so where C++ has defined behaviour
(the oracle filtered out every input with UB) a Rust overflow panic is a real divergence: the
port should have used wrapping arithmetic, a wider type, or the same type as the source.
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

from .ctypes import decode, same
from .dataset import Case
from .harness import rust_program
from .oracle import Oracle, Pool
from .runner import run_batch
from .toolchain import RUST_FLAGS, build_rust, sha, work_dir

CHECK_VERSION = "4"
MAX_SHOWN = 3


def _code_lines(program: str) -> int:
    return program.split("// ---- diffport harness ----")[0].count("\n") + 1


def gate(case: Case, code: str) -> tuple[str | None, dict]:
    """Build the port with its harness. Returns (binary path or None, gate report)."""
    program = rust_program(case, code)
    key = sha(CHECK_VERSION, program, " ".join(RUST_FLAGS))[:24]
    d = work_dir() / "rust" / key
    report_path = d / "gate.json"
    binary = d / "port"
    if report_path.exists():
        rep = json.loads(report_path.read_text())
        if not rep["built"] or binary.exists():
            return (str(binary) if rep["built"] else None), rep
    d.mkdir(parents=True, exist_ok=True)
    built, diags = build_rust(program, binary)
    limit = _code_lines(program)
    in_code = lambda dg: any(s.get("is_primary") and s.get("line_start", 0) <= limit for s in dg.get("spans", []))
    errors = [dg.get("rendered", dg.get("message", "")) for dg in diags if dg["level"] == "error"
              and not dg.get("message", "").startswith("aborting due to")]
    warnings = [dg for dg in diags if dg["level"] == "warning" and in_code(dg)]
    codes = [(dg.get("code") or {}).get("code") or "" for dg in warnings]
    rep = {"built": built, "errors": errors[:8], "n_errors": len(errors),
           "warning_codes": sorted(set(codes) - {""}), "n_warnings": len(warnings),
           "n_clippy_warnings": sum(c.startswith("clippy::") for c in codes),
           "n_rustc_warnings": sum(not c.startswith("clippy::") for c in codes), "unsafe": "unsafe" in code}
    report_path.write_text(json.dumps(rep))
    return (str(binary) if built else None), rep


def _compare(case: Case, pool: Pool, results) -> list[dict]:
    schema = case.output_schema()
    out = []
    for i, (expected, got) in enumerate(zip(pool.outs, results)):
        if got.status != "ok":
            out.append({"i": i, "kind": got.status, "detail": got.detail[-400:]})
            continue
        try:
            ok = same(decode(schema, expected), decode(schema, got.tokens))
        except (ValueError, IndexError) as e:
            out.append({"i": i, "kind": "bad-output", "detail": str(e)})
            continue
        if not ok:
            out.append({"i": i, "kind": "value", "got": got.tokens[:200]})
    return out


POOLS = ("dataset", "feedback", "eval")


def is_verified(run: dict, pools: tuple[str, ...] = POOLS) -> bool:
    """Every input of every named pool matched the C++ program (and each pool had inputs).

    The study's definition takes all three pools: the dataset's own tests, the feedback inputs and
    the held-out inputs, 140 in all. The held-out pool alone is not enough, because it is deduplicated
    against the dataset tests: an input the dataset already has (the empty string, say) never
    appears in it, so a port that fails only that input would pass the held-out pool.
    """
    return all(run[p]["total"] > 0 and run[p]["pass"] == run[p]["total"] for p in pools)


def evaluate(case: Case, orc: Oracle, code: str, timeout: float = 5.0) -> dict:
    """Gate and differential test. `verified` means: the gate passed and every input of all three pools matched."""
    binary, rep = gate(case, code)
    res = {"gate": rep["built"], "gate_report": rep}
    if not binary:
        return {**res, "verified": False}
    key = sha(CHECK_VERSION, binary, json.dumps([orc.dataset.lines, orc.feedback.lines, orc.eval.lines]))[:24]
    cache = Path(binary).parent / f"run-{key}.json"
    if cache.exists():
        run = json.loads(cache.read_text())
        return {**res, **run, "verified": is_verified(run)}
    pools = (("dataset", orc.dataset), ("feedback", orc.feedback), ("eval", orc.eval))
    lines = [ln for _, p in pools for ln in p.lines]
    with tempfile.TemporaryDirectory():
        outcomes = run_batch(binary, lines, timeout)
    run, pos = {}, 0
    for name, p in pools:
        div = _compare(case, p, outcomes[pos:pos + len(p.lines)])
        pos += len(p.lines)
        run[name] = {"total": len(p.lines), "pass": len(p.lines) - len(div), "divergences": div}
    cache.write_text(json.dumps(run))
    return {**res, **run, "verified": is_verified(run)}
