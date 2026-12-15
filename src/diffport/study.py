"""The ablation: four arms per function, each a cumulative step.

- oneshot: one request with the C++ source and the required Rust signature.
- context: the same request plus static facts from clang's AST (see context.py).
- compile_repair: starts from the context port; up to 3 more turns that show the rustc/Clippy errors.
- difftest_repair: starts from the context port; up to 3 more turns that show compiler errors or,
  once it compiles, up to three inputs from the feedback pool where it disagrees with C++.

Every arm is scored on the same held-out evaluation pool, which repair never sees, and on the
dataset's own ten tests. compile_repair and difftest_repair get the same turn budget, so their
difference is what the counterexamples add.
"""

from __future__ import annotations

import hashlib
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from .check import evaluate
from .context import context_for
from .dataset import Case
from .llm import LLM, QuotaExhausted
from .oracle import Oracle
from .translate import SYSTEM, compile_feedback, counterexample_feedback, extract_code, prompt

ARMS = ("oneshot", "context", "compile_repair", "difftest_repair")


def _record(case: Case, arm: str, code: str, ev: dict, turns: int, calls: int) -> dict:
    kinds: dict[str, int] = {}
    for dv in ev.get("eval", {}).get("divergences", []):
        kinds[dv["kind"]] = kinds.get(dv["kind"], 0) + 1
    g = ev["gate_report"]
    ds, evl, fb = (ev.get(k, {"pass": 0, "total": 0}) for k in ("dataset", "eval", "feedback"))
    return {"case": case.name, "arm": arm, "turns": turns, "llm_calls": calls, "gate": ev["gate"],
            "n_errors": g["n_errors"], "n_warnings": g["n_warnings"], "clippy_warnings": g["clippy_warnings"],
            "unsafe": g["unsafe"], "dataset_pass": ds["pass"], "dataset_total": ds["total"],
            "feedback_pass": fb["pass"], "feedback_total": fb["total"], "eval_pass": evl["pass"],
            "eval_total": evl["total"], "eval_divergence_kinds": kinds, "verified": ev["verified"],
            "code_sha": hashlib.sha256(code.encode()).hexdigest()[:16], "code": code}


def _repair(case: Case, orc: Oracle, llm: LLM, messages: list[dict], reply: str, code: str, ev: dict,
            use_tests: bool, max_turns: int) -> tuple[str, dict, int, int]:
    msgs = list(messages)
    turns = unchanged = 0
    while turns < max_turns:
        if not ev["gate"]:
            fb = compile_feedback(ev["gate_report"])
        elif use_tests and ev["feedback"]["pass"] < ev["feedback"]["total"]:
            fb = counterexample_feedback(case, orc.feedback, ev["feedback"]["divergences"])
        else:
            break
        msgs += [{"role": "assistant", "content": reply}, {"role": "user", "content": fb}]
        reply = llm.chat(msgs)
        new = extract_code(reply)
        unchanged += new.strip() == code.strip()
        code = new
        ev = evaluate(case, orc, code)
        turns += 1
    return code, ev, turns, unchanged


def run_case(case: Case, orc: Oracle, llm: LLM, max_turns: int = 3) -> list[dict]:
    rows = []
    base = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt(case)}]
    reply = llm.chat(base)
    code = extract_code(reply)
    rows.append(_record(case, "oneshot", code, evaluate(case, orc, code), 0, 1))

    ctx = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt(case, context_for(case.source))}]
    reply_c = llm.chat(ctx)
    code_c = extract_code(reply_c)
    ev_c = evaluate(case, orc, code_c)
    rows.append(_record(case, "context", code_c, ev_c, 0, 1))

    for arm, use_tests in (("compile_repair", False), ("difftest_repair", True)):
        code, ev, turns, unchanged = _repair(case, orc, llm, ctx, reply_c, code_c, ev_c, use_tests, max_turns)
        rows.append({**_record(case, arm, code, ev, turns, 1 + turns), "unchanged_turns": unchanged})
    return rows


def run_study(pairs: list[tuple[Case, Oracle]], llm: LLM, out: Path, workers: int = 3, max_turns: int = 3,
              log=print) -> dict:
    """Run every case; write one JSON line per (case, arm). Stops cleanly when the quota runs out."""
    out.parent.mkdir(parents=True, exist_ok=True)
    results: dict[str, list[dict]] = {}
    stopped = None
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(run_case, c, o, llm, max_turns): c.name for c, o in pairs}
        for f in as_completed(futs):
            name = futs[f]
            try:
                results[name] = f.result()
                v = " ".join(f"{r['arm']}={'Y' if r['verified'] else 'n'}" for r in results[name])
                log(f"[{len(results)}/{len(pairs)}] {name}: {v}")
            except QuotaExhausted as e:
                stopped = str(e)[:300]
                log(f"quota exhausted at {name}; cancelling the rest")
                for g in futs:
                    g.cancel()
            except Exception as e:  # noqa: BLE001 - one bad case must not end the study
                log(f"[error] {name}: {type(e).__name__}: {str(e)[:300]}")
                results[name] = [{"case": name, "arm": a, "error": f"{type(e).__name__}: {str(e)[:300]}"} for a in ARMS]
    order = [c.name for c, _ in pairs]
    with out.open("w") as fh:
        for name in order:
            for r in results.get(name, []):
                fh.write(json.dumps(r) + "\n")
    return {"completed": sum(1 for n in order if n in results), "planned": len(order), "stopped": stopped}
