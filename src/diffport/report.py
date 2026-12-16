"""Summaries of a study: per-arm rates with Wilson intervals, paired arm comparisons."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from .stats import mcnemar_exact, paired_bootstrap, wilson

COMPARISONS = (("oneshot", "context"), ("context", "compile_repair"), ("compile_repair", "difftest_repair"),
               ("oneshot", "difftest_repair"))


def load(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]


def summarize(rows: list[dict]) -> dict:
    """Only cases with a result for every arm count, so every comparison is paired."""
    by_case: dict[str, dict[str, dict]] = {}
    for r in rows:
        by_case.setdefault(r["case"], {})[r["arm"]] = r
    arms = sorted({r["arm"] for r in rows}, key=lambda a: ("oneshot", "context", "compile_repair", "difftest_repair").index(a))
    complete = {c: d for c, d in by_case.items() if all(a in d and "error" not in d[a] for a in arms)}
    errored = sorted(c for c in by_case if c not in complete)
    names = sorted(complete)
    n = len(names)
    out = {"n_functions": n, "errored_cases": errored, "arms": {}, "comparisons": []}
    for a in arms:
        rs = [complete[c][a] for c in names]
        k = sum(r["verified"] for r in rs)
        ds_pass = [r for r in rs if r["gate"] and r["dataset_pass"] == r["dataset_total"]]
        hidden = [r for r in ds_pass if r["eval_pass"] < r["eval_total"]]
        kinds = Counter()
        for r in rs:
            if r["gate"] and not r["verified"]:
                kinds[max(r["eval_divergence_kinds"], key=r["eval_divergence_kinds"].get)] += 1
        out["arms"][a] = {
            "verified": k, "verified_rate": k / n if n else 0, "verified_ci": wilson(k, n),
            "gate_pass": sum(r["gate"] for r in rs), "dataset_all_pass": len(ds_pass),
            "dataset_pass_but_diverges": len(hidden),
            "dataset_pass_but_diverges_ci": wilson(len(hidden), len(ds_pass)),
            "llm_calls": sum(r["llm_calls"] for r in rs), "repaired_turns": sum(r["turns"] for r in rs),
            "clippy_warnings": sum(r["n_warnings"] for r in rs), "unsafe": sum(r["unsafe"] for r in rs),
            "main_divergence_kind": dict(kinds),
            "verified_but_fails_dataset_tests": sum(1 for r in rs if r["verified"] and r["dataset_pass"] < r["dataset_total"]),
            "unchanged_repair_turns": sum(r.get("unchanged_turns", 0) for r in rs),
        }
    for a, b in COMPARISONS:
        if a not in out["arms"] or b not in out["arms"]:
            continue
        xa = [float(complete[c][a]["verified"]) for c in names]
        xb = [float(complete[c][b]["verified"]) for c in names]
        gained = sum(1 for x, y in zip(xa, xb) if y > x)
        lost = sum(1 for x, y in zip(xa, xb) if x > y)
        mean, lo, hi = paired_bootstrap(xa, xb)
        out["comparisons"].append({"from": a, "to": b, "diff": mean, "ci": [lo, hi], "gained": gained, "lost": lost,
                                   "mcnemar_p": mcnemar_exact(gained, lost)})
    return out


def pct(x: float) -> str:
    return f"{100 * x:.1f}%"


def markdown(s: dict, k_eval: int) -> str:
    n = s["n_functions"]
    lines = [f"Functions: {n}. Verified = compiles under the gate and matches C++ on all {k_eval} held-out inputs.", "",
             "| Arm | Verified | 95% CI | Compiles | Passes the 10 dataset tests | ...of which diverge on held-out inputs "
             "| LLM calls |",
             "|---|---|---|---|---|---|---|"]
    for a, r in s["arms"].items():
        lo, hi = r["verified_ci"]
        h = r["dataset_pass_but_diverges"]
        d = r["dataset_all_pass"]
        lines.append(f"| {a} | {r['verified']}/{n} ({pct(r['verified_rate'])}) | {pct(lo)}-{pct(hi)} | "
                     f"{r['gate_pass']}/{n} | {d}/{n} | {h}/{d} ({pct(h / d) if d else '-'}) | {r['llm_calls']} |")
    lines += ["", "| Comparison | Difference in verified share | Paired bootstrap 95% CI | Gained | Lost | Exact McNemar p |",
              "|---|---|---|---|---|---|"]
    for c in s["comparisons"]:
        lines.append(f"| {c['from']} -> {c['to']} | {100 * c['diff']:+.1f} pts | {100 * c['ci'][0]:+.1f} to "
                     f"{100 * c['ci'][1]:+.1f} | {c['gained']} | {c['lost']} | {c['mcnemar_p']:.3g} |")
    return "\n".join(lines) + "\n"
