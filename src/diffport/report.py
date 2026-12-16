"""Summaries of a study: per-arm rates with Wilson intervals, paired arm comparisons, sensitivity checks."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from .stats import holm, mcnemar_exact, newcombe_paired, wilson

ARM_ORDER = ("oneshot", "clang_facts", "context", "compile_repair", "difftest_repair")
# The ladder's steps: one family of tests, Holm-adjusted together.
STEPS = (("oneshot", "context"), ("context", "compile_repair"), ("compile_repair", "difftest_repair"))
# Reported unadjusted: the whole ladder, and the side arm that drops the hand-written library notes.
OTHER = (("oneshot", "difftest_repair"), ("oneshot", "clang_facts"), ("clang_facts", "context"))
ALL_POOLS = ("dataset", "feedback", "eval")
# Alternative definitions of "verified", for the sensitivity table. The study's own is ALL_POOLS.
DEFINITIONS = {"held-out inputs only (100)": ("eval",), "dataset tests and held-out inputs (110)": ("dataset", "eval"),
               "all three pools (140, the study's definition)": ALL_POOLS}


def load(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]


def passes(r: dict, pools: tuple[str, ...] = ALL_POOLS) -> bool:
    """The port built and matched C++ on every input of the named pools."""
    return bool(r["gate"]) and all(r[f"{p}_total"] > 0 and r[f"{p}_pass"] == r[f"{p}_total"] for p in pools)


def _complete(rows: list[dict]) -> tuple[dict, list[str], list[str]]:
    by_case: dict[str, dict[str, dict]] = {}
    for r in rows:
        by_case.setdefault(r["case"], {})[r["arm"]] = r
    arms = sorted({r["arm"] for r in rows}, key=ARM_ORDER.index)
    complete = {c: d for c, d in by_case.items() if all(a in d and "error" not in d[a] for a in arms)}
    return complete, arms, sorted(c for c in by_case if c not in complete)


def compare(complete: dict, names: list[str], a: str, b: str, pools: tuple[str, ...] = ALL_POOLS) -> dict:
    xa = [passes(complete[c][a], pools) for c in names]
    xb = [passes(complete[c][b], pools) for c in names]
    gained = sum(1 for x, y in zip(xa, xb) if y and not x)
    lost = sum(1 for x, y in zip(xa, xb) if x and not y)
    both = sum(1 for x, y in zip(xa, xb) if x and y)
    diff, lo, hi = newcombe_paired(gained, lost, both, len(names) - gained - lost - both)
    return {"from": a, "to": b, "diff": diff, "ci": [lo, hi], "gained": gained, "lost": lost,
            "mcnemar_p": mcnemar_exact(gained, lost),
            "gained_cases": [c for c, x, y in zip(names, xa, xb) if y and not x],
            "lost_cases": [c for c, x, y in zip(names, xa, xb) if x and not y]}


def _repair_outcomes(complete: dict, names: list[str], arm: str) -> dict:
    """What a repair arm did with the context ports it could act on."""
    ctx = {c: complete[c]["context"] for c in names}
    fin = {c: complete[c][arm] for c in names}
    broken = [c for c in names if not ctx[c]["gate"]]
    diverging = [c for c in names if ctx[c]["gate"] and ctx[c]["feedback_pass"] < ctx[c]["feedback_total"]]
    worse = [c for c in names if (ctx[c]["gate"] and not fin[c]["gate"])
             or (fin[c]["gate"] and ctx[c]["gate"] and fin[c]["feedback_pass"] < ctx[c]["feedback_pass"])]
    return {
        "context_ports_not_building": len(broken),
        "of_those_now_build": sum(fin[c]["gate"] for c in broken),
        "of_those_verified": sum(passes(fin[c]) for c in broken),
        "context_ports_building_but_diverging_on_feedback": len(diverging),
        "of_those_verified_after": sum(passes(fin[c]) for c in diverging),
        "of_those_still_diverging_on_feedback": sum(fin[c]["gate"] and fin[c]["feedback_pass"] < fin[c]["feedback_total"]
                                                    for c in diverging),
        "of_those_stopped_building": sum(not fin[c]["gate"] for c in diverging),
        "of_those_turns": sum(fin[c]["turns"] for c in diverging),
        "of_those_unchanged_turns": sum(fin[c].get("unchanged_turns", 0) for c in diverging),
        # The arm keeps the last port of the conversation, not the best one seen.
        "final_port_worse_than_context_port": len(worse), "worse_cases": worse,
    }


def summarize(rows: list[dict]) -> dict:
    """Only cases with a result for every arm count, so every comparison is paired."""
    complete, arms, errored = _complete(rows)
    names = sorted(complete)
    n = len(names)
    out = {"n_functions": n, "errored_cases": errored, "verified_means": "built, and matched C++ on all inputs of "
           "the dataset, feedback and held-out pools", "arms": {}, "comparisons": [], "other_comparisons": [],
           "repair": {}, "sensitivity": []}
    for a in arms:
        rs = [complete[c][a] for c in names]
        built = [r for r in rs if r["gate"]]
        k = sum(passes(r) for r in rs)
        ds_pass = [r for r in built if r["dataset_pass"] == r["dataset_total"]]
        hidden = [r for r in ds_pass if r["eval_pass"] < r["eval_total"]]
        kinds = Counter()
        for r in built:
            if not passes(r) and r["eval_divergence_kinds"]:
                kinds[max(r["eval_divergence_kinds"], key=r["eval_divergence_kinds"].get)] += 1
        out["arms"][a] = {
            "verified": k, "verified_rate": k / n if n else 0, "verified_ci": wilson(k, n),
            "gate_pass": len(built), "dataset_all_pass": len(ds_pass),
            "dataset_pass_but_diverges_on_held_out": len(hidden),
            "dataset_pass_but_diverges_on_held_out_ci": wilson(len(hidden), len(ds_pass)),
            "held_out_pass_but_fails_dataset_tests": sorted(r["case"] for r in built
                                                            if passes(r, ("eval",)) and not passes(r, ("dataset",))),
            "llm_calls": sum(r["llm_calls"] for r in rs), "repair_turns": sum(r["turns"] for r in rs),
            "unchanged_repair_turns": sum(r.get("unchanged_turns", 0) for r in rs),
            # Warnings in the model's code (not the harness), counted over the ports that built.
            "warnings_in_built_ports": {"ports": len(built), "clippy": sum(r.get("n_clippy_warnings", 0) for r in built),
                                        "rustc": sum(r.get("n_rustc_warnings", 0) for r in built)},
            "unsafe": sum(r["unsafe"] for r in rs),
            "main_held_out_divergence_kind": dict(kinds),
        }
    steps = [compare(complete, names, a, b) for a, b in STEPS if a in arms and b in arms]
    for c, p in zip(steps, holm([c["mcnemar_p"] for c in steps])):
        c["holm_p"] = p
    out["comparisons"] = steps
    out["other_comparisons"] = [compare(complete, names, a, b) for a, b in OTHER if a in arms and b in arms]
    if "context" in arms:
        out["repair"] = {a: _repair_outcomes(complete, names, a) for a in ("compile_repair", "difftest_repair") if a in arms}
    if "oneshot" in arms and "difftest_repair" in arms:
        for label, pools in DEFINITIONS.items():
            c = compare(complete, names, "oneshot", "difftest_repair", pools)
            out["sensitivity"].append({"verified_on": label, "pools": list(pools),
                                       "verified": {a: sum(passes(complete[x][a], pools) for x in names) for a in arms},
                                       "oneshot_to_difftest_repair": {k: c[k] for k in ("diff", "ci", "gained", "lost",
                                                                                        "mcnemar_p")}})
    return out


def pct(x: float) -> str:
    return f"{100 * x:.1f}%"


def _cmp_line(c: dict, holm_p: bool) -> str:
    tail = f" | {c['holm_p']:.2g} |" if holm_p else " |"
    return (f"| {c['from']} -> {c['to']} | {100 * c['diff']:+.1f} pts | {100 * c['ci'][0]:+.1f} to {100 * c['ci'][1]:+.1f} | "
            f"{c['gained']} | {c['lost']} | {c['mcnemar_p']:.2g}" + tail)


def markdown(s: dict, k_eval: int) -> str:
    n = s["n_functions"]
    lines = [f"Functions: {n}. Verified = builds under the gate and matches C++ on every input of all three pools "
             f"(the dataset's tests, the feedback inputs and the {k_eval} held-out inputs).", "",
             "| Arm | Verified | 95% CI | Compiles | Passes the dataset tests | ...of which diverge on held-out inputs "
             "| LLM calls |",
             "|---|---|---|---|---|---|---|"]
    for a, r in s["arms"].items():
        lo, hi = r["verified_ci"]
        h = r["dataset_pass_but_diverges_on_held_out"]
        d = r["dataset_all_pass"]
        lines.append(f"| {a} | {r['verified']}/{n} ({pct(r['verified_rate'])}) | {pct(lo)}-{pct(hi)} | "
                     f"{r['gate_pass']}/{n} | {d}/{n} | {h}/{d} ({pct(h / d) if d else '-'}) | {r['llm_calls']} |")
    head = "| Comparison | Difference in verified share | Newcombe paired 95% CI | Gained | Lost | Exact McNemar p |"
    lines += ["", "Steps of the ladder (Holm-adjusted across these three):", "", head + " Holm p |", "|---|---|---|---|---|---|---|"]
    lines += [_cmp_line(c, True) for c in s["comparisons"]]
    if s["other_comparisons"]:
        lines += ["", "Other comparisons (unadjusted):", "", head, "|---|---|---|---|---|---|"]
        lines += [_cmp_line(c, False) for c in s["other_comparisons"]]
    if s["sensitivity"]:
        arms = list(s["arms"])
        lines += ["", "Sensitivity to the definition of verified:", "",
                  "| Verified on | " + " | ".join(arms) + " | oneshot -> difftest_repair (95% CI) |",
                  "|---|" + "---|" * (len(arms) + 1)]
        for v in s["sensitivity"]:
            c = v["oneshot_to_difftest_repair"]
            lines.append(f"| {v['verified_on']} | " + " | ".join(str(v["verified"][a]) for a in arms) +
                         f" | {100 * c['diff']:+.1f} pts ({100 * c['ci'][0]:+.1f} to {100 * c['ci'][1]:+.1f}) |")
    return "\n".join(lines) + "\n"
