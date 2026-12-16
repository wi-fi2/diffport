"""Command line: fetch, select, verify, study, report."""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import random
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from . import dataset, oracle
from .check import evaluate
from .context import context_for
from .ctypes import Unsupported
from .llm import LLM

DEFAULT_DATA = Path.home() / ".cache" / "diffport" / "codegen"


def _cpp_dir(args) -> Path:
    return Path(args.data) / dataset.CPP_DIR


def _load(path: Path) -> dataset.Case:
    return dataset.load_case(path)


def cmd_fetch(args) -> int:
    print(dataset.fetch(Path(args.data)))
    return 0


def same_source(paths: list[Path]) -> dict[str, str]:
    """For each file whose f_gold also appears in another file: the other names, space-separated."""
    groups: dict[str, list[str]] = {}
    for p in paths:
        try:
            gold, _ = dataset.split_file(p.read_text())
        except Unsupported:
            continue
        groups.setdefault(dataset.source_key(gold), []).append(p.stem)
    return {n: " ".join(x for x in g if x != n) for g in groups.values() if len(g) > 1 for n in g}


def _screen(path: Path, k_eval: int, k_fb: int) -> dict:
    row = {"name": path.stem, "status": "", "reason": "", "eval_valid": 0, "invalid": "", "same_source_as": ""}
    try:
        case = _load(path)
    except (Unsupported, RuntimeError) as e:
        return {**row, "status": "unsupported", "reason": str(e)[:200]}
    orc = oracle.prepare(case, k_eval, k_fb)
    return {**row, "status": "eligible" if orc.status == "ok" else "dropped", "reason": orc.reason,
            "eval_valid": len(orc.eval.lines), "invalid": json.dumps(orc.invalid, sort_keys=True)}


def cmd_select(args) -> int:
    files = sorted(_cpp_dir(args).glob("*.cpp"))
    if args.limit:
        files = files[:args.limit]
    rows = []
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        for i, r in enumerate(ex.map(lambda p: _screen(p, args.k_eval, args.k_feedback), files), 1):
            rows.append(r)
            print(f"[{i}/{len(files)}] {r['name']}: {r['status']} {r['reason'][:100]}", flush=True)
    dups = same_source(files)
    for r in rows:
        r["same_source_as"] = dups.get(r["name"], "")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(sorted(rows, key=lambda r: r["name"]))
    counts = {s: sum(r["status"] == s for r in rows) for s in ("eligible", "dropped", "unsupported")}
    print(json.dumps(counts))
    return 0


def _parse_model(spec: str, offline: bool, args) -> LLM:
    provider, _, model = spec.partition(":")
    extra = json.loads(args.extra) if getattr(args, "extra", None) else None
    return LLM(provider, model, offline=offline, min_interval=args.min_interval, extra=extra,
               max_tokens=args.max_tokens, cache_dir=Path(args.cache))


def _pairs(args):
    """The functions to study, with their oracles, yielded as they become ready.

    With --pools, exactly the committed set. Otherwise all dataset files in a seeded random order,
    keeping the first --n that the oracle accepts and whose f_gold differs from every one kept before.
    Every file is equally likely to come early, so a function that several files share is slightly
    more likely to be drawn than one that appears once.
    """
    if args.pools:
        with gzip.open(args.pools, "rt") as fh:
            items = [json.loads(x) for x in fh]
        items = items[:args.limit] if args.limit else items
        yield from ((dataset.Case.from_json(d["case"]), oracle.Oracle.from_json(d["oracle"])) for d in items)
        return
    if args.cases:
        names = [c for c in args.cases.split(",") if c]
    else:
        names = sorted(p.stem for p in _cpp_dir(args).glob("*.cpp"))
        random.Random(args.seed).shuffle(names)
    want = args.limit or args.n or len(names)

    def screen(name):
        try:
            case = _load(_cpp_dir(args) / f"{name}.cpp")
        except (Unsupported, RuntimeError):
            return None
        orc = oracle.prepare(case, args.k_eval, args.k_feedback)
        if orc.status != "ok":
            return None
        case.context = context_for(case.source)
        return case, orc

    found, kept = 0, set()
    step = 2 * args.prep_workers
    with ThreadPoolExecutor(max_workers=args.prep_workers) as ex:
        for i in range(0, len(names), step):  # in order, a few at a time, until enough are eligible
            for p in ex.map(screen, names[i:i + step]):
                if p and found < want and dataset.source_key(p[0].source) not in kept:
                    kept.add(dataset.source_key(p[0].source))
                    found += 1
                    yield p
            if found >= want:
                return


def _versions() -> dict:
    import subprocess

    from .toolchain import DIAGNOSTIC_WIDTH, cxx, find_clippy, work_dir
    run = lambda *a: subprocess.run(a, capture_output=True, text=True, stdin=subprocess.DEVNULL,
                                    cwd=work_dir()).stdout.strip().splitlines()[0]
    return {"cxx": run(cxx(), "--version"), "clippy": run(find_clippy(), "--version"),
            "rustc": run(find_clippy(), "--rustc", "--version"), "diagnostic_width": DIAGNOSTIC_WIDTH}


def cmd_study(args) -> int:
    from .report import load, markdown, summarize
    from .study import run_study
    from .toolchain import ToolchainError, require_rust_version
    if not args.any_rustc:
        try:
            require_rust_version()
        except ToolchainError as e:
            print(f"error: {e}", file=sys.stderr)
            return 2
    llm = _parse_model(args.model, args.offline, args)
    out = Path(args.out or f"results/{llm.slug}/runs.jsonl")
    out.parent.mkdir(parents=True, exist_ok=True)
    used = []

    def keep(gen):
        for pair in gen:
            used.append(pair)
            yield pair

    info = run_study(keep(_pairs(args)), llm, out, workers=args.workers, max_turns=args.max_turns)
    if not args.pools:
        with gzip.open(out.parent / "pools.jsonl.gz", "wt") as fh:
            for case, orc in used:
                fh.write(json.dumps({"case": case.to_json(), "oracle": orc.to_json()}) + "\n")
    info.update({"toolchain": _versions(), "model": args.model, "model_server": llm.server_info(), "k_eval": args.k_eval,
                 "k_feedback": args.k_feedback, "seed": args.seed, "n_requested": args.n,
                 # Distinct requests (each one cached response) versus requests sent to the model in this run.
                 "distinct_requests": len(llm.used), "requests_sent": llm.calls, "extra": llm.extra,
                 "max_tokens": llm.max_tokens, "temperature": llm.temperature})
    if args.prune_cache and not info["stopped"]:
        stale = [p for p in (llm.cache_dir / llm.slug).glob("*.json") if p not in llm.used]
        for p in stale:
            p.unlink()
        info["pruned_cache_entries"] = len(stale)
    summary = summarize(load(out))
    (out.parent / "summary.json").write_text(json.dumps({"run": info, **summary}, indent=1))
    (out.parent / "summary.md").write_text(markdown(summary, args.k_eval))
    print(markdown(summary, args.k_eval))
    print(json.dumps(info))
    if info["completed"] < info["planned"] or info["stopped"]:
        print(f"error: {info['planned'] - info['completed']} of {info['planned']} functions did not complete", file=sys.stderr)
        return 1
    return 0


def cmd_report(args) -> int:
    from .report import load, markdown, summarize
    s = summarize(load(Path(args.runs)))
    print(json.dumps(s, indent=1) if args.json else markdown(s, args.k_eval))
    return 0


COMPARED = ("gate", "verified", "dataset_pass", "feedback_pass", "eval_pass", "turns", "llm_calls", "code_sha")


def compare_runs(replayed: list[dict], reference: list[dict], limit: int = 0) -> tuple[list[str], int]:
    """Every difference between a replay and the committed run, as messages (none when identical),
    and the number of (case, arm) rows expected.

    The replay must hold exactly the (case, arm) rows of the committed run (of its first `limit`
    cases, in committed order, when `limit` is set): a missing, duplicate or unexpected row, or a
    row that records an error, is a failure, as is any difference in the compared fields.
    """
    key = lambda r: (r.get("case"), r.get("arm"))
    problems = []
    cases = list(dict.fromkeys(r["case"] for r in reference))
    if limit:
        cases = cases[:limit]
    wanted = set(cases)
    ref: dict = {}
    for r in reference:
        if r["case"] in wanted:
            if key(r) in ref:
                problems.append(f"{r['case']} {r['arm']}: duplicate row in the committed run")
            ref[key(r)] = r
    seen: dict = {}
    for r in replayed:
        k = key(r)
        if k in seen:
            problems.append(f"{k[0]} {k[1]}: duplicate row in the replay")
            continue
        seen[k] = r
        if "error" in r:
            problems.append(f"{k[0]} {k[1]}: error in the replay: {r['error']}")
        elif k not in ref:
            problems.append(f"{k[0]} {k[1]}: not in the committed run")
        else:
            for f in COMPARED:
                if r.get(f) != ref[k].get(f):
                    problems.append(f"{k[0]} {k[1]} {f}: committed {ref[k].get(f)!r}, replayed {r.get(f)!r}")
    problems += [f"{k[0]} {k[1]}: missing from the replay" for k in ref if k not in seen]
    if not ref:
        problems.append("nothing to compare")
    return problems, len(ref)


def cmd_compare(args) -> int:
    """Check that a replayed run reproduces the committed one exactly."""
    from .report import load
    problems, n = compare_runs(load(Path(args.replayed)), load(Path(args.reference)), args.limit)
    print("\n".join(problems) if problems else f"all {n} (case, arm) results reproduced exactly")
    return 1 if problems else 0


def cmd_verify(args) -> int:
    """Differential-test a hand-written or model-written Rust port of one TransCoder function."""
    case = _load(Path(args.cpp))
    orc = oracle.prepare(case, args.k_eval, args.k_feedback)
    if orc.status != "ok":
        print(f"cannot use this function as an oracle: {orc.reason}")
        return 2
    ev = evaluate(case, orc, Path(args.rust).read_text())
    if not ev["gate"]:
        print("gate failed:\n" + "\n".join(ev["gate_report"]["errors"]))
        return 1
    for pool in ("dataset", "feedback", "eval"):
        print(f"{pool}: {ev[pool]['pass']}/{ev[pool]['total']} match")
    print("VERIFIED: matches C++ on every input of all three pools" if ev["verified"] else "DIVERGES")
    return 0 if ev["verified"] else 1


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="diffport", description=__doc__)
    p.add_argument("--data", default=str(DEFAULT_DATA), help="CodeGen checkout (see `diffport fetch`)")
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("fetch", help="sparse-clone the pinned TransCoder-test data")

    def pools(sp):
        sp.add_argument("--k-eval", type=int, default=100, help="held-out random inputs per function")
        sp.add_argument("--k-feedback", type=int, default=30, help="random inputs that repair may see")

    s = sub.add_parser("select", help="screen every function and write the selection table")
    pools(s)
    s.add_argument("--out", default="data/selection.csv")
    s.add_argument("--workers", type=int, default=3)
    s.add_argument("--limit", type=int, default=0)

    s = sub.add_parser("study", help="run the five arms on the selected functions")
    pools(s)
    s.add_argument("--model", required=True, help="provider:model, e.g. gemini:gemma-4-31b-it")
    s.add_argument("--n", type=int, default=0, help="sample this many eligible functions (0: all)")
    s.add_argument("--pools", default="", help="replay the exact functions and inputs of a pools.jsonl.gz")
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--limit", type=int, default=0, help="take only the first N after sampling")
    s.add_argument("--cases", default="", help="comma-separated function names instead of a sample")
    s.add_argument("--offline", action="store_true", help="replay cached responses only; fail on a miss")
    s.add_argument("--any-rustc", action="store_true", help="skip the check for the pinned rustc (expect cache misses)")
    s.add_argument("--workers", type=int, default=3, help="functions translated at once")
    s.add_argument("--prep-workers", type=int, default=2, help="oracles built at once")
    s.add_argument("--max-turns", type=int, default=3)
    s.add_argument("--max-tokens", type=int, default=2048)
    s.add_argument("--min-interval", type=float, default=0.0, help="seconds between requests")
    s.add_argument("--extra", default="", help="JSON merged into each request, e.g. reasoning settings")
    s.add_argument("--cache", default="cache/llm")
    s.add_argument("--prune-cache", action="store_true", help="delete this model's cached responses the run did not use")
    s.add_argument("--out", default="")

    s = sub.add_parser("report", help="summarize a runs.jsonl")
    s.add_argument("runs")
    s.add_argument("--k-eval", type=int, default=100)
    s.add_argument("--json", action="store_true")

    s = sub.add_parser("compare", help="check a replayed runs.jsonl against the committed one")
    s.add_argument("replayed")
    s.add_argument("reference")
    s.add_argument("--limit", type=int, default=0, help="the replay covers only the first N committed cases")

    s = sub.add_parser("verify", help="differential-test a Rust port of one TransCoder C++ file")
    pools(s)
    s.add_argument("cpp")
    s.add_argument("rust")

    args = p.parse_args(argv)
    return {"fetch": cmd_fetch, "select": cmd_select, "study": cmd_study, "report": cmd_report,
            "compare": cmd_compare, "verify": cmd_verify}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
