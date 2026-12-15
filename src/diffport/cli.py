"""Command line: fetch, select, verify, study, report."""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from . import dataset, oracle
from .check import evaluate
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


def _screen(path: Path, k_eval: int, k_fb: int) -> dict:
    row = {"name": path.stem, "status": "", "reason": "", "eval_valid": 0, "invalid": ""}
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


def _sample(args) -> list[str]:
    if args.cases:
        return [c for c in args.cases.split(",") if c]
    rows = list(csv.DictReader(Path(args.selection).open()))
    names = sorted(r["name"] for r in rows if r["status"] == "eligible")
    random.Random(args.seed).shuffle(names)  # a fixed order, so a larger --n extends a smaller one
    if args.n:
        names = names[:args.n]
    return names[:args.limit] if args.limit else names


def cmd_study(args) -> int:
    from .report import load, markdown, summarize
    from .study import run_study

    llm = _parse_model(args.model, args.offline, args)
    names = _sample(args)
    pairs = []
    for name in names:
        case = _load(_cpp_dir(args) / f"{name}.cpp")
        orc = oracle.prepare(case, args.k_eval, args.k_feedback)
        if orc.status != "ok":
            print(f"skip {name}: {orc.reason}", file=sys.stderr)
            continue
        pairs.append((case, orc))
    out = Path(args.out or f"results/{llm.slug}/runs.jsonl")
    info = run_study(pairs, llm, out, workers=args.workers, max_turns=args.max_turns)
    info.update({"model": args.model, "k_eval": args.k_eval, "k_feedback": args.k_feedback, "seed": args.seed,
                 "n_requested": args.n, "requests_sent": llm.calls, "extra": llm.extra, "max_tokens": llm.max_tokens,
                 "temperature": llm.temperature})
    summary = summarize(load(out))
    (out.parent / "summary.json").write_text(json.dumps({"run": info, **summary}, indent=1))
    (out.parent / "summary.md").write_text(markdown(summary, args.k_eval))
    print(markdown(summary, args.k_eval))
    print(json.dumps(info))
    return 0


def cmd_report(args) -> int:
    from .report import load, markdown, summarize
    s = summarize(load(Path(args.runs)))
    print(json.dumps(s, indent=1) if args.json else markdown(s, args.k_eval))
    return 0


def cmd_compare(args) -> int:
    """Check that a replayed run reproduces the committed verdicts for the cases it covers."""
    from .report import load
    key = lambda r: (r["case"], r["arm"])
    ref = {key(r): r for r in load(Path(args.reference))}
    diffs, n = [], 0
    for r in load(Path(args.replayed)):
        if key(r) not in ref:
            continue
        n += 1
        for f in ("gate", "verified", "dataset_pass", "eval_pass", "code_sha"):
            if r.get(f) != ref[key(r)].get(f):
                diffs.append(f"{r['case']} {r['arm']} {f}: committed {ref[key(r)].get(f)!r}, replayed {r.get(f)!r}")
    print("\n".join(diffs) or f"{n} (case, arm) results reproduced exactly")
    return 1 if diffs or n == 0 else 0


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
    print("VERIFIED on the held-out inputs" if ev["verified"] else "DIVERGES")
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

    s = sub.add_parser("study", help="run the four arms on the selected functions")
    pools(s)
    s.add_argument("--model", required=True, help="provider:model, e.g. gemini:gemma-4-31b-it")
    s.add_argument("--selection", default="data/selection.csv")
    s.add_argument("--n", type=int, default=0, help="sample this many eligible functions (0: all)")
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--limit", type=int, default=0, help="take only the first N after sampling")
    s.add_argument("--cases", default="", help="comma-separated function names instead of a sample")
    s.add_argument("--offline", action="store_true", help="replay cached responses only; fail on a miss")
    s.add_argument("--workers", type=int, default=3)
    s.add_argument("--max-turns", type=int, default=3)
    s.add_argument("--max-tokens", type=int, default=2048)
    s.add_argument("--min-interval", type=float, default=0.0, help="seconds between requests")
    s.add_argument("--extra", default="", help="JSON merged into each request, e.g. reasoning settings")
    s.add_argument("--cache", default="cache/llm")
    s.add_argument("--out", default="")

    s = sub.add_parser("report", help="summarize a runs.jsonl")
    s.add_argument("runs")
    s.add_argument("--k-eval", type=int, default=100)
    s.add_argument("--json", action="store_true")

    s = sub.add_parser("compare", help="check a replayed runs.jsonl against the committed one")
    s.add_argument("replayed")
    s.add_argument("reference")

    s = sub.add_parser("verify", help="differential-test a Rust port of one TransCoder C++ file")
    pools(s)
    s.add_argument("cpp")
    s.add_argument("rust")

    args = p.parse_args(argv)
    return {"fetch": cmd_fetch, "select": cmd_select, "study": cmd_study, "report": cmd_report,
            "compare": cmd_compare, "verify": cmd_verify}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
