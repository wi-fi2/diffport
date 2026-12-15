"""Typed random inputs whose domain is inferred from the dataset's own ten tests.

The tests are the only statement of each function's input contract, so the generator reads what
they hold rather than guessing preconditions:

- an integer that always equals an array's length (or length - 1, + 1) stays tied to it; one that
  always lies inside [0, length] stays inside the generated array's length;
- two integers that are ordered in every test stay ordered;
- other scalars are drawn from the range the tests span, with its end points and 0/1 mixed in;
- each array or string copies the shape of one test chosen as a template: its value range, and
  whether it was sorted, binary (0/1) or drawn from a small alphabet. Lengths span the tests' range.

When those ranges hold too few distinct inputs (a function of one small integer), the oracle asks
for a wider domain: free integer ranges and length ranges grow by `widen` times their span.

Inputs on which the C++ program has undefined behaviour or does not finish are discarded later by
the oracle, so the generator may err towards inputs outside the contract.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field

from .ctypes import INT_RANGES
from .dataset import Case


@dataclass
class Domain:
    lengths: dict[int, tuple[int, int]] = field(default_factory=dict)  # seq param -> (min, max) length
    same_len: dict[int, int] = field(default_factory=dict)  # seq param -> earlier seq param it matches
    len_of: dict[int, tuple[int, int]] = field(default_factory=dict)  # int param -> (seq param, offset)
    within: dict[int, tuple[int, int, bool]] = field(default_factory=dict)  # int param -> (seq, low, strict)
    ranges: dict[int, tuple] = field(default_factory=dict)  # scalar param -> (lo, hi) or alphabet
    ordered: list[tuple[int, int]] = field(default_factory=list)  # (i, k): value i <= value k


def _seq(v) -> list:
    return list(v)


def infer(case: Case) -> Domain:
    d = Domain()
    tests = case.tests
    kinds = [t for _, t in case.params]
    seqs = [i for i, t in enumerate(kinds) if t.kind != "scalar"]
    for j in seqs:
        lens = [len(row[j]) for row in tests]
        lo = min(lens)
        if kinds[j].kind == "array":
            lo = max(lo, 1)
        d.lengths[j] = (lo, max(max(lens), lo))
        for e in seqs:
            if e < j and all(len(row[e]) == len(row[j]) for row in tests):
                d.same_len[j] = e
                break
    ints = [i for i, t in enumerate(kinds) if t.kind == "scalar" and t.value_kind == "int"]
    for i in ints:
        vals = [row[i] for row in tests]
        for j in seqs:
            diffs = {row[i] - len(row[j]) for row in tests}
            if len(diffs) == 1 and next(iter(diffs)) in (-1, 0, 1):
                d.len_of[i] = (j, next(iter(diffs)))
                break
            if all(0 <= row[i] <= len(row[j]) for row in tests):
                d.within[i] = (j, min(vals), all(row[i] < len(row[j]) for row in tests))
                break
        else:
            d.ranges[i] = (min(vals), max(vals))
    for i, t in enumerate(kinds):
        if t.kind == "scalar" and t.value_kind == "float":
            vals = [row[i] for row in tests]
            d.ranges[i] = (min(vals), max(vals))
        elif t.kind == "scalar" and t.value_kind == "char":
            d.ranges[i] = tuple(sorted({row[i] for row in tests}))
    free = [i for i in ints if i in d.ranges]
    for a in free:
        for b in free:
            if a < b and len({row[a] for row in tests}) > 1:
                if all(row[a] <= row[b] for row in tests):
                    d.ordered.append((a, b))
                elif all(row[b] <= row[a] for row in tests):
                    d.ordered.append((b, a))
    return d


def _shape(v: list, kind: str) -> dict:
    """What a template sequence looks like: sorted, binary, value range or alphabet."""
    s = {"sorted": len(v) >= 2 and all(a <= b for a, b in zip(v, v[1:]))}
    if kind == "char" or (v and isinstance(v[0], str)):
        s["alphabet"] = sorted(set(v)) or list("abcdefghijklmnopqrstuvwxyz")
    elif v and set(v) <= {0, 1} and kind == "int":
        s["binary"] = True
    elif v:
        s["range"] = (min(v), max(v))
    else:
        s["range"] = (0, 9)
    return s


def generate(case: Case, n: int, rng: random.Random, domain: Domain | None = None, widen: int = 1) -> list[list]:
    d = domain or infer(case)
    return [_one(case, d, rng, widen) for _ in range(n)]


def _widened(lo: int, hi: int, widen: int) -> tuple[int, int]:
    if widen <= 1:
        return lo, hi
    extra = (hi - lo + 1) * (widen - 1)
    return (lo, hi + extra) if lo >= 0 else (lo - extra // 2, hi + extra - extra // 2)


def _one(case: Case, d: Domain, rng: random.Random, widen: int = 1) -> list:
    kinds = [t for _, t in case.params]
    tmpl = case.tests[rng.randrange(len(case.tests))]
    row: list = [None] * len(kinds)
    for j in sorted(d.lengths):
        lo, hi = d.lengths[j]
        hi = min(_widened(lo, hi, widen)[1], max(hi, 1000))
        length = len(row[d.same_len[j]]) if j in d.same_len else (lo if rng.random() < 0.1 else rng.randint(lo, hi))
        t = kinds[j]
        kind = "char" if t.kind == "string" else t.value_kind
        shape = _shape(_seq(tmpl[j]), kind)
        if "alphabet" in shape:
            v = [rng.choice(shape["alphabet"]) for _ in range(length)]
        elif shape.get("binary"):
            v = [rng.randint(0, 1) for _ in range(length)]
        elif kind == "float":
            v = [rng.uniform(*shape["range"]) for _ in range(length)]
        elif kind == "bool":
            v = [rng.random() < 0.5 for _ in range(length)]
        else:
            v = [rng.randint(*shape["range"]) for _ in range(length)]
        if shape["sorted"]:
            v.sort()
        row[j] = "".join(v) if t.kind == "string" else v
    for i, t in enumerate(kinds):
        if row[i] is not None:
            continue
        if i in d.len_of:
            j, off = d.len_of[i]
            row[i] = len(row[j]) + off
        elif i in d.within:
            j, low, strict = d.within[i]
            hi = len(row[j]) - (1 if strict else 0)
            row[i] = rng.randint(min(low, hi), hi) if hi >= 0 else 0
        elif t.value_kind == "bool":
            row[i] = rng.random() < 0.5
        elif t.value_kind == "char":
            row[i] = rng.choice(d.ranges[i])
        elif t.value_kind == "float":
            lo, hi = d.ranges[i]
            row[i] = rng.choice([lo, hi]) if rng.random() < 0.1 else rng.uniform(lo, hi)
        else:
            lo, hi = d.ranges[i]
            lo, hi = _widened(lo, hi, widen)
            if rng.random() < 0.15:
                row[i] = rng.choice([x for x in (lo, hi, 0, 1) if lo <= x <= hi])
            else:
                row[i] = rng.randint(lo, hi)
            tlo, thi = INT_RANGES[t.rust_base]
            row[i] = max(tlo, min(thi, row[i]))
    for a, b in d.ordered:
        if row[a] > row[b]:
            row[a], row[b] = row[b], row[a]
    return row
