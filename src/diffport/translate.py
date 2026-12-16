"""Prompts, code extraction and repair feedback."""

from __future__ import annotations

import re

from .ctypes import CType, decode
from .dataset import Case

SYSTEM = ("You translate C++ functions into safe Rust with exactly the same observable behaviour. "
          "Use only the Rust standard library. Reply with one ```rust code block and nothing else.")


def prompt(case: Case, context: str | None = None) -> str:
    parts = [f"Translate this C++ function to Rust.\n\n```cpp\n{case.source.strip()}\n```",
             f"Use exactly this signature:\n\n```rust\n{case.rust_signature()}\n```"]
    if any(t.observable for _, t in case.params):
        parts.append("Slice, `&mut Vec` and `&mut String` arguments are the caller's data: "
                     "the caller sees every write, as it does in C++.")
    if context:
        parts.append("Static facts about the C++ source, extracted from clang's typed AST:\n\n" + context)
    parts.append("Write helper functions if you need them. Do not write `main` or tests.")
    return "\n\n".join(parts)


def extract_code(reply: str) -> str:
    """The Rust code in a reply: the ```rust block holding f_gold, else the first block, else the reply."""
    blocks = re.findall(r"```(?:rust|rs)?[^\n]*\n(.*?)```", reply, re.S)
    for b in blocks:
        if re.search(r"\bfn\s+f_gold\b", b):
            return b.strip() + "\n"
    if blocks:
        return blocks[0].strip() + "\n"
    return re.sub(r"^```\w*|```$", "", reply.strip()).strip() + "\n"


def compile_feedback(gate_report: dict) -> str:
    errs = "\n\n".join(gate_report.get("errors", []))
    errs = re.sub(r"long-type-\d+\.txt", "long-type.txt", errs)  # rustc names this file at random
    if len(errs) > 3000:
        errs = errs[:3000] + "\n... (truncated)"
    return ("Your Rust code does not compile (rustc with `-D clippy::correctness`). Errors:\n\n"
            f"```\n{errs}\n```\n\nFix it and reply with the complete corrected code in one ```rust block.")


def show_value(t: CType, v) -> str:
    if t.kind == "string":
        return '"' + "".join(v).replace("\\", "\\\\").replace('"', '\\"') + '"'
    if t.kind == "scalar":
        if t.value_kind == "char":
            return f"b'{v}'" if isinstance(v, str) else f"{v}u8"
        if t.value_kind == "bool":
            return "true" if v else "false"
        return repr(v)
    if t.value_kind == "char":
        return "b\"" + "".join(v) + "\""
    return "[" + ", ".join(show_value(CType("scalar", t.base), x) for x in v) + "]"


def show_output(case: Case, tokens: list[str]) -> str:
    vals = decode(case.output_schema(), tokens)
    parts = []
    if case.ret:
        r = vals.pop(0)
        parts.append(f"returns {_show_decoded(case.ret, r)}")
    for i in case.observable:
        name, t = case.params[i]
        parts.append(f"leaves `{name}` = {_show_decoded(t, vals.pop(0))}")
    return ", ".join(parts)


def _show_decoded(t: CType, v) -> str:
    if t.kind == "string":
        return '"' + bytes(v).decode("latin-1") + '"'
    if t.kind != "scalar":
        return "[" + ", ".join(_show_decoded(CType("scalar", t.base), x) for x in v) + "]"
    if t.value_kind == "bool":
        return "true" if v else "false"
    return repr(v)


def counterexample_feedback(case: Case, pool, divergences: list[dict], limit: int = 3) -> str:
    """The smallest inputs where the port and the C++ program disagree, with both behaviours.

    Short inputs are easier to reason about and keep the conversation inside a small context window.
    """
    items = []
    for dv in sorted(divergences, key=lambda d: (len(pool.lines[d["i"]]), d["i"]))[:limit]:
        row = pool.rows[dv["i"]]
        args = ", ".join(f"{n} = {show_value(t, v)}" for (n, t), v in zip(case.params, row))
        expected = show_output(case, pool.outs[dv["i"]])
        if dv["kind"] == "value":
            try:
                got = show_output(case, dv["got"])
            except (ValueError, IndexError):
                got = " ".join(dv["got"])
        elif dv["kind"] == "panic":
            got = f"panics: {dv.get('detail', '')[:300]}"
        elif dv["kind"] == "timeout":
            got = "does not finish within the time limit"
        else:
            got = f"crashes: {dv.get('detail', '')[-300:]}"
        items.append(f"- Input: {args}\n  C++ {expected}\n  Your Rust {got}")
    more = len(divergences) - limit
    tail = f"\n({more} more failing inputs not shown.)" if more > 0 else ""
    return ("Your Rust code compiles, but on these inputs it behaves differently from the C++ function:\n\n"
            + "\n".join(items) + tail +
            "\n\nFix the translation so it matches the C++ behaviour on every input, and reply with the complete "
            "corrected code in one ```rust block.")
