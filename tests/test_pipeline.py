"""End to end on hand-written fixtures: oracle screening, the Rust gate, differential testing, repair.

These compile and run real C++ and Rust, so they need clang++ and clippy-driver.
"""

import re

import pytest

from conftest import FIXTURES, requires_toolchain
from diffport.check import evaluate
from diffport.context import extract
from diffport.dataset import load_case
from diffport.oracle import prepare
from diffport.study import run_case

pytestmark = requires_toolchain


def _setup(name, k_eval=40, k_feedback=15):
    case = load_case(FIXTURES / f"{name}.cpp")
    return case, prepare(case, k_eval, k_feedback)


def test_gold_ub_on_its_own_tests_drops_the_case():
    _, orc = _setup("CUBE_NOISY")
    assert orc.status == "dropped"
    assert "signed integer overflow" in orc.reason


def test_random_inputs_with_ub_are_discarded_not_scored():
    case, orc = _setup("SIGNED_PRODUCT")
    assert orc.status == "ok"
    assert orc.invalid.get("ub: signed integer overflow", 0) > 0
    for x, y in orc.eval.rows:
        assert -(2**31) <= x * y < 2**31  # every kept input is defined behaviour in C++
    pools = [set(orc.dataset.lines), set(orc.feedback.lines), set(orc.eval.lines)]
    assert not (pools[0] & pools[1] or pools[0] & pools[2] or pools[1] & pools[2])
    ev = evaluate(case, orc, "fn f_gold(x: i32, y: i32) -> i32 { x * y }\n")
    assert ev["verified"]  # overflow checks never fire, because no kept input overflows


def test_correct_port_is_verified_and_an_off_by_one_is_caught():
    case, orc = _setup("SUM_SQUARES")
    good = "fn f_gold(arr: &mut [i32], n: i32) -> i32 {\n    arr[..n as usize].iter().map(|x| x * x).sum()\n}\n"
    bad = "fn f_gold(arr: &mut [i32], n: i32) -> i32 {\n    arr[..(n - 1) as usize].iter().map(|x| x * x).sum()\n}\n"
    assert evaluate(case, orc, good)["verified"]
    ev = evaluate(case, orc, bad)
    assert ev["gate"] and not ev["verified"]
    assert ev["eval"]["divergences"][0]["kind"] in ("value", "panic")


def test_unsigned_wraparound_must_be_reproduced():
    case, orc = _setup("FACTORIAL_MOD")
    naive = "fn f_gold(n: u32) -> u32 {\n    let mut r: u32 = 1;\n    for i in 2..=n { r *= i; }\n    r\n}\n"
    wrapping = "fn f_gold(n: u32) -> u32 {\n    let mut r: u32 = 1;\n    for i in 2..=n { r = r.wrapping_mul(i); }\n    r\n}\n"
    ev = evaluate(case, orc, naive)
    assert not ev["verified"]
    assert {d["kind"] for d in ev["eval"]["divergences"]} == {"panic"}
    assert "overflow" in ev["eval"]["divergences"][0]["detail"]
    assert evaluate(case, orc, wrapping)["verified"]


def test_in_place_string_edits_are_compared_and_printing_is_ignored():
    case, orc = _setup("REVERSE_STR")
    good = ("fn f_gold(s: &mut String) -> i32 {\n    print!(\"chatter\");\n"
            "    let r: String = s.chars().rev().collect();\n    let n = s.len() as i32;\n    *s = r;\n    n\n}\n")
    no_write = "fn f_gold(s: &mut String) -> i32 { s.len() as i32 }\n"
    assert evaluate(case, orc, good)["verified"]
    ev = evaluate(case, orc, no_write)
    assert not ev["verified"] and ev["eval"]["divergences"][0]["kind"] == "value"


def test_compile_errors_fail_the_gate_and_clippy_correctness_is_denied():
    case, orc = _setup("SUM_SQUARES")
    ev = evaluate(case, orc, "fn f_gold(arr: &mut [i32], n: i32) -> i32 { n + undefined_name }\n")
    assert not ev["gate"] and "undefined_name" in ev["gate_report"]["errors"][0]
    lint = "fn f_gold(arr: &mut [i32], n: i32) -> i32 {\n    let x = 5u32;\n    if x < 0 { return 1; }\n    n\n}\n"
    ev = evaluate(case, orc, lint)
    assert not ev["gate"]  # clippy::absurd_extreme_comparisons is in the correctness group


def test_context_reports_types_casts_calls_and_wrapping():
    case = load_case(FIXTURES / "FACTORIAL_MOD.cpp")
    facts = extract(case.source)
    assert facts.variables["r"] == "`unsigned int` -> `u32`"
    assert any("r *= i" in w for w, _ in facts.wrapping)
    s = extract(load_case(FIXTURES / "REVERSE_STR.cpp").source)
    assert "swap" in s.calls and any("int" in c for c in s.conversions)


class ScriptedLLM:
    """Answers like a model would: broken first, overflow-prone with context, fixed after a counterexample."""

    BROKEN = "```rust\nfn f_gold(n: u32) -> u32 { let r = 1; for i in 2..=n { r *= i; } r }\n```"
    NAIVE = "```rust\nfn f_gold(n: u32) -> u32 {\n    let mut r: u32 = 1;\n    for i in 2..=n { r *= i; }\n    r\n}\n```"
    FIXED = "```rust\nfn f_gold(n: u32) -> u32 {\n    (2..=n).fold(1u32, |r, i| r.wrapping_mul(i))\n}\n```"

    def __init__(self):
        self.seen = []

    def chat(self, messages):
        self.seen.append(messages)
        last = messages[-1]["content"]
        if len(messages) == 2:
            return self.NAIVE if "Static facts" in last else self.BROKEN
        return self.FIXED if "behaves differently" in last else self.NAIVE


def test_arms_follow_the_protocol():
    case, orc = _setup("FACTORIAL_MOD")
    llm = ScriptedLLM()
    rows = {r["arm"]: r for r in run_case(case, orc, llm)}
    assert not rows["oneshot"]["gate"]  # `r` is not mutable
    assert rows["clang_facts"]["gate"] and not rows["clang_facts"]["verified"]
    assert rows["context"]["gate"] and not rows["context"]["verified"]
    assert rows["compile_repair"]["turns"] == 0 and not rows["compile_repair"]["verified"]
    assert rows["difftest_repair"]["turns"] == 1 and rows["difftest_repair"]["verified"]
    feedback = "".join(m[-1]["content"] for m in llm.seen if len(m) > 2)
    shown = {int(x) for x in re.findall(r"Input: n = (\d+)", feedback)}
    assert shown and shown <= {r[0] for r in orc.feedback.rows}  # counterexamples come from the feedback pool only


@pytest.mark.parametrize("turns", [1, 3])
def test_repair_stops_at_the_turn_budget(turns):
    case, orc = _setup("FACTORIAL_MOD")

    class Stubborn(ScriptedLLM):
        def chat(self, messages):
            return self.NAIVE

    rows = {r["arm"]: r for r in run_case(case, orc, Stubborn(), max_turns=turns)}
    assert rows["difftest_repair"]["turns"] == turns
    assert rows["difftest_repair"]["unchanged_turns"] == turns
    assert rows["difftest_repair"]["llm_calls"] == turns + 1


def test_run_study_writes_every_arm_and_stops_on_quota(tmp_path):
    from diffport.llm import QuotaExhausted
    from diffport.study import run_study
    case, orc = _setup("FACTORIAL_MOD")
    info = run_study(iter([(case, orc)]), ScriptedLLM(), tmp_path / "runs.jsonl", log=lambda *a, **k: None)
    lines = (tmp_path / "runs.jsonl").read_text().splitlines()
    assert info["completed"] == 1 and len(lines) == 5 and info["stopped"] is None

    class Exhausted:
        def chat(self, messages):
            raise QuotaExhausted("daily limit")

    info = run_study(iter([(case, orc)]), Exhausted(), tmp_path / "q.jsonl", log=lambda *a, **k: None)
    assert info["stopped"] and info["completed"] == 0


def test_a_toolchain_failure_is_an_error_not_a_verdict(monkeypatch, tmp_path):
    import diffport.toolchain as tc
    from diffport.check import gate
    case, _ = _setup("SUM_SQUARES")
    code = "fn f_gold(arr: &mut [i32], n: i32) -> i32 { n + 1 }\n"
    broken = tmp_path / "clippy-driver"
    broken.write_text("#!/bin/sh\necho 'error: toolchain is not installed' >&2\nexit 1\n")
    broken.chmod(0o755)
    monkeypatch.setattr(tc, "find_clippy", lambda: str(broken))
    with pytest.raises(tc.ToolchainError):
        gate(case, code)
    monkeypatch.undo()
    binary, rep = gate(case, code)  # nothing was cached by the failed run
    assert binary and rep["built"]


def test_diagnostics_do_not_depend_on_the_terminal(monkeypatch):
    """rustc wraps errors to the terminal it finds; a fixed width keeps repair prompts identical."""
    import fcntl
    import os
    import pty
    import struct
    import termios

    from diffport.check import gate
    case, _ = _setup("SUM_SQUARES")
    code = "fn f_gold(arr: &mut [i32], n: i32) -> i32 { let " + "x" * 120 + ": i32 = undefined_name; n }\n"
    _, rep = gate(case, code)
    master, slave = pty.openpty()  # a 40-column terminal as stdin, as in an interactive shell
    fcntl.ioctl(slave, termios.TIOCSWINSZ, struct.pack("HHHH", 24, 40, 0, 0))
    saved = os.dup(0)
    try:
        os.dup2(slave, 0)
        monkeypatch.setenv("DIFFPORT_WORK", os.environ["DIFFPORT_WORK"] + "-tty")
        _, rep_tty = gate(case, code)
    finally:
        os.dup2(saved, 0)
        os.close(saved), os.close(master), os.close(slave)
    assert rep_tty["errors"] == rep["errors"]


def test_rust_version_check_names_the_pinned_version(monkeypatch):
    import diffport.toolchain as tc
    monkeypatch.setattr(tc, "rust_version", lambda: "rustc 1.99.0 (abc 2026-01-01)")
    with pytest.raises(tc.ToolchainError, match=r"1\.100\.1"):
        tc.require_rust_version()
    monkeypatch.setattr(tc, "rust_version", lambda: "rustc 1.100.1 (20ddd0171 2026-11-25)")
    assert tc.require_rust_version().startswith("rustc 1.100.1")


def test_warnings_are_counted_apart_clippy_and_rustc():
    from diffport.check import gate
    case, _ = _setup("SUM_SQUARES")
    code = ("fn f_gold(arr: &mut [i32], n: i32) -> i32 {\n    let Total = n + 1;\n    return Total;\n}\n")
    _, rep = gate(case, code)
    assert rep["built"]
    assert "non_snake_case" in rep["warning_codes"] and rep["n_rustc_warnings"] >= 1
    assert "clippy::needless_return" in rep["warning_codes"] and rep["n_clippy_warnings"] >= 1
    assert rep["n_warnings"] == rep["n_clippy_warnings"] + rep["n_rustc_warnings"]
