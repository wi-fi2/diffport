"""Pure-Python parts: types, dataset parsing, input generation, prompts, statistics, reporting."""

import random

import pytest

from diffport.ctypes import CType, Unsupported, decode, encode, parse_ctype, same
from diffport.dataset import Case, _call_args, parse_init, parse_tests, split_file
from diffport.harness import strip_main
from diffport.inputs import generate, infer
from diffport.report import summarize
from diffport.stats import holm, mcnemar_exact, newcombe_paired, wilson
from diffport.translate import counterexample_feedback, extract_code, prompt


@pytest.mark.parametrize("qual,expected,rust", [
    ("int *", CType("array", "int"), "&mut [i32]"),
    ("char *", CType("array", "char"), "&mut [u8]"),
    ("const vector<int> &", CType("vector", "int", "cref"), "&[i32]"),
    ("vector<long> &", CType("vector", "long", "ref"), "&mut Vec<i64>"),
    ("std::vector<int>", CType("vector", "int"), "Vec<i32>"),
    ("string", CType("string", "char"), "String"),
    ("std::__1::string &", CType("string", "char", "ref"), "&mut String"),
    ("const string &", CType("string", "char", "cref"), "&str"),
    ("unsigned", CType("scalar", "unsigned int"), "u32"),
    ("long long int", CType("scalar", "long long"), "i64"),
    ("unsigned long long int", CType("scalar", "unsigned long long"), "u64"),
])
def test_parse_ctype(qual, expected, rust):
    t = parse_ctype(qual)
    assert t == expected
    assert t.rust_param() == rust


@pytest.mark.parametrize("qual", ["vector<vector<int> >", "int &", "pair<int, int>", "int (*)[10]", "string *", "int &&"])
def test_parse_ctype_rejects_out_of_scope(qual):
    with pytest.raises(Unsupported):
        parse_ctype(qual)


def test_observable_arguments_are_those_the_caller_sees():
    assert CType("array", "int").observable
    assert CType("vector", "int", "ref").observable
    assert not CType("vector", "int", "cref").observable
    assert not CType("string", "char").observable


def test_encode_decode_round_trip():
    ts = [CType("scalar", "int"), CType("array", "double"), CType("string", "char"), CType("scalar", "bool")]
    vals = [-7, [1.5, -0.25], "a b", True]
    tokens = [tok for t, v in zip(ts, vals) for tok in encode(t, v)]
    assert tokens == ["-7", "2", "1.5", "-0.25", "3", "97", "32", "98", "1"]
    assert decode(ts, tokens) == [-7, [1.5, -0.25], [97, 32, 98], True]
    with pytest.raises(ValueError):
        decode(ts, tokens + ["9"])  # a trailing token means the harness and schema disagree


def test_same_is_exact_on_integers_and_tolerant_on_floats():
    assert not same(10, 11)
    assert same(1.0, 1.0 + 1e-9)
    assert not same(1.0, 1.001)
    assert same(float("nan"), float("nan"))
    assert not same(float("inf"), 1e308)
    assert same([1, 2.0], [1, 2.0]) and not same([1, 2], [1, 2, 3])


def test_parse_init_handles_the_dataset_literals():
    assert parse_init("{{1,-2},{3}}") == [[1, -2], [3]]
    assert parse_init('{"a b","q\\"x"}') == ["a b", 'q"x']
    assert parse_init("{'Z',' ','\\n'}") == ["Z", " ", "\n"]
    assert parse_init("{1.5,-2e3,7}") == [1.5, -2000.0, 7]
    assert parse_init("{true,false}") == [True, False]


MAIN = """
int main() {
    vector<vector<int>> param0 {{1,2},{3,4,5}};
    vector<int> param1 {2,3};
    vector<vector<int>> filled_function_param0 {{1,2},{3,4,5}};
    vector<int> filled_function_param1 {2,3};
    for(int i = 0; i < param0.size(); ++i)
    {
        f_filled(&filled_function_param0[i].front(),filled_function_param1[i]);
        f_gold(&param0[i].front(),param1[i]);
    }
}"""


def test_parse_tests_maps_call_arguments_to_param_lists():
    assert parse_tests(MAIN, 2) == [[[1, 2], 2], [[3, 4, 5], 3]]
    with pytest.raises(Unsupported):
        parse_tests(MAIN, 3)


def test_parse_tests_reads_initializers_spanning_lines():
    main = ('vector<int> param0 {1,2};\n    vector<vector<int>> param1 {\n    {1,2},\n    {3}};\n'
            '    f_gold(param0[i],&param1[i].front());')
    assert parse_tests(main, 2) == [[1, [1, 2]], [2, [3]]]


def test_call_args_balances_parentheses():
    assert _call_args("x = f_gold(&p[i].front(),q[i]) + 1", "f_gold") == "&p[i].front(),q[i]"


def test_split_file():
    gold, main = split_file("#include <x>\nusing namespace std;\nint f_gold() { return 1; }\n//TOFILL\nint main() {}")
    assert gold.startswith("int f_gold") and "main" in main


INT = CType("scalar", "int")


def _case(tests, params=None, ret=INT):
    params = params or [("arr", CType("array", "int")), ("n", CType("scalar", "int")), ("x", CType("scalar", "int"))]
    return Case("T", "int f_gold(...);", params, ret, tests)


def test_infer_finds_length_and_order_relations():
    tests = [[[1, 2, 3], 3, 5, ], [[4, 5], 2, 9], [[7], 1, 2], [[1, 1, 1, 1], 4, 4]]
    tests = [row[:3] for row in tests]
    d = infer(_case(tests))
    assert d.len_of[1] == (0, 0)
    assert d.lengths[0] == (1, 4)
    for row in generate(_case(tests), 200, random.Random(1)):
        assert row[1] == len(row[0])  # n stays tied to the array
        assert 2 <= row[2] <= 9 or row[2] in (0, 1)


def test_generator_copies_template_shapes_and_is_seeded():
    sorted_case = _case([[[1, 5, 9], 3, 0], [[2, 3, 3, 8], 4, 1]])
    rows = generate(sorted_case, 50, random.Random(3))
    assert all(r[0] == sorted(r[0]) for r in rows)  # every template is sorted
    assert rows == generate(sorted_case, 50, random.Random(3))
    binary = _case([[[0, 1, 1, 0], 2, 5], [[1, 0, 0], 3, 6]])
    assert all(set(r[0]) <= {0, 1} for r in generate(binary, 50, random.Random(0)))
    assert all(r[1] <= len(r[0]) for r in generate(binary, 50, random.Random(0)))


def test_widening_reaches_beyond_a_small_range():
    c = _case([[v] for v in (1, 2, 3)], params=[("x", CType("scalar", "int"))])
    assert max(r[0] for r in generate(c, 200, random.Random(0))) <= 3
    assert max(r[0] for r in generate(c, 200, random.Random(0), widen=16)) > 3


def test_extract_code_prefers_the_block_with_f_gold():
    reply = "Here:\n```rust\nuse std::cmp;\n```\nand\n```rust\nfn f_gold(x: i32) -> i32 { x }\n```"
    assert extract_code(reply).startswith("fn f_gold")
    assert extract_code("fn f_gold() {}") == "fn f_gold() {}\n"


def test_strip_main_removes_a_model_written_main():
    code = "fn f_gold() -> i32 { 1 }\nfn main() {\n    if true { println!(\"{}\", f_gold()); }\n}\nfn g() {}\n"
    out = strip_main(code)
    assert "fn main" not in out and "fn g()" in out and "fn f_gold" in out


def test_prompt_mentions_signature_and_context_only_when_given():
    c = _case([[[1], 1, 1]])
    assert "fn f_gold(arr: &mut [i32], n: i32, x: i32) -> i32" in prompt(c)
    assert "clang" not in prompt(c) and "clang" in prompt(c, "- `n`: int")


def test_counterexample_feedback_shows_inputs_and_both_behaviours():
    from diffport.oracle import Pool
    c = _case([[[1], 1, 1]])
    pool = Pool(rows=[[[3, 4], 2, -1]], lines=["2 3 4 2 -1"], outs=[["7", "2", "3", "4"]])
    c.params[0] = ("arr", CType("array", "int"))
    text = counterexample_feedback(c, pool, [{"i": 0, "kind": "panic", "detail": "attempt to add with overflow"}])
    assert "arr = [3, 4], n = 2, x = -1" in text
    assert "returns 7, leaves `arr` = [3, 4]" in text and "panics: attempt to add with overflow" in text
    pool.rows.insert(0, [[9] * 50, 50, 1])
    pool.lines.insert(0, "50 " + "9 " * 50 + "50 1")
    pool.outs.insert(0, ["0", "50", *["9"] * 50])
    text = counterexample_feedback(c, pool, [{"i": 0, "kind": "value", "got": ["1", "50", *["9"] * 50]},
                                             {"i": 1, "kind": "panic", "detail": "boom"}], limit=1)
    assert "n = 2" in text and "n = 50" not in text  # the smaller failing input is shown first


def test_wilson_and_mcnemar():
    lo, hi = wilson(0, 20)
    assert lo == 0 and 0.1 < hi < 0.2
    assert wilson(10, 10)[1] == pytest.approx(1.0)
    assert mcnemar_exact(6, 0) < 0.05 < mcnemar_exact(5, 0)
    assert mcnemar_exact(0, 0) == 1.0


def test_newcombe_paired_interval():
    # The airway example of Fagerland, Lydersen and Laake (2014), cells (1, 1, 7, 12): R's ratesci gives
    # -0.5069 to -0.0256 for this interval (MOVER-NW) in its paired-contrasts vignette.
    d, lo, hi = newcombe_paired(gained=7, lost=1, both=1, neither=12)
    assert (round(-d, 4), round(-hi, 4), round(-lo, 4)) == (-0.2857, -0.5069, -0.0256)
    d, lo, hi = newcombe_paired(gained=2, lost=0, both=89, neither=59)  # one empty discordant cell
    assert lo < 0 < d < hi  # the interval does not collapse onto zero, as a percentile bootstrap does
    assert newcombe_paired(0, 0, 0, 0) == (0.0, 0.0, 0.0)


def test_holm_adjusts_in_step_down_order():
    assert holm([0.0347, 0.000244, 0.5]) == pytest.approx([0.0694, 0.000732, 0.5])
    assert holm([0.04, 0.03]) == pytest.approx([0.06, 0.06])  # adjusted values never decrease with rank


def _row(case, arm, verified, ds_pass=10, gate=True, eval_pass=None):
    eval_pass = eval_pass if eval_pass is not None else (100 if verified else 90)
    return {"case": case, "arm": arm, "verified": verified, "gate": gate, "dataset_pass": ds_pass, "dataset_total": 10,
            "feedback_pass": 30, "feedback_total": 30, "eval_pass": eval_pass, "eval_total": 100, "llm_calls": 1, "turns": 0,
            "n_warnings": 0, "n_clippy_warnings": 0, "n_rustc_warnings": 0, "unsafe": False,
            "eval_divergence_kinds": {} if eval_pass == 100 else {"value": 100 - eval_pass}}


def test_summarize_pairs_arms_and_counts_hidden_divergence():
    rows = [_row("a", "oneshot", False), _row("a", "difftest_repair", True),
            _row("b", "oneshot", True), _row("b", "difftest_repair", True),
            _row("c", "oneshot", False, ds_pass=3), _row("c", "difftest_repair", False),
            {"case": "d", "arm": "oneshot", "error": "boom"}]
    s = summarize(rows)
    assert s["n_functions"] == 3 and s["errored_cases"] == ["d"]
    assert s["arms"]["oneshot"]["verified"] == 1
    assert s["arms"]["oneshot"]["dataset_pass_but_diverges_on_held_out"] == 1  # a passes the 10 tests yet diverges
    cmp = s["other_comparisons"][0]
    assert (cmp["from"], cmp["to"], cmp["gained"], cmp["lost"]) == ("oneshot", "difftest_repair", 1, 0)


def test_verified_needs_the_dataset_tests_too():
    # passes all 100 held-out inputs but fails one dataset test (the empty string, say)
    rows = [_row("a", "oneshot", False, ds_pass=9, eval_pass=100), _row("a", "difftest_repair", True)]
    s = summarize(rows)
    assert s["arms"]["oneshot"]["verified"] == 0
    assert s["arms"]["oneshot"]["held_out_pass_but_fails_dataset_tests"] == ["a"]
    by_def = {v["verified_on"].split(" (")[0]: v["verified"]["oneshot"] for v in s["sensitivity"]}
    assert by_def == {"held-out inputs only": 1, "dataset tests and held-out inputs": 0, "all three pools": 0}


def test_steps_are_holm_adjusted():
    rows = [_row(c, a, v) for c in "abcdefgh" for a, v in (("oneshot", False), ("context", c < "g"),
                                                          ("compile_repair", True), ("difftest_repair", True))]
    s = summarize(rows)
    assert [(c["from"], c["to"]) for c in s["comparisons"]] == [("oneshot", "context"), ("context", "compile_repair"),
                                                                ("compile_repair", "difftest_repair")]
    assert all(c["holm_p"] >= c["mcnemar_p"] for c in s["comparisons"])


def test_strip_library_notes_keeps_only_what_clang_reports():
    from diffport.context import Facts, strip_library_notes
    f = Facts(variables={"n": "`int` -> `i32`"}, calls={"pow": "double (double, double)", "foo": "int (int)"})
    assert strip_library_notes(f.render()) == f.render(notes=False)
    assert "truncates" in f.render() and "truncates" not in f.render(notes=False)
    assert strip_library_notes("no notes here") == "no notes here"


def test_source_key_ignores_comments_and_layout():
    from diffport.dataset import source_key
    a = "int f_gold(int n) {\n  // product\n  return n * 2;\n}\n"
    b = "int f_gold ( int n ) { /* doubled */ return n * 2; }"
    assert source_key(a) != source_key(b)  # tokens are spaced differently: not normalised beyond whitespace
    assert source_key(a) == source_key("int f_gold(int n) { return n * 2; }")


def test_compare_requires_exactly_the_committed_rows():
    from diffport.cli import compare_runs
    row = lambda c, a, **k: {"case": c, "arm": a, "gate": True, "verified": True, "dataset_pass": 10, "feedback_pass": 30,
                             "eval_pass": 100, "turns": 0, "llm_calls": 1, "code_sha": "x", **k}
    ref = [row(c, a) for c in ("p", "q") for a in ("oneshot", "context")]
    assert compare_runs(ref, ref) == ([], 4)
    assert compare_runs(ref[:2], ref, limit=1) == ([], 2)  # a replay of the first committed case
    missing, _ = compare_runs(ref[:3], ref)
    assert missing == ["q context: missing from the replay"]
    dup, _ = compare_runs(ref + [ref[0]], ref)
    assert dup == ["p oneshot: duplicate row in the replay"]
    extra, _ = compare_runs(ref + [row("r", "oneshot")], ref)
    assert extra == ["r oneshot: not in the committed run"]
    err, _ = compare_runs(ref[:3] + [{"case": "q", "arm": "context", "error": "CacheMiss: x"}], ref)
    assert err == ["q context: error in the replay: CacheMiss: x"]
    diff, _ = compare_runs(ref[:3] + [row("q", "context", code_sha="y")], ref)
    assert diff == ["q context code_sha: committed 'x', replayed 'y'"]
    assert compare_runs([], [])[0] == ["nothing to compare"]


def test_is_verified_needs_every_pool():
    from diffport.check import is_verified
    pool = lambda p, t: {"pass": p, "total": t}
    run = {"dataset": pool(10, 10), "feedback": pool(30, 30), "eval": pool(100, 100)}
    assert is_verified(run)
    assert not is_verified({**run, "dataset": pool(9, 10)})  # fails a dataset test, passes every held-out input
    assert is_verified({**run, "dataset": pool(9, 10)}, ("eval",))
    assert not is_verified({**run, "eval": pool(0, 0)})
