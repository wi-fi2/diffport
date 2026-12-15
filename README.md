# diffport

**C++ to Rust translation by an LLM, checked against the C++ program itself.** diffport asks a
model to port a C++ function to Rust, gates the port on rustc and Clippy, and then runs the C++
and the Rust on the same random inputs and compares what they return and what they leave in the
caller's buffers. The C++ program is the oracle: no reference translation and no hand-written
tests are needed. Disagreements can go back to the model as counterexamples.

It is built as an ablation study, not a product. On TransCoder-test functions it measures what
each step adds: a one-shot prompt, static context from clang's AST, compiler-error repair, and
counterexample repair. It also measures how often a port passes the dataset's own ten unit tests
yet behaves differently on other inputs.

Differential testing is bounded evidence, not proof. "Verified" below means "agreed with the C++
program on every one of K held-out inputs", nothing stronger.

```mermaid
flowchart LR
    D[(TransCoder-test<br/>C++ files)] --> S[select<br/>types in scope?]
    S --> O[oracle<br/>ASan+UBSan at -O0 and -O2<br/>drop UB inputs and noisy cases]
    O --> P[(input pools<br/>dataset 10 / feedback 30 / held-out 100)]
    S --> C[context<br/>clang JSON AST:<br/>types, casts, calls, macros]
    C --> T[translate<br/>pinned model, cached]
    T --> G{check<br/>rustc + Clippy<br/>correctness}
    G -- errors --> R[repair<br/>max 3 turns]
    G -- builds --> X{difftest<br/>same inputs,<br/>compare outputs}
    P --> X
    X -- counterexamples<br/>from feedback pool --> R
    R --> T
    X --> E[study<br/>held-out verdicts,<br/>paired bootstrap]
```

## Try it in a minute

No API key and no model are needed: every LLM response of the study is in `cache/llm`, and the
exact inputs and C++ outputs are in the committed pools. You need clang++ and Rust with Clippy
(`rustup component add clippy`).

```bash
pip install -e .
diffport study --offline --model ollama:diffport-qwen2.5-coder-3b --extra '{"seed": 0}' --max-tokens 1024 \
  --pools results/ollama--diffport-qwen2.5-coder-3b/pools.jsonl.gz --limit 10 --out /tmp/replay/runs.jsonl
diffport compare /tmp/replay/runs.jsonl results/ollama--diffport-qwen2.5-coder-3b/runs.jsonl
```

This rebuilds and re-runs every Rust port for the first ten functions and checks that the verdicts
match the committed ones. To test a port of your own against a TransCoder function:

```bash
diffport fetch                                   # sparse clone of the pinned dataset commit
diffport verify ~/.cache/diffport/codegen/data/transcoder_evaluation_gfg/cpp/ADD_1_TO_A_GIVEN_NUMBER.cpp my_port.rs
# dataset: 10/10 match
# feedback: 30/30 match
# eval: 100/100 match
# VERIFIED on the held-out inputs
```

RESULTS_PLACEHOLDER

## Method

**Data.** The C++ evaluation programs of TransCoder-test (`facebookresearch/CodeGen`, commit
`e3e8855`, `data/transcoder_evaluation_gfg/cpp`, 698 files). Each holds one `f_gold` and a `main`
that calls it on ten inputs. `select` keeps functions whose parameters are scalars, one-dimensional
arrays or vectors, and strings, and whose return value is a scalar, a string or `void` with an
argument the caller can observe. Signatures come from clang's AST, not from regexes.

**The oracle.** The C++ function is compiled twice with AddressSanitizer and UndefinedBehaviorSanitizer
(`-fno-sanitize-recover=all`, `-ffp-contract=off`), at `-O0` and at `-O2`. An input is valid only
when both builds finish it without a sanitizer report and agree on the output. A function is dropped
as **noisy** when any of its own ten dataset tests is invalid by this rule; the list and the reasons
are in [`data/selection.csv`](data/selection.csv).

**Inputs.** The generator is typed and takes its domain from the dataset's ten tests, the only
statement of each function's input contract. An integer that always equals an array's length stays
tied to it; one that always lies within the array stays within it; integers ordered in every test
stay ordered; each array or string copies the shape of a test picked at random (value range, sorted,
binary, alphabet). When a range holds too few distinct inputs (a function of one small integer), it
is widened. Inputs the oracle rejects are discarded and counted, never scored. Three disjoint pools
per function: the dataset's 10 tests, 30 feedback inputs, and K = 100 held-out inputs. Seeds are
fixed per function.

**Integer overflow and other undefined behaviour.**

| What happens on an input | Treatment |
|---|---|
| C++ signed overflow, out-of-bounds access, bad shift, division by zero, out-of-range float-to-int (sanitizer report) | No defined behaviour to match: the input is discarded and counted. If a dataset test does this, the function is dropped as noisy. |
| C++ unsigned arithmetic wraps | Defined, so kept. Rust is built with `overflow-checks=on`; a port that panics where C++ wraps diverges. |
| `-O0` and `-O2` builds disagree | Undefined behaviour the sanitizers missed (an uninitialized read, say): discarded. |
| C++ does not finish (5 s per input, one 10-30 s retry) | Discarded. |
| Rust panics (overflow, index out of bounds) or hangs where C++ finished | Divergence. |
| Floating-point results | Equal within relative 1e-6 (absolute 1e-9); NaN equals NaN. |
| The function prints | Ignored: only the return value and the caller-visible arguments are compared. |

**What is compared.** The return value, and the final contents of every argument the caller can see
change: arrays (`&mut [T]`), and vectors and strings passed by non-const reference. The Rust
signature is fixed by diffport from the C++ one (`int arr[]` to `&mut [i32]`, `long` to `i64`,
`unsigned` to `u32`, `char` to `u8`, `const vector<int>&` to `&[i32]`, `string&` to `&mut String`)
and given to the model, so both sides can be driven by one input format.

**Gate.** The port, with a driver appended, must build under `clippy-driver -D clippy::correctness`
(Clippy's group of lints for code that is outright wrong). Other Clippy warnings in the model's code
are counted, not gated.

**Static context.** TransCoder-test functions are self-contained: none calls a helper or uses a type
defined in its file. So the context arm cannot add other code; it adds what C++ leaves implicit and
Rust makes explicit, read from clang's typed AST: the type of every variable with its Rust
counterpart, implicit conversions (`num[i]`: char to int, `k`: int to size_t), the overload clang
resolved for each library call (`abs: int (int)`, `pow: double (double, double)`), macro constants
with values (`INT_MAX = 2147483647`), and arithmetic on unsigned types, which wraps.

**Arms.** Each is one step on from the one before.

| Arm | What the model gets |
|---|---|
| `oneshot` | the C++ function and the required Rust signature |
| `context` | the same plus the static context |
| `compile_repair` | the `context` port, then up to 3 turns showing rustc/Clippy errors |
| `difftest_repair` | the `context` port, then up to 3 turns showing compiler errors or, once it builds, up to 3 feedback-pool inputs where it disagrees with C++ (input, C++ result, Rust result or panic message) |

Both repair arms get the same turn budget, so their difference is what the counterexamples add.
Every arm is scored on the held-out pool, which repair never sees.

**Statistics.** Per-arm shares with Wilson 95% intervals; arm-to-arm differences as the mean of
per-function paired differences with a percentile bootstrap 95% interval (10,000 resamples of
functions) and an exact McNemar test on the discordant pairs. Functions are sampled uniformly from
the eligible ones: all 698 files in a seeded random order, keeping the first N the oracle accepts.

**Model.** All responses are cached under `cache/llm/` keyed by a hash of the model and the exact
request; `--offline` replays them and fails on a miss. API keys are read from the environment at
call time and never stored.

## Limits

- **Bounded evidence.** 100 held-out inputs per function, drawn from a domain inferred from ten
  examples. A port can agree on all of them and still be wrong; the share of ports that pass the
  ten dataset tests but fail the held-out inputs shows how much a small test suite misses, and the
  same argument applies, more weakly, to 100.
- **The inferred domain is a guess.** Relations the ten tests do not show (a value must be prime, an
  array must be a permutation) are not respected; the oracle discards inputs with undefined
  behaviour, but an input with defined yet unintended behaviour still counts. Both sides then get
  the same input, so this tests equivalence over a wider domain than the author intended, not less.
- **Sanitizers are not complete.** Uninitialized reads are not caught on macOS (MemorySanitizer is
  Linux-only); the `-O0`/`-O2` cross-check catches some of them. `float`/`double` comparisons use a
  tolerance, so a port computing in `f64` where C++ used `float` may pass.
- **Time limits depend on the machine.** Which slow inputs are discarded depends on how busy the
  machine was. The committed pools make a replay exact; a fresh run on another machine may keep a
  slightly different set of inputs.
- **Small functions.** TransCoder-test functions are 5 to 40 lines of competitive-programming style
  C++. Nothing here says how the arms behave on real code with types, ownership and I/O.
- **One model.** See the results for which model ran and why.
- **The Rust signature is given.** Choosing a signature is part of real migration work; here it is
  fixed so that one driver can feed both programs.
- **Model output is run on this machine.** Ports run with a CPU-time limit and no extra
  sandboxing.

## Related work

- **TransCoder** (Rozière et al., 2020) introduced this test set and *computational accuracy*:
  a translation counts if it passes the ten unit tests. **TransCoder-ST** (Rozière et al., 2022)
  generated unit tests automatically to filter training data. diffport keeps the source program
  as oracle and asks how often ten tests are not enough.
- **VERT** (Yang et al., 2024) produces Rust with an LLM and checks it against an oracle compiled
  from the source via WebAssembly, with property-based testing and bounded model checking (Kani).
  diffport is the lighter, testing-only end of that design, and isolates the effect of each step.
- **FLOURINE** (Eniser et al., 2024) translates real-world C and Go code to Rust and checks
  equivalence by cross-language differential fuzzing, feeding counterexamples back to the model.
  diffport asks the narrower question of what static context and counterexamples each add, against
  compiler feedback alone, with paired intervals.
- **Lost in Translation** (Pan et al., ICSE 2024) catalogues the bugs LLMs introduce when
  translating code; the divergence kinds diffport records (wrong value, overflow panic, hang) are a
  coarse version of that taxonomy.
- **C2Rust** translates C to Rust mechanically, producing `unsafe` Rust that preserves semantics;
  LLM approaches aim at safe, idiomatic Rust and need a check like this one because they can be wrong.
- Differential testing itself goes back at least to McKeeman (1998).

## Development

```bash
pip install -e ".[dev]"
pytest -q && ruff check .        # the pipeline tests need clang++ and clippy-driver
```

To rerun the study from scratch (local model through Ollama, here `qwen2.5-coder:3b-instruct-q4_K_M`
with `num_ctx 8192`):

```bash
diffport fetch
diffport select                                   # screens all 698 files, writes data/selection.csv
diffport study --model ollama:diffport-qwen2.5-coder-3b --extra '{"seed": 0}' --max-tokens 1024 --n 150
```

Other providers: `--model gemini:<model>`, `groq:<model>` or `openrouter:<model>`, with the key in
`GEMINI_API_KEY`, `GROQ_API_KEY` or `OPENROUTER_API_KEY`.

MIT licence.
