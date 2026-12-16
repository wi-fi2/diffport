# diffport

[Live site](https://wi-fi2.github.io/diffport/)

**C++ to Rust translation by an LLM, checked against the C++ program itself.** diffport asks a
model to port a C++ function to Rust, gates the port on rustc and Clippy, and then runs the C++
and the Rust on the same random inputs and compares what they return and what they leave in the
caller's buffers. The C++ program is the oracle: no reference translation and no hand-written
tests are needed. Disagreements can go back to the model as counterexamples.

It is a small ablation study, not a product. On 150 TransCoder-test functions and one small local
model it measures what each step adds: a one-shot prompt, static context from clang's AST,
compiler-error repair, and counterexample repair. It also measures how often a port passes the
dataset's own ten unit tests yet behaves differently on other inputs.

Differential testing is bounded evidence, not proof. "Verified" below means "built, and agreed with
the C++ program on every one of its 140 inputs" (the dataset's tests, 30 feedback inputs and 100
held-out inputs), nothing stronger.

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
    X --> E[study<br/>verdicts on all pools,<br/>paired intervals]
```

## Try it in a minute

No API key and no model are needed: every LLM response of the study is in `cache/llm`, and the
exact inputs and C++ outputs are in the committed pools. You need clang++ and rustc 1.100.1 with
Clippy (`rustup toolchain install 1.100.1 -c clippy`; [`rust-toolchain.toml`](rust-toolchain.toml)
selects it). rustc's error messages become repair prompts, so another version changes the prompts
and misses the cache; `diffport study` checks the version before it starts.

```bash
pip install -e .
diffport study --offline --model ollama:diffport-qwen2.5-coder-3b --extra '{"seed": 0}' --max-tokens 1024 \
  --pools results/ollama--diffport-qwen2.5-coder-3b/pools.jsonl.gz --limit 10 --out /tmp/replay/runs.jsonl
diffport compare /tmp/replay/runs.jsonl results/ollama--diffport-qwen2.5-coder-3b/runs.jsonl --limit 10
```

This rebuilds and re-runs every Rust port for the first ten functions and checks that the replay
holds exactly the committed (function, arm) rows, with the same code, verdicts and pass counts. To test a port of your own against a TransCoder function:

```bash
diffport fetch                                   # sparse clone of the pinned dataset commit
diffport verify ~/.cache/diffport/codegen/data/transcoder_evaluation_gfg/cpp/ADD_1_TO_A_GIVEN_NUMBER.cpp my_port.rs
# dataset: 10/10 match
# feedback: 30/30 match
# eval: 100/100 match
# VERIFIED: matches C++ on every input of all three pools
```

## Results

**Setup.** 150 functions: the first 150 eligible files in a seeded random order (seed 0), skipping
a file whose `f_gold` repeats one already taken (see below). Model: `qwen2.5-coder:3b-instruct-q4_K_M`
(Ollama digest `f72c60cabf62`), served by Ollama 0.5.7 as `diffport-qwen2.5-coder-3b` (digest
`0e835c26f422`), the same weights (blob `sha256-4a188102...`) with `num_ctx` 8192; temperature 0,
seed 0, at most 1024 output tokens. [`summary.json`](results/ollama--diffport-qwen2.5-coder-3b/summary.json)
records these. K = 100 held-out inputs per function, 30 feedback inputs, at most 3 repair turns.
Toolchain: rustc and Clippy 1.100.1, Apple clang 21, macOS on Apple silicon.

The 1057 model calls of the five arms (the LLM calls column) are 546 distinct requests, each cached
in `cache/llm/`: the repair arms start from the context arm's response, both repair arms send the
same turn while a port does not compile, and the clang_facts prompt equals the context prompt for
the 98 functions whose context has no hand-written note. The prompt format changed twice while
the study ran (counterexamples ordered smallest first; compiler messages made independent of the
build directory), and after review the sample was deduplicated (one function replaced) and the
clang_facts arm added. Every new or changed request went to the same local model, so every
committed result comes from the final code, and an offline replay of all 150 functions, run
without a terminal, reproduces all 750 (function, arm) rows: code hashes, verdicts and pass counts.

| Arm | Verified (all 140 inputs) | 95% CI | Compiles (gate) | Passes the dataset tests | ...of those, diverge on held-out inputs | LLM calls |
|---|---|---|---|---|---|---|
| oneshot | 64/150 (42.7%) | 35.0-50.7% | 96/150 | 65/150 | 1/65 (1.5%, CI 0.3-8.2%) | 150 |
| clang_facts (side arm) | 74/150 (49.3%) | 41.4-57.3% | 97/150 | 75/150 | 1/75 (1.3%, CI 0.2-7.2%) | 150 |
| context | 76/150 (50.7%) | 42.7-58.6% | 100/150 | 77/150 | 1/77 (1.3%, CI 0.2-7.0%) | 150 |
| compile_repair | 89/150 (59.3%) | 51.3-66.9% | 122/150 | 91/150 | 2/91 (2.2%, CI 0.6-7.7%) | 263 |
| difftest_repair | 90/150 (60.0%) | 52.0-67.5% | 117/150 | 92/150 | 2/92 (2.2%, CI 0.6-7.6%) | 344 |

The three steps of the ladder, as one family of tests:

| Step | Change in verified share | Newcombe paired 95% CI | Gained | Lost | Exact McNemar p | Holm-adjusted p |
|---|---|---|---|---|---|---|
| oneshot -> context | +8.0 pts | +1.6 to +14.3 | 18 | 6 | 0.023 | 0.045 |
| context -> compile_repair | +8.7 pts | +4.0 to +13.2 | 13 | 0 | 0.00024 | 0.00073 |
| compile_repair -> difftest_repair | +0.7 pts | -1.2 to +2.6 | 1 | 0 | 1 | 1 |

Other comparisons, unadjusted:

| Comparison | Change in verified share | Newcombe paired 95% CI | Gained | Lost | Exact McNemar p |
|---|---|---|---|---|---|
| oneshot -> difftest_repair (whole ladder) | +17.3 pts | +10.3 to +24.0 | 29 | 3 | 2.6e-06 |
| oneshot -> clang_facts | +6.7 pts | +0.2 to +13.0 | 17 | 7 | 0.064 |
| clang_facts -> context (the hand-written notes) | +1.3 pts | -0.9 to +3.6 | 2 | 0 | 0.5 |

Raw per-port results are in [`results/ollama--diffport-qwen2.5-coder-3b/runs.jsonl`](results/ollama--diffport-qwen2.5-coder-3b/runs.jsonl)
(every port's code, gate report, and pass counts on each pool), the inputs and C++ outputs in
`pools.jsonl.gz` next to it, and every number below in `summary.json`.

What the numbers say:

- **The full ladder helps: 42.7% to 60.0% verified, +17.3 points (paired 95% CI +10.3 to +24.0).**
  Nearly all of it comes from static context (+8.0) and compiler-error repair (+8.7).
- **Compiler feedback is the clearest step.** Of the 50 context ports that did not compile,
  compile_repair made 22 compile, and 13 of those were verified. It only acts on ports that do not
  build, so it cannot lose a verified one (13 gained, 0 lost; Holm-adjusted p = 0.00073).
- **The gain from static context is suggestive, not established.** 18 ports gained and 6 lost
  (Holm-adjusted p = 0.045), and all 6 losses are ports that compiled one-shot and no longer
  compile with the context: the prompt changed, and a 3B model's output moves with it. Most of the
  gain does not need the hand-written library notes: the clang_facts arm, which drops them, reaches
  74 against the context arm's 76 (2 gained, 0 lost).
- **Counterexamples made no detectable difference for this model: +0.7 points, CI -1.2 to +2.6,
  1 gained, 0 lost, p = 1.** Of the 23 context ports that compiled but disagreed with C++ on the
  feedback inputs, 1 was verified after one counterexample turn, 18 still disagreed after three,
  and 4 stopped compiling. In 34 of those 67 turns the model sent back exactly the code it had been
  told was wrong. The one fix is the kind counterexamples should find: a factorial over
  `unsigned int`, which wraps in C++, panicked in Rust (`attempt to multiply with overflow` on
  `n = 89`, `n = 24`, `n = 22`) until the model switched to `wrapping_mul`. A repair conversation
  keeps its last port, not its best: in 7 of the 23 the final port is worse than the one it started
  from (the 4 that stopped compiling, and 3 that match fewer feedback inputs). This is a null result
  for a 3B model; it says nothing yet about larger models.
- **The ten dataset tests rarely let a wrong port through for this model: 1 of 65 one-shot ports that
  passed them diverged on held-out inputs (1.5%, CI 0.3 to 8.2%), and 2 of 92 after difftest repair.**
  Most wrong ports here are wrong on ordinary inputs. The exceptions are the instructive ones: a
  majority-element port that counts the whole slice instead of its first `n` elements passes all 10
  dataset tests and all 30 feedback inputs and fails 4 of the 100 held-out ones, which also shows
  that 30 random inputs are not enough either.
- **Held-out inputs alone are not enough either.** The one-shot port of `PERFECT_REVERSIBLE_STRING`
  computes `s.len() - 1` and panics on the dataset's empty string, yet matches all 100 held-out
  inputs: the held-out pool is deduplicated against the dataset's tests, so the empty string can
  never be held out. Scored on the held-out pool alone, as in the first version of this study, it
  counted as verified. Verified now requires all three pools; the sensitivity table in `summary.md`
  shows this is the only port the definition changes (one-shot 65 to 64).
- **No port used `unsafe`.** Non-gating warnings in the model's code, counted over the ports that
  built: 42 Clippy lints and 17 rustc warnings across the 96 one-shot ports, 52 and 25 across the
  117 difftest-repair ports.

**The dataset itself.** Of the 698 C++ programs, 15 are out of scope (2-D containers, GCC-only
variable-length array initializers that clang rejects, and similar), 3 yield too few valid random
inputs, and **118 are dropped as noisy: the gold function has undefined behaviour on its own dataset
tests** (a sanitizer report, or `-O0` and `-O2` builds that disagree). Signed integer overflow alone
accounts for 61 of them and out-of-bounds memory access for 32 (`PANGRAM_CHECKING`, for one, indexes
an array with a variable left uninitialized for non-letter characters). A translation scored
against such a test inherits whatever the C++ compiler happened to do. The full list with reasons
is in [`data/selection.csv`](data/selection.csv).

The dataset also repeats itself: 10 groups of files, 22 files in all, have the same `f_gold` once
comments and whitespace are removed, and 8 of the 562 eligible files repeat another eligible one
(the `same_source_as` column). The first version of this study sampled both `TAIL_RECURSION` and
`C_PROGRAM_FACTORIAL_NUMBER`, one function scored twice, and they were the only two ports that
difftest_repair verified and compile_repair did not. Sampling now skips repeats; the duplicate was
replaced by the next eligible file in the seeded order, `FIND_MINIMUM_DIFFERENCE_PAIR_1`.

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
fixed per function. Because the pools are disjoint, an input the dataset already has (an empty
string, say) is never generated; that is one reason a port counts as verified only when it matches
on all three pools, 140 inputs.

**Integer overflow and other undefined behaviour.**

| What happens on an input | Treatment |
|---|---|
| C++ signed overflow, out-of-bounds access, bad shift, division by zero, out-of-range float-to-int (sanitizer report) | No defined behaviour to match: the input is discarded and counted. If a dataset test does this, the function is dropped as noisy. |
| C++ unsigned arithmetic wraps | Defined, so kept. Rust is built with `overflow-checks=on`; a port that panics where C++ wraps diverges. |
| `-O0` and `-O2` builds disagree | Undefined behaviour the sanitizers missed (an uninitialized read, say): discarded. |
| C++ does not finish (5 s per input, one 10-30 s retry) | Discarded. |
| Rust panics (overflow, index out of bounds) or hangs where C++ finished | Divergence. A hang is no output within 5 s; the first three such inputs of a port get one 30 s retry. |
| Floating-point results | Equal within relative 1e-6 (absolute 1e-9); NaN equals NaN. |
| The function prints | Ignored: only the return value and the caller-visible arguments are compared. |

**What is compared.** The return value, and the final contents of every argument the caller can see
change: arrays (`&mut [T]`), and vectors and strings passed by non-const reference. The Rust
signature is fixed by diffport from the C++ one (`int arr[]` to `&mut [i32]`, `long` to `i64`,
`unsigned` to `u32`, `char` to `u8`, `const vector<int>&` to `&[i32]`, `string&` to `&mut String`)
and given to the model, so both sides can be driven by one input format.

**Gate.** The port, with a driver appended, must build under `clippy-driver -D clippy::correctness`
(Clippy's group of lints for code that is outright wrong). Other warnings in the model's code are
recorded, not gated, with Clippy lints and rustc's own warnings counted apart. clippy-driver runs
with stdin closed and `--diagnostic-width=140`, so the error text that goes into a repair prompt
does not depend on the terminal.

**Static context.** TransCoder-test functions are self-contained: none calls a helper or uses a type
defined in its file. So the context arm cannot add other code; it adds what C++ leaves implicit and
Rust makes explicit, read from clang's typed AST: the type of every variable with its Rust
counterpart, implicit conversions (`num[i]`: char to int, `k`: int to size_t), the overload clang
resolved for each library call (`abs: int (int)`, `pow: double (double, double)`), macro constants
with values (`INT_MAX = 2147483647`), and arithmetic on unsigned types, which wraps.

Not all of it is read from the AST. The Rust counterpart of each type comes from diffport's fixed
type map; the section headings carry fixed advice ("Rust needs an explicit `as`", "use wrapping_*
in Rust where it can wrap"); and 31 common library functions carry a hand-written note
(`LIB_NOTES` in [`context.py`](src/diffport/context.py): `pow` "takes and returns double; casting
the result back to an integer truncates", `__builtin_popcount` "u32::count_ones", ...). Notes
appear in the context of 52 of the 150 functions. The `clang_facts` arm removes the notes, to see
how much of the context arm's effect needs that curated knowledge.

**Arms.** Each is one step on from the one before.

| Arm | What the model gets |
|---|---|
| `oneshot` | the C++ function and the required Rust signature |
| `clang_facts` | side arm: the same plus the static context without the hand-written library notes |
| `context` | the same plus the static context, notes included |
| `compile_repair` | the `context` port, then up to 3 turns showing rustc/Clippy errors |
| `difftest_repair` | the `context` port, then up to 3 turns showing compiler errors or, once it builds, the 3 smallest feedback-pool inputs where it disagrees with C++ (input, C++ result, Rust result or panic message) |

Both repair arms get the same turn budget, so their difference is what the counterexamples add.
A repair arm keeps the port from its last turn, not the best one it produced. Every arm is scored
on all three pools; the held-out pool is the one repair never sees, and the sensitivity table in
[`summary.md`](results/ollama--diffport-qwen2.5-coder-3b/summary.md) gives the counts on the
held-out pool alone and on the dataset tests plus the held-out pool.

**Statistics.** Per-arm shares with Wilson 95% intervals. Arm-to-arm differences are paired:
Newcombe's hybrid score interval for the difference of paired proportions (Newcombe 1998, method
10, with his correction to the correlation; the interval Fagerland, Lydersen and Laake 2014 call
the Newcombe hybrid score interval), and an exact McNemar test on the discordant pairs. The three
steps of the ladder are one family, and their p-values are Holm-adjusted; the whole-ladder and
side-arm comparisons are reported unadjusted. Functions are the first N eligible files in a seeded
random order of all 698, skipping a file whose `f_gold` (comments and whitespace removed) repeats
one already taken. Each file is equally likely to come early, so a function that appears in several
files is slightly more likely to be drawn than one that appears once.

**Model.** All responses are cached under `cache/llm/` keyed by a hash of the model and the exact
request; `--offline` replays them and fails on a miss, and `diffport compare` fails unless the
replay has exactly the committed (function, arm) rows with no errors. For a local Ollama model the
run summary records the server version, model digest, weights blob and `num_ctx`. API keys are read
from the environment at call time and never stored.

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
  slightly different set of inputs. On the Rust side a hang counts as a divergence, so a port that
  is correct but slow (more than 5 s on an input, 30 s on retry) fails. 2 of the 750 ports time
  out on held-out inputs, both for `PRODUCT_MAXIMUM_FIRST_ARRAY_MINIMUM_SECOND_1`: the
  compile_repair port on all 100, the difftest_repair port on 78 (and gives wrong values on 16).
- **Undefined behaviour is excluded, and with it the hardest cases.** Inputs on which the C++ has
  undefined behaviour are discarded, and functions whose own tests have it are dropped (118 of 698).
  That removes signed overflow, where C++ and Rust semantics differ most: no port is ever tested on
  an input where `int` arithmetic overflows. Unsigned wrap-around, which is defined, is kept.
- **Small functions.** The 150 functions are 3 to 42 lines of competitive-programming style C++.
  Nothing here says how the arms behave on real code with types, ownership and I/O.
- **One small model.** The study ran on one 3B model, quantized, on a laptop. How the arms compare
  for a stronger model is open, and the counterexample result in particular may not carry over.
  Rerunning with `--model gemini:...` or `groq:...` needs only a key.
- **Repair keeps the last port.** A conversation can make a port worse (7 of the 23 counterexample
  conversations did); keeping the best port seen would need a selection rule, which the study does
  not use.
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

To rerun the study from scratch with the same local model (Ollama, `qwen2.5-coder:3b-instruct-q4_K_M`
with `num_ctx 8192`; a model built this way has the study's weights, though its own digest may
differ from the one recorded):

```bash
ollama pull qwen2.5-coder:3b-instruct-q4_K_M
printf 'FROM qwen2.5-coder:3b-instruct-q4_K_M\nPARAMETER num_ctx 8192\n' > Modelfile
ollama create diffport-qwen2.5-coder-3b -f Modelfile
diffport fetch
diffport select                                   # screens all 698 files, writes data/selection.csv
diffport study --model ollama:diffport-qwen2.5-coder-3b --extra '{"seed": 0}' --max-tokens 1024 --n 150
```

Other providers: `--model gemini:<model>`, `groq:<model>` or `openrouter:<model>`, with the key in
`GEMINI_API_KEY`, `GROQ_API_KEY` or `OPENROUTER_API_KEY`.

## Licence and attribution

The code is MIT-licensed ([`LICENSE`](LICENSE)). The data is not: TransCoder-test comes from
[facebookresearch/CodeGen](https://github.com/facebookresearch/CodeGen) (Rozière et al., 2020),
built from GeeksforGeeks programs, and CodeGen releases `data/transcoder_evaluation_gfg` under
[CC BY-SA 2.0](https://creativecommons.org/licenses/by-sa/2.0/). The committed files that quote or
derive from it (the input pools, the per-port results and summaries, the model requests and
responses in `cache/llm/`, `data/selection.csv` and the test fixtures) are distributed under
CC BY-SA 2.0; [`DATA_LICENSE`](DATA_LICENSE) lists them and [`NOTICE`](NOTICE) gives the attribution.
