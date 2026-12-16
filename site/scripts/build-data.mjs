// Reads the committed study results and writes the trimmed JSON the page renders. Every number on the
// page comes from the files written here. The build fails if a source file is missing.
import { readFileSync, writeFileSync, mkdirSync, existsSync, rmSync } from "node:fs";
import { gunzipSync } from "node:zlib";
import { execSync } from "node:child_process";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const here = dirname(fileURLToPath(import.meta.url));
const repo = join(here, "..", "..");
const out = join(here, "..", "public", "data");
const gen = join(here, "..", ".gen");
rmSync(out, { recursive: true, force: true });
mkdirSync(join(out, "fn"), { recursive: true });
mkdirSync(gen, { recursive: true });

const REPO_URL = "https://github.com/wi-fi2/diffport";
const RES = "results/ollama--diffport-qwen2.5-coder-3b";
const F = {
  summary: `${RES}/summary.json`,
  runs: `${RES}/runs.jsonl`,
  pools: `${RES}/pools.jsonl.gz`,
  selection: "data/selection.csv",
};
function read(rel) {
  const p = join(repo, rel);
  if (!existsSync(p)) {
    console.error(`build-data: missing source file ${rel}`);
    process.exit(1);
  }
  return readFileSync(p);
}

let sha = process.env.GITHUB_SHA;
if (!sha) {
  try {
    sha = execSync("git rev-parse HEAD", { cwd: repo }).toString().trim();
  } catch {
    console.error("build-data: cannot determine the commit SHA");
    process.exit(1);
  }
}
const short = sha.slice(0, 7);
const sources = Object.fromEntries(Object.entries(F).map(([k, rel]) => [k, { path: rel, url: `${REPO_URL}/blob/${sha}/${rel}` }]));

const summary = JSON.parse(read(F.summary).toString("utf8"));
const runs = read(F.runs).toString("utf8").trim().split("\n").map((l) => JSON.parse(l));
const pools = gunzipSync(read(F.pools)).toString("utf8").trim().split("\n").map((l) => JSON.parse(l));
const selection = parseCsv(read(F.selection).toString("utf8"));

function parseCsv(text) {
  const rows = [];
  let row = [], field = "", q = false;
  for (let i = 0; i < text.length; i++) {
    const c = text[i];
    if (q) {
      if (c === '"' && text[i + 1] === '"') { field += '"'; i++; }
      else if (c === '"') q = false;
      else field += c;
    } else if (c === '"') q = true;
    else if (c === ",") { row.push(field); field = ""; }
    else if (c === "\n") { row.push(field); rows.push(row); row = []; field = ""; }
    else if (c !== "\r") field += c;
  }
  if (field || row.length) { row.push(field); rows.push(row); }
  const [head, ...body] = rows;
  return body.map((r) => Object.fromEntries(head.map((h, i) => [h, r[i] ?? ""])));
}

// The repo's summary.md rounds shares to one decimal; the page does the same.
const pct = (x) => (x * 100).toFixed(1);
const pts = (x) => `${x >= 0 ? "+" : "−"}${Math.abs(x * 100).toFixed(1)}`;
function pfmt(p) {
  if (p >= 1) return "1";
  if (p < 1e-4) {
    const [m, e] = p.toExponential(1).split("e");
    const sup = { "-": "⁻", "0": "⁰", "1": "¹", "2": "²", "3": "³", "4": "⁴", "5": "⁵", "6": "⁶", "7": "⁷", "8": "⁸", "9": "⁹" };
    return `${m} × 10${[...e.replace("+", "")].map((c) => sup[c]).join("")}`;
  }
  return String(Number(p.toPrecision(2)));
}

const ARMS = ["oneshot", "clang_facts", "context", "compile_repair", "difftest_repair"];
const N = summary.n_functions;
const arms = ARMS.map((a) => {
  const s = summary.arms[a];
  return {
    arm: a, verified: s.verified, rate: s.verified_rate, ci: s.verified_ci, gate: s.gate_pass, dataset_all_pass: s.dataset_all_pass,
    diverge: s.dataset_pass_but_diverges_on_held_out, diverge_ci: s.dataset_pass_but_diverges_on_held_out_ci, llm_calls: s.llm_calls,
    warnings: s.warnings_in_built_ports, unsafe: s.unsafe,
    fmt: { rate: pct(s.verified_rate), ci: `${pct(s.verified_ci[0])}–${pct(s.verified_ci[1])}%`, diverge: `${s.dataset_pass_but_diverges_on_held_out}/${s.dataset_all_pass}`, diverge_pct: pct(s.dataset_pass_but_diverges_on_held_out / s.dataset_all_pass), diverge_ci: `${pct(s.dataset_pass_but_diverges_on_held_out_ci[0])}–${pct(s.dataset_pass_but_diverges_on_held_out_ci[1])}%` },
  };
});
const cmp = (c, holm) => ({
  from: c.from, to: c.to, diff: c.diff, ci: c.ci, gained: c.gained, lost: c.lost, p: c.mcnemar_p, holm: holm ? c.holm_p : null,
  fmt: { diff: pts(c.diff), ci: `${pts(c.ci[0])} to ${pts(c.ci[1])}`, p: pfmt(c.mcnemar_p), holm: holm ? pfmt(c.holm_p) : "" },
});
const ladder = summary.comparisons.map((c) => cmp(c, true));
const other = summary.other_comparisons.map((c) => cmp(c, false));
const A = Object.fromEntries(arms.map((a) => [a.arm, a]));
const whole = other.find((c) => c.from === "oneshot" && c.to === "difftest_repair");
const dr = summary.repair.difftest_repair;
const cr = summary.repair.compile_repair;

// The dataset screen.
const total = selection.length;
const byStatus = {};
for (const r of selection) byStatus[r.status] = (byStatus[r.status] ?? 0) + 1;
const noisy = selection.filter((r) => r.reason.startsWith("dataset tests invalid on the gold program"));
const noisyKinds = {};
for (const r of noisy) {
  const m = r.reason.match(/gold program: ([^(]+?) \(\d+\)/);
  const k = m ? m[1].trim() : "other";
  noisyKinds[k] = (noisyKinds[k] ?? 0) + 1;
}
const noisyList = Object.entries(noisyKinds).sort((a, b) => b[1] - a[1]).map(([kind, n]) => ({ kind, n }));
// Duplicates: files whose f_gold repeats another's, grouped.
const parent = new Map();
const findp = (x) => { while (parent.get(x) !== x) x = parent.get(x); return x; };
const add = (x) => { if (!parent.has(x)) parent.set(x, x); };
for (const r of selection) {
  if (!r.same_source_as) continue;
  add(r.name);
  for (const o of r.same_source_as.split(/\s+/).filter(Boolean)) { add(o); parent.set(findp(o), findp(r.name)); }
}
const dupFiles = parent.size;
const dupGroups = new Set([...parent.keys()].map(findp)).size;

// Pre-tokenise code at build time; the page has no highlighter.
const KW = {
  cpp: new Set("if else for while do return break continue switch case default const static unsigned signed struct class sizeof true false new delete using namespace auto".split(" ")),
  rust: new Set("fn let mut if else for while loop return break continue match in as const static struct impl pub use mod true false where ref move unsafe self Self".split(" ")),
};
const TY = {
  cpp: new Set("int long short char bool float double void string vector size_t".split(" ")),
  rust: new Set("i8 i16 i32 i64 i128 isize u8 u16 u32 u64 u128 usize f32 f64 bool char str String Vec Option Some None Ok Err".split(" ")),
};
function tokenize(code, lang) {
  const re = /(\/\/[^\n]*|\/\*[\s\S]*?\*\/)|("(?:\\.|[^"\\])*")|('(?:\\.|[^'\\])')|(\b\d[\w.]*)|([A-Za-z_]\w*!?)|(\s+)|([^\sA-Za-z_\d])/g;
  const toks = [];
  let m;
  const push = (cls, text) => {
    const last = toks[toks.length - 1];
    if (!cls && typeof last === "string") toks[toks.length - 1] = last + text;
    else toks.push(cls ? [cls, text] : text);
  };
  while ((m = re.exec(code))) {
    if (m[1]) push("c", m[1]);
    else if (m[2] || m[3]) push("s", m[0]);
    else if (m[4]) push("n", m[4]);
    else if (m[5]) {
      const w = m[5];
      if (w.endsWith("!")) push("m", w);
      else if (KW[lang].has(w)) push("k", w);
      else if (TY[lang].has(w)) push("t", w);
      else if (/^\s*\(/.test(code.slice(re.lastIndex))) push("f", w);
      else push("", w);
    } else push("", m[0]);
  }
  return toks;
}

// Per-function files, loaded lazily by the port browser.
const poolByName = new Map(pools.map((p) => [p.case.name, p]));
const byCase = new Map();
for (const r of runs) {
  if (!byCase.has(r.case)) byCase.set(r.case, {});
  byCase.get(r.case)[r.arm] = r;
}
if (byCase.size !== N) {
  console.error(`build-data: runs.jsonl has ${byCase.size} functions, summary says ${N}`);
  process.exit(1);
}
const index = [];
const POOLS = [["dataset", "dataset tests"], ["feedback", "feedback inputs"], ["eval", "held-out inputs"]];
for (const [name, armRows] of byCase) {
  const p = poolByName.get(name);
  if (!p) {
    console.error(`build-data: no pool for ${name}`);
    process.exit(1);
  }
  const fn = {
    name,
    cpp: tokenize(p.case.source, "cpp"),
    params: p.case.params.map(([n, t]) => [n, t[1], t[0]]),
    ret: p.case.ret ? p.case.ret[1] : "void",
    pools: Object.fromEntries(POOLS.map(([k]) => [k, { rows: p.oracle[k].rows, outs: p.oracle[k].outs }])),
    arms: Object.fromEntries(ARMS.map((a) => {
      const r = armRows[a];
      if (!r) {
        console.error(`build-data: ${name} has no ${a} row`);
        process.exit(1);
      }
      return [a, {
        gate: r.gate, n_errors: r.n_errors, turns: r.turns, llm_calls: r.llm_calls, verified: r.verified,
        pass: { dataset: [r.dataset_pass, r.dataset_total], feedback: [r.feedback_pass, r.feedback_total], eval: [r.eval_pass, r.eval_total] },
        kinds: r.eval_divergence_kinds, warnings: [r.n_clippy_warnings, r.n_rustc_warnings], unsafe: r.unsafe,
        code_sha: r.code_sha, rust: tokenize(r.code, "rust"),
      }];
    })),
  };
  for (const [k] of POOLS) {
    if (fn.pools[k].rows.length !== fn.arms.oneshot.pass[k][1] && fn.arms.oneshot.pass[k][1] !== 0) {
      // Totals are recorded only for ports that built; check them against the pool where they exist.
      const built = ARMS.map((a) => fn.arms[a]).find((x) => x.gate);
      if (built && built.pass[k][1] !== fn.pools[k].rows.length) {
        console.error(`build-data: ${name} ${k} pool has ${fn.pools[k].rows.length} inputs, runs say ${built.pass[k][1]}`);
        process.exit(1);
      }
    }
  }
  writeFileSync(join(out, "fn", `${name}.json`), JSON.stringify(fn));
  index.push({ name, v: ARMS.map((a) => (armRows[a].verified ? 1 : armRows[a].gate ? 0 : -1)) });
}
index.sort((a, b) => a.name.localeCompare(b.name));

// The instructive cases the README names, checked against the data so the notes stay true.
const featured = [
  { name: "TAIL_RECURSION", arm: "difftest_repair", note: "An unsigned factorial: it wraps in C++ and panicked on overflow in Rust until a counterexample turn led the model to wrapping_mul. The one port that counterexamples fixed." },
  { name: "PERFECT_REVERSIBLE_STRING", arm: "oneshot", note: "The one-shot port panics on the dataset's empty string yet matches every held-out input, which can never contain the empty string. Only the three-pool definition of verified catches it." },
  { name: "CHECK_ARRAY_MAJORITY_ELEMENT", arm: "difftest_repair", note: "Counts the whole slice instead of its first n elements. Passes all ten dataset tests and all feedback inputs, then fails held-out inputs." },
];
for (const f of featured) {
  const r = byCase.get(f.name);
  if (!r) { console.error(`build-data: featured case ${f.name} missing`); process.exit(1); }
}
const tr = byCase.get("TAIL_RECURSION");
if (!(tr.difftest_repair.verified && !tr.compile_repair.verified && /wrapping_mul/.test(tr.difftest_repair.code))) { console.error("build-data: TAIL_RECURSION note no longer holds"); process.exit(1); }
const prs = byCase.get("PERFECT_REVERSIBLE_STRING").oneshot;
if (!(prs.eval_pass === prs.eval_total && prs.dataset_pass < prs.dataset_total)) { console.error("build-data: PERFECT_REVERSIBLE_STRING note no longer holds"); process.exit(1); }
const maj = byCase.get("CHECK_ARRAY_MAJORITY_ELEMENT").difftest_repair;
if (!(maj.dataset_pass === maj.dataset_total && maj.feedback_pass === maj.feedback_total && maj.eval_pass < maj.eval_total)) { console.error("build-data: majority-element note no longer holds"); process.exit(1); }

const run = summary.run;
const fmt = {
  sha: short, n: N, k_eval: run.k_eval, k_feedback: run.k_feedback, k_dataset: pools[0].oracle.dataset.rows.length, inputs: pools[0].oracle.dataset.rows.length + run.k_feedback + run.k_eval,
  from: A.oneshot.fmt.rate, to: A.difftest_repair.fmt.rate,
  whole_diff: whole.fmt.diff, whole_ci: whole.fmt.ci, whole_p: whole.fmt.p, whole_gained: whole.gained, whole_lost: whole.lost,
  model: run.model_server.model.replace(/:latest$/, ""), params: run.model_server.parameter_size, quant: run.model_server.quantization, server: run.model_server.server,
  rustc: run.toolchain.rustc.split(" ")[1], distinct: run.distinct_requests,
  calls: arms.reduce((s, a) => s + a.llm_calls, 0),
  total: total, noisy: noisy.length, unsupported: byStatus.unsupported ?? 0, eligible: byStatus.eligible ?? 0,
  noisy_top_kind: noisyList[0].kind, noisy_top_n: noisyList[0].n,
  dup_files: dupFiles, dup_groups: dupGroups,
  cr_notbuild: cr.context_ports_not_building, cr_nowbuild: cr.of_those_now_build, cr_verified: cr.of_those_verified,
  dr_diverging: dr.context_ports_building_but_diverging_on_feedback, dr_fixed: dr.of_those_verified_after, dr_still: dr.of_those_still_diverging_on_feedback,
  dr_stopped: dr.of_those_stopped_building, dr_turns: dr.of_those_turns, dr_unchanged: dr.of_those_unchanged_turns, dr_worse: dr.final_port_worse_than_context_port,
  step3_diff: ladder[2].fmt.diff, step3_ci: ladder[2].fmt.ci, step3_p: ladder[2].fmt.p, step3_gained: ladder[2].gained, step3_lost: ladder[2].lost,
  oneshot_div: A.oneshot.fmt.diverge, oneshot_div_pct: A.oneshot.fmt.diverge_pct, oneshot_div_ci: A.oneshot.fmt.diverge_ci,
  dr_div: A.difftest_repair.fmt.diverge,
  unsafe_total: arms.reduce((s, a) => s + a.unsafe, 0),
};

writeFileSync(join(out, "summary.json"), JSON.stringify({ sha, short, repo: REPO_URL, sources, fmt, arms, ladder, other, noisy: noisyList, sensitivity: summary.sensitivity, featured }));
writeFileSync(join(out, "index.json"), JSON.stringify({ arms: ARMS, functions: index, featured }));

// Hero figure: the ladder of verified shares with 95% intervals, drawn at build time so the hero
// needs no JavaScript.
function ladderSvg() {
  const W = 520, H = 400, L = 50, R = 10, T = 20, B = 78;
  const yMin = 0.2, yMax = 0.8;
  const sy = (v) => T + (1 - (v - yMin) / (yMax - yMin)) * (H - T - B);
  const step = (W - L - R) / arms.length;
  const sx = (i) => L + step * (i + 0.5);
  let s = `<svg class="ladder-svg" viewBox="0 0 ${W} ${H}" role="img" aria-labelledby="lad-t lad-d"><title id="lad-t">Share of ${N} functions verified, by arm, with 95% intervals</title><desc id="lad-d">${arms.map((a) => `${a.arm}: ${a.verified} of ${N}, ${a.fmt.rate}%, interval ${a.fmt.ci}`).join("; ")}</desc>`;
  for (const v of [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]) s += `<line class="lg" x1="${L}" x2="${W - R}" y1="${sy(v)}" y2="${sy(v)}"/><text class="lt" x="${L - 8}" y="${sy(v) + 5}" text-anchor="end">${Math.round(v * 100)}%</text>`;
  const main = arms.filter((a) => a.arm !== "clang_facts");
  s += `<polyline class="lline" points="${main.map((a) => `${sx(arms.indexOf(a))},${sy(a.rate)}`).join(" ")}"/>`;
  arms.forEach((a, i) => {
    const x = sx(i), side = a.arm === "clang_facts";
    s += `<line class="lci" x1="${x}" x2="${x}" y1="${sy(a.ci[0])}" y2="${sy(a.ci[1])}"/><line class="lci" x1="${x - 9}" x2="${x + 9}" y1="${sy(a.ci[0])}" y2="${sy(a.ci[0])}"/><line class="lci" x1="${x - 9}" x2="${x + 9}" y1="${sy(a.ci[1])}" y2="${sy(a.ci[1])}"/>`;
    s += `<circle class="lpt${side ? " side" : ""}" cx="${x}" cy="${sy(a.rate)}" r="7"/>`;
    s += `<text class="lv" x="${x}" y="${sy(a.ci[1]) - 10}" text-anchor="middle">${a.fmt.rate}%</text>`;
    const [w1, w2] = a.arm.split("_");
    s += `<text class="la" x="${x}" y="${H - B + 26}" text-anchor="middle">${w1}</text>`;
    if (w2) s += `<text class="la" x="${x}" y="${H - B + 44}" text-anchor="middle">${w2}</text>`;
    if (side) s += `<text class="lt" x="${x}" y="${H - B + 64}" text-anchor="middle">side arm</text>`;
  });
  return s + `</svg>`;
}
writeFileSync(join(gen, "ladder.svg"), ladderSvg());
console.log(`build-data: ${index.length} functions, results @ ${short}`);
console.log(fmt, noisyList);
