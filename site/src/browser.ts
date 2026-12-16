import { getJSON, el, esc, id, table, type Fn, type Index, type Summary, type Tok } from "./data";

type PoolKey = "dataset" | "feedback" | "eval";
const POOLS: [PoolKey, string][] = [["dataset", "dataset tests"], ["feedback", "feedback inputs"], ["eval", "held-out inputs"]];
const ARM_NOTE: Record<string, string> = {
  oneshot: "the C++ and the required Rust signature",
  clang_facts: "plus clang's static context, without the hand-written library notes",
  context: "plus clang's static context, notes included",
  compile_repair: "the context port, then up to 3 turns of compiler errors",
  difftest_repair: "the context port, then up to 3 turns of compiler errors or counterexamples",
};

function code(toks: Tok[]) {
  return toks.map((t) => (typeof t === "string" ? esc(t) : `<span class="tk-${t[0]}">${esc(t[1])}</span>`)).join("");
}

function show(v: unknown): string {
  if (Array.isArray(v)) {
    const head = v.slice(0, 40).map((x) => JSON.stringify(x)).join(", ");
    return `[${head}${v.length > 40 ? `, … ${v.length} values` : ""}]`;
  }
  return JSON.stringify(v);
}

type State = "agree" | "diverge" | "partial" | "none";

export async function mount(host: HTMLElement) {
  const [idx, sum] = await Promise.all([getJSON<Index>("index.json"), getJSON<Summary>("summary.json")]);
  host.innerHTML = "";
  const featured = new Map(idx.featured.map((f) => [f.name, f]));
  const order = [...idx.featured.map((f) => f.name), ...idx.functions.map((f) => f.name).filter((n) => !featured.has(n))];

  const pick = el("div", { class: "pick" });
  const selId = id("fn");
  const lab = el("label", { for: selId }, "Function");
  const sel = el("select", { id: selId });
  const verifiedCount = (n: string) => idx.functions.find((f) => f.name === n)!.v.filter((x) => x === 1).length;
  sel.innerHTML =
    `<optgroup label="Instructive cases from the README">${idx.featured.map((f) => `<option value="${f.name}">${f.name}</option>`).join("")}</optgroup>` +
    `<optgroup label="All ${idx.functions.length} functions (verified arms of ${idx.arms.length})">${idx.functions.map((f) => `<option value="${f.name}">${f.name} · ${verifiedCount(f.name)}/${idx.arms.length}</option>`).join("")}</optgroup>`;
  lab.appendChild(sel);
  const prevF = el("button", { class: "btn", type: "button" }, "Previous function");
  const nextF = el("button", { class: "btn", type: "button" }, "Next function");
  pick.append(lab, prevF, nextF);

  const note = el("p", { class: "feature-note" });
  const armBar = el("div", { class: "arms", role: "group", "aria-label": "Arm" });
  const armNote = el("p", { class: "note", style: "margin:8px 0 0;font-size:0.9rem" });
  const verdict = el("p", { class: "verdict", "aria-live": "polite" });
  const codes = el("div", { class: "codes" });
  const gridBox = el("div", { class: "agree-grid" });
  const status = el("div", { class: "table-wrap" });
  host.append(pick, note, armBar, armNote, verdict, codes, gridBox);
  const statusHead = el("h4", { style: "font:600 1rem var(--serif);margin:22px 0 0" }, "All arms for this function");
  host.append(statusHead, status);

  let fn: Fn | null = null;
  let arm = "";
  let selPool: PoolKey = "eval";
  let selIdx = 0;
  let filled = false;

  async function loadFn(name: string, preferArm?: string) {
    sel.value = name;
    const i = order.indexOf(name);
    prevF.disabled = i <= 0;
    nextF.disabled = i >= order.length - 1;
    verdict.textContent = "Loading…";
    fn = await getJSON<Fn>(`fn/${name}.json`);
    const f = featured.get(name);
    note.hidden = !f;
    if (f) note.textContent = f.note;
    arm = preferArm ?? f?.arm ?? arm ?? "oneshot";
    if (!fn.arms[arm]) arm = "oneshot";
    renderArms();
    renderStatus();
    render();
  }

  function renderArms() {
    armBar.innerHTML = idx.arms.map((a) => {
      const r = fn!.arms[a];
      const mark = r.verified ? `<span class="st ok" aria-label="verified">✓</span>` : r.gate ? `<span class="st bad" aria-label="not verified">✗</span>` : `<span class="st" aria-label="did not build">–</span>`;
      return `<button type="button" class="btn" data-arm="${a}" aria-pressed="${a === arm}">${a}${mark}</button>`;
    }).join("");
  }

  function poolState(k: PoolKey): State {
    const r = fn!.arms[arm];
    if (!r.gate) return "none";
    const [p, t] = r.pass[k];
    if (t === 0) return "none";
    return p === t ? "agree" : p === 0 ? "diverge" : "partial";
  }

  function rustLine(k: PoolKey): string {
    const r = fn!.arms[arm];
    if (!r.gate) return `the port did not build (${r.n_errors} error${r.n_errors === 1 ? "" : "s"}), so nothing ran`;
    const [p, t] = r.pass[k];
    const st = poolState(k);
    if (st === "agree") return `<span class="ok">matched the C++</span>`;
    if (st === "diverge") {
      let how = "";
      if (k === "eval") {
        const kinds = Object.entries(r.kinds);
        if (kinds.length === 1 && kinds[0][1] === t) how = kinds[0][0] === "panic" ? ": the Rust panicked" : kinds[0][0] === "timeout" ? ": the Rust timed out" : ": the Rust returned a different value";
      }
      return `<span class="bad">disagreed with the C++ on every input of this pool${how}</span>. The Rust output is not recorded per input.`;
    }
    return `${p} of ${t} inputs in this pool matched. Which ones is not recorded, so this input is shown striped.`;
  }

  function render() {
    const r = fn!.arms[arm];
    armBar.querySelectorAll("button").forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.arm === arm)));
    armNote.textContent = `${arm}: ${ARM_NOTE[arm]}.`;
    const pools = POOLS.map(([k, label]) => `${label} ${r.pass[k][0]}/${r.pass[k][1]}`).join(", ");
    verdict.innerHTML = r.verified
      ? `<b class="ok">Verified.</b> The ${arm} port built and matched the C++ on every input: ${pools}.`
      : r.gate
        ? `<b class="bad">Not verified.</b> The ${arm} port built but disagreed: ${pools}.${r.turns ? ` ${r.turns} repair turn${r.turns > 1 ? "s" : ""}.` : ""}`
        : `<b>Did not build.</b> The ${arm} port failed the rustc and Clippy gate with ${r.n_errors} error${r.n_errors === 1 ? "" : "s"}.`;
    const params = fn!.params.map(([n, t]) => `${n}: ${t}`).join(", ");
    codes.innerHTML =
      `<div class="pane cpp"><h4>C++ · ${esc(fn!.ret)} f_gold(${esc(params)})</h4><pre tabindex="0" aria-label="C++ source"><code>${code(fn!.cpp)}</code></pre></div>` +
      `<div class="pane rs"><h4>Rust · ${arm} · ${r.code_sha}</h4><pre tabindex="0" aria-label="Rust port, ${arm} arm"><code>${code(r.rust)}</code></pre></div>`;
    renderGrid();
  }

  function renderGrid() {
    const r = fn!.arms[arm];
    let h = `<h4>Agreement on all ${POOLS.reduce((s, [k]) => s + fn!.pools[k].rows.length, 0)} inputs</h4>`;
    h += `<div class="grid-legend"><span><i class="cell agree"></i>matched</span><span><i class="cell diverge"></i>disagreed</span><span><i class="cell partial"></i>pool partly matched, per-input result not recorded</span><span><i class="cell none"></i>not run</span></div>`;
    for (const [k, label] of POOLS) {
      const n = fn!.pools[k].rows.length;
      const st = poolState(k);
      const cells = Array.from({ length: n }, (_, i) => `<i class="cell ${st}${k === selPool && i === selIdx ? " sel" : ""}" data-pool="${k}" data-i="${i}"></i>`).join("");
      const count = r.gate ? `${r.pass[k][0]}/${r.pass[k][1]} matched` : "not run";
      h += `<div class="pool"><div class="pool-label"><b>${label}</b>${count}</div><div class="cells" tabindex="0" role="listbox" aria-label="${label}: use the arrow keys to pick an input" data-pool="${k}">${cells}</div></div>`;
    }
    h += `<div class="detail" aria-live="polite"></div>`;
    h += `<div class="step-btns"><button type="button" class="btn" data-step="-1">Previous input</button><button type="button" class="btn" data-step="1">Next input</button></div>`;
    gridBox.innerHTML = h;
    // The grid fills once, on first view.
    if (!filled) {
      filled = true;
      gridBox.classList.add("first");
      setTimeout(() => gridBox.classList.remove("first"), 1400);
    }
    renderDetail();
  }

  function renderDetail() {
    const box = gridBox.querySelector(".detail") as HTMLElement;
    const pool = fn!.pools[selPool];
    if (selIdx >= pool.rows.length) selIdx = 0;
    const row = pool.rows[selIdx] ?? [];
    const outs = pool.outs[selIdx] ?? [];
    const args = fn!.params.map(([n], i) => `<dt>${esc(n)}</dt><dd>${esc(show(row[i]))}</dd>`).join("");
    const label = POOLS.find(([k]) => k === selPool)![1];
    box.innerHTML =
      `<strong>${label}, input ${selIdx + 1} of ${pool.rows.length}</strong>` +
      `<dl>${args}<dt>C++ returns</dt><dd>${esc(outs[0] ?? "")}</dd>` +
      (outs.length > 1 ? `<dt>C++ buffers after the call</dt><dd>${esc(outs.slice(1).join(" "))} <span style="font-family:var(--sans);color:var(--muted)">(raw driver output, each buffer's length first)</span></dd>` : "") +
      `<dt>Rust</dt><dd style="font-family:var(--sans)">${rustLine(selPool)}</dd></dl>`;
    gridBox.querySelectorAll(".cell.sel").forEach((c) => c.classList.remove("sel"));
    gridBox.querySelector(`.cells .cell[data-pool="${selPool}"][data-i="${selIdx}"]`)?.classList.add("sel");
  }

  function renderStatus() {
    const rows = idx.arms.map((a) => {
      const r = fn!.arms[a];
      const p = (k: PoolKey) => (r.gate ? `${r.pass[k][0]}/${r.pass[k][1]}` : "–");
      return [a, r.gate ? "yes" : `no (${r.n_errors} errors)`, p("dataset"), p("feedback"), p("eval"), r.verified ? `<span class="ok">✓ verified</span>` : `<span class="bad">✗</span>`, r.turns, r.llm_calls];
    });
    status.innerHTML = "";
    status.appendChild(table(["arm", "builds", "dataset", "feedback", "held-out", "verdict", "repair turns", "LLM calls"], rows, `Source: <a href="${sum.sources.runs.url}">${sum.sources.runs.path}</a>; inputs and C++ outputs from <a href="${sum.sources.pools.url}">pools.jsonl.gz</a>.`));
  }

  function move(step: number) {
    const sizes = POOLS.map(([k]) => fn!.pools[k].rows.length);
    let pi = POOLS.findIndex(([k]) => k === selPool);
    let i = selIdx + step;
    while (i < 0 && pi > 0) { pi--; i += sizes[pi]; }
    while (i >= sizes[pi] && pi < POOLS.length - 1) { i -= sizes[pi]; pi++; }
    i = Math.max(0, Math.min(sizes[pi] - 1, i));
    selPool = POOLS[pi][0];
    selIdx = i;
    renderDetail();
  }

  sel.addEventListener("change", () => loadFn(sel.value));
  prevF.addEventListener("click", () => loadFn(order[Math.max(0, order.indexOf(sel.value) - 1)]));
  nextF.addEventListener("click", () => loadFn(order[Math.min(order.length - 1, order.indexOf(sel.value) + 1)]));
  armBar.addEventListener("click", (e) => {
    const b = (e.target as HTMLElement).closest("button");
    if (!b || !fn) return;
    arm = b.dataset.arm!;
    render();
  });
  gridBox.addEventListener("click", (e) => {
    const t = e.target as HTMLElement;
    const c = t.closest(".cell[data-pool]") as HTMLElement | null;
    if (c) { selPool = c.dataset.pool as PoolKey; selIdx = Number(c.dataset.i); renderDetail(); return; }
    const b = t.closest("button[data-step]") as HTMLElement | null;
    if (b) move(Number(b.dataset.step));
  });
  gridBox.addEventListener("keydown", (e) => {
    const t = e.target as HTMLElement;
    if (!t.classList.contains("cells")) return;
    const k = t.dataset.pool as PoolKey;
    if (k !== selPool) { selPool = k; selIdx = 0; }
    const perRow = Math.max(1, Math.floor(t.clientWidth / ((t.firstElementChild as HTMLElement)?.offsetWidth + 3 || 18)));
    const d = { ArrowRight: 1, ArrowLeft: -1, ArrowDown: perRow, ArrowUp: -perRow } as Record<string, number>;
    if (e.key in d) {
      e.preventDefault();
      const n = fn!.pools[k].rows.length;
      selIdx = Math.max(0, Math.min(n - 1, selIdx + d[e.key]));
      renderDetail();
    } else if (e.key === "Home" || e.key === "End") {
      e.preventDefault();
      selIdx = e.key === "Home" ? 0 : fn!.pools[k].rows.length - 1;
      renderDetail();
    }
  });
  gridBox.addEventListener("focusin", (e) => {
    const t = e.target as HTMLElement;
    if (t.classList.contains("cells") && t.dataset.pool !== selPool) { selPool = t.dataset.pool as PoolKey; selIdx = 0; renderDetail(); }
  });

  await loadFn(order[0]);
}
