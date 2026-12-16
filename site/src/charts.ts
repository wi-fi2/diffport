import { getJSON, el, table, tableToggle, type Cmp, type Summary } from "./data";

const name = (a: string) => a.replace("_", " ");

// Forest plot of the paired differences: ladder steps first, then the other comparisons.
function forest(host: HTMLElement, d: Summary) {
  const rows: (Cmp & { family: string })[] = [...d.ladder.map((c) => ({ ...c, family: "ladder" })), ...d.other.map((c) => ({ ...c, family: "other" }))];
  const box = el("div");
  host.appendChild(box);
  const draw = (W: number) => {
    const wide = W >= 640;
    const L = wide ? 270 : 12, R = wide ? 200 : 12, T = 30, rowH = wide ? 40 : 66, gap = 26;
    const H = T + rows.length * rowH + gap + 34;
    const lo = Math.min(-0.05, ...rows.map((r) => r.ci[0]));
    const hi = Math.max(0.3, ...rows.map((r) => r.ci[1]));
    const sx = (v: number) => L + ((v - lo) / (hi - lo)) * (W - L - R);
    const ticks = [-0.05, 0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3].filter((v) => v >= lo - 1e-9 && v <= hi + 1e-9);
    let s = `<svg viewBox="0 0 ${W} ${H}" width="${W}" height="${H}" role="img" aria-label="Change in verified share for each comparison, with 95% intervals">`;
    s += `<g class="grid">${ticks.map((v) => `<line x1="${sx(v)}" x2="${sx(v)}" y1="${T - 8}" y2="${H - 30}"/>`).join("")}</g>`;
    s += `<line x1="${sx(0)}" x2="${sx(0)}" y1="${T - 8}" y2="${H - 30}" stroke="var(--ink)" stroke-width="1.2"/>`;
    s += ticks.map((v) => `<text x="${sx(v)}" y="${H - 12}" text-anchor="middle">${v > 0 ? "+" : v < 0 ? "−" : ""}${Math.abs(Math.round(v * 100))}</text>`).join("");
    s += `<text x="${W - R}" y="${T - 14}" text-anchor="end">points of verified share</text>`;
    rows.forEach((r, i) => {
      const y = T + i * rowH + (r.family === "other" ? gap : 0) + (wide ? 14 : 36);
      if (i === d.ladder.length) s += `<text x="${wide ? L - 12 : L}" y="${y - 30 + (wide ? 0 : -22)}" ${wide ? 'text-anchor="end"' : ""} style="font-style:italic">other comparisons, unadjusted</text>`;
      const lab = `${name(r.from)} → ${name(r.to)}`;
      s += wide ? `<text class="lbl" x="${L - 12}" y="${y + 4}" text-anchor="end">${lab}</text>` : `<text class="lbl" x="${L}" y="${y - 20}">${lab}</text>`;
      const sig = (r.holm ?? r.p) < 0.05;
      s += `<line x1="${sx(r.ci[0])}" x2="${sx(r.ci[1])}" y1="${y}" y2="${y}" stroke="var(--ink)" stroke-width="2"/>`;
      s += `<line x1="${sx(r.ci[0])}" x2="${sx(r.ci[0])}" y1="${y - 5}" y2="${y + 5}" stroke="var(--ink)" stroke-width="1.5"/><line x1="${sx(r.ci[1])}" x2="${sx(r.ci[1])}" y1="${y - 5}" y2="${y + 5}" stroke="var(--ink)" stroke-width="1.5"/>`;
      s += sig ? `<rect x="${sx(r.diff) - 6}" y="${y - 6}" width="12" height="12" fill="var(--rust)"/>` : `<rect x="${sx(r.diff) - 6}" y="${y - 6}" width="12" height="12" fill="#fff" stroke="var(--rust)" stroke-width="2"/>`;
      const p = r.holm !== null ? `Holm p ${r.fmt.holm}` : `p ${r.fmt.p}`;
      const txt = `${r.fmt.diff} · ${p}`;
      s += wide ? `<text class="lbl" x="${W - R + 10}" y="${y + 4}">${txt.replace(/<[^>]+>/g, "")}</text>` : `<text x="${L}" y="${y + 20}">${txt.replace(/<[^>]+>/g, "")}</text>`;
    });
    return s + `</svg>`;
  };
  let last = 0;
  const paint = () => {
    const w = Math.round(Math.min(900, Math.max(300, host.clientWidth)));
    if (Math.abs(w - last) < 24) return;
    last = w;
    box.innerHTML = draw(w);
  };
  paint();
  if ("ResizeObserver" in window) new ResizeObserver(paint).observe(host);
  host.appendChild(el("p", { class: "note" }, `Filled squares: p &lt; 0.05 (Holm-adjusted for the ladder). Hollow: not significant. Whiskers: Newcombe paired 95% intervals.`));
  const trows = rows.map((r) => [`${name(r.from)} → ${name(r.to)}`, `${r.fmt.diff} pts`, r.fmt.ci, r.gained, r.lost, r.fmt.p, r.holm !== null ? r.fmt.holm : "–"]);
  tableToggle(host, table(["comparison", "change", "Newcombe 95% CI", "gained", "lost", "exact McNemar p", "Holm p"], trows), d.sources.summary, d.sha);
}

function arms(host: HTMLElement, d: Summary) {
  const n = Number(d.fmt.n);
  const rows = d.arms.map((a) => [
    `${name(a.arm)}${a.arm === "clang_facts" ? " <small>(side arm)</small>" : ""}`,
    `${a.verified}/${n} <small>(${a.fmt.rate}%)</small>`, a.fmt.ci, `${a.gate}/${n}`, `${a.dataset_all_pass}/${n}`,
    `${a.fmt.diverge} <small>(${a.fmt.diverge_pct}%, ${a.fmt.diverge_ci})</small>`, a.llm_calls,
  ]);
  const wrap = el("div", { class: "table-wrap" });
  wrap.appendChild(table(["arm", "verified (all inputs)", "95% CI", "compiles", "passes dataset tests", "…of those, diverge on held-out", "LLM calls"], rows));
  host.appendChild(wrap);
  host.appendChild(el("div", { class: "chart-foot" }, `<span>Source: <a href="${d.sources.summary.url}">${d.sources.summary.path}</a> @ ${d.short}</span>`));
}

function noisy(host: HTMLElement, d: Summary) {
  const max = Math.max(...d.noisy.map((x) => x.n));
  const bars = el("div", { class: "bars", role: "img", "aria-label": `Functions dropped as noisy, by kind: ${d.noisy.map((x) => `${x.kind} ${x.n}`).join(", ")}` });
  bars.innerHTML = d.noisy.map((x) => `<div class="bar-row"><span>${x.kind}</span><div class="b" style="width:${(x.n / max) * 82}%"><span>${x.n}</span></div></div>`).join("");
  host.appendChild(bars);
  tableToggle(host, table(["kind recorded", "functions"], d.noisy.map((x) => [x.kind, x.n]), `Total: ${d.fmt.noisy} of ${d.fmt.total}.`), d.sources.selection, d.sha);
}

export async function mount(host: HTMLElement, kind: string) {
  const d = await getJSON<Summary>("summary.json");
  host.innerHTML = "";
  if (kind === "forest") forest(host, d);
  else if (kind === "arms") arms(host, d);
  else if (kind === "noisy") noisy(host, d);
}
