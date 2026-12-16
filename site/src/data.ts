export interface Source { path: string; url: string }
export interface Arm {
  arm: string; verified: number; rate: number; ci: [number, number]; gate: number; dataset_all_pass: number; diverge: number; llm_calls: number;
  warnings: { ports: number; clippy: number; rustc: number }; unsafe: number;
  fmt: { rate: string; ci: string; diverge: string; diverge_pct: string; diverge_ci: string };
}
export interface Cmp { from: string; to: string; diff: number; ci: [number, number]; gained: number; lost: number; p: number; holm: number | null; fmt: { diff: string; ci: string; p: string; holm: string } }
export interface Summary {
  sha: string; short: string; sources: Record<string, Source>; fmt: Record<string, string | number>;
  arms: Arm[]; ladder: Cmp[]; other: Cmp[]; noisy: { kind: string; n: number }[];
  featured: { name: string; arm: string; note: string }[];
}
export type Tok = string | [string, string];
export interface ArmRun {
  gate: boolean; n_errors: number; turns: number; llm_calls: number; verified: boolean;
  pass: Record<"dataset" | "feedback" | "eval", [number, number]>; kinds: Record<string, number>; warnings: [number, number]; unsafe: boolean;
  code_sha: string; rust: Tok[];
}
export interface Fn {
  name: string; cpp: Tok[]; params: [string, string, string][]; ret: string;
  pools: Record<"dataset" | "feedback" | "eval", { rows: unknown[][]; outs: string[][] }>;
  arms: Record<string, ArmRun>;
}
export interface Index { arms: string[]; functions: { name: string; v: number[] }[]; featured: { name: string; arm: string; note: string }[] }

const base = import.meta.env.BASE_URL;
const cache = new Map<string, Promise<unknown>>();
export function getJSON<T>(name: string): Promise<T> {
  if (!cache.has(name)) {
    cache.set(name, fetch(`${base}data/${name}`).then((r) => {
      if (!r.ok) throw new Error(`could not load ${name}`);
      return r.json();
    }));
  }
  return cache.get(name) as Promise<T>;
}

export function el<K extends keyof HTMLElementTagNameMap>(tag: K, attrs: Record<string, string> = {}, html = ""): HTMLElementTagNameMap[K] {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
  if (html) e.innerHTML = html;
  return e;
}
let uid = 0;
export const id = (p: string) => `${p}-${++uid}`;
export const esc = (s: string) => s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");

export function tableToggle(host: HTMLElement, table: HTMLTableElement, source: Source, sha: string, label = "Show as table") {
  const wrap = el("div", { class: "table-wrap", id: id("tbl") });
  wrap.hidden = true;
  wrap.appendChild(table);
  const foot = el("div", { class: "chart-foot" });
  const btn = el("button", { class: "btn", type: "button", "aria-expanded": "false", "aria-controls": wrap.id }, label);
  btn.addEventListener("click", () => {
    const open = wrap.hidden;
    wrap.hidden = !open;
    btn.setAttribute("aria-expanded", String(open));
    btn.textContent = open ? "Hide table" : label;
  });
  foot.append(btn, el("span", {}, `Source: <a href="${source.url}">${source.path}</a> @ ${sha.slice(0, 7)}`));
  host.append(foot, wrap);
}

export function table(head: string[], rows: (string | number)[][], caption = ""): HTMLTableElement {
  const tb = el("table", { class: "data" });
  tb.innerHTML =
    (caption ? `<caption>${caption}</caption>` : "") +
    `<thead><tr>${head.map((h) => `<th scope="col">${h}</th>`).join("")}</tr></thead>` +
    `<tbody>${rows.map((r) => `<tr>${r.map((c, i) => (i === 0 ? `<th scope="row">${c}</th>` : `<td>${c}</td>`)).join("")}</tr>`).join("")}</tbody>`;
  return tb;
}
