// What the engine sends (src-tauri/src/literature.rs and pro/literature),
// and the pieces the page, the paper line and the dataset tab share.

export type Use = "used" | "mentioned";
export interface Evidence {
  page: number;
  sentence: string;
}
export interface NamedDb {
  id: string;
  name: string;
  family: string;
  use: Use;
}
export interface PaperRow {
  path: string;
  title: string | null;
  authors: string | null;
  journal: string | null;
  year: number | null;
  cloud: boolean;
  pending: boolean;
  scanned: boolean;
  pages: number | null;
  error: string | null;
  databases: NamedDb[];
  period: [number, number] | null;
  frequency: string | null;
  size: string | null;
  confidence: "section" | "body" | null;
  dataTitle: string | null;
  /** A model checked these findings, and what it changed (`db:<id>`, `period`). */
  checked?: boolean;
  modelChanged?: string[];
}
/** The model checking what the rules found (stage 2). */
export interface ModelStatus {
  using: string | null;
  name: string | null;
  checking: [number, number] | null;
  error: string | null;
}
export interface Papers {
  folders: string[];
  papers: PaperRow[];
  reading: [number, number] | null;
  model?: ModelStatus;
}
export interface Valued {
  id: string;
  label: string;
  value: string | null;
  evidence: Evidence;
}
export interface Findings {
  databases: (NamedDb & { evidence: Evidence[]; byModel?: boolean })[];
  period: { from: number; to: number; evidence: Evidence; byModel?: boolean } | null;
  frequency: Valued | null;
  sizes: Valued[];
  filters: Valued[];
  variables: { mnemonic: string; database: string; evidence: Evidence }[];
  confidence: "section" | "body";
  dataTitle: string | null;
}
export interface PaperDetail {
  row: PaperRow;
  findings: Findings | null;
  wrong: string[];
}
export interface Identity {
  database: string;
  name: string;
  family: string;
  table: string | null;
  table_name: string | null;
  evidence: string[];
}
export interface DatasetLit {
  identities: Identity[];
  papers: { path: string; title: string | null; year: number | null; database: string; period: [number, number] | null; page: number | null; sentence: string | null }[];
  filters: { id: string; label: string; papers: number }[];
  columns: { column: string; papers: string[] }[];
  total: number;
  pending: number;
}

type Child = Node | string | number | null | undefined | false;

/** An element with its attributes, handlers and children; text is always text. */
export function h<K extends keyof HTMLElementTagNameMap>(tag: K, props: Record<string, unknown> | null = null, ...children: (Child | Child[])[]): HTMLElementTagNameMap[K] {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(props ?? {})) {
    if (v === undefined || v === null || v === false) continue;
    if (k.startsWith("on") && typeof v === "function") (el as unknown as Record<string, unknown>)[k] = v;
    else if (k === "class") el.className = String(v);
    else if (k === "value" || k === "checked" || k === "disabled") (el as unknown as Record<string, unknown>)[k] = v;
    else el.setAttribute(k, v === true ? "" : String(v));
  }
  for (const c of children.flat()) {
    if (c === null || c === undefined || c === false) continue;
    el.append(typeof c === "number" ? String(c) : c);
  }
  return el;
}

export function fileName(path: string): string {
  return path.split(/[\\/]/).pop() ?? path;
}

export function titleOf(p: { title: string | null; path: string }): string {
  return p.title?.trim() || fileName(p.path).replace(/\.pdf$/i, "");
}

/** "Smith, Jones and Lee" or "Smith et al.": surnames from "First Last; First Last". */
export function authorsShort(authors: string | null): string {
  if (!authors) return "";
  const names = authors
    .split(/;\s*/)
    .map((a) => a.trim())
    .filter(Boolean)
    .map((a) => (a.includes(",") ? a.split(",")[0] : (a.split(/\s+/).pop() ?? a)));
  if (names.length > 3) return `${names[0]} et al.`;
  if (names.length > 1) return `${names.slice(0, -1).join(", ")} & ${names[names.length - 1]}`;
  return names[0] ?? "";
}

export function periodText(p: [number, number] | null): string {
  if (!p) return "";
  return p[0] === p[1] ? String(p[0]) : `${p[0]}–${p[1]}`;
}

/** The words of a sentence to find in the PDF: its start, which is likelier to match the PDF's own text whole. */
export function phrase(sentence: string): string {
  return sentence
    .replace(/[“”"]/g, "")
    .split(/\s+/)
    .filter(Boolean)
    .slice(0, 7)
    .join(" ")
    .replace(/[.,;:]+$/, "");
}

/** A database's chip, coloured by its family; a ring when only mentioned. */
export function dbChip(d: { id: string; name: string; family: string; use?: Use }, opts: { onClick?: () => void; title?: string; on?: boolean } = {}): HTMLElement {
  return h(
    opts.onClick ? "button" : "span",
    {
      class: `lit-chip fam-${d.family}${d.use === "mentioned" ? " ring" : ""}${opts.on ? " on" : ""}`,
      title: opts.title ?? d.name,
      onclick: opts.onClick,
      type: opts.onClick ? "button" : undefined,
    },
    shortName(d.name),
  );
}

/** A database's name without what follows in brackets: "FAME (Bureau van Dijk)" → "FAME". */
export function shortName(name: string): string {
  return name.replace(/\s*\(.*\)\s*$/, "");
}

/** A quoted sentence with a link to its page. */
export function quote(e: Evidence, page: string, open: (page: number, phrase: string) => void): HTMLElement {
  return h(
    "div",
    { class: "lit-quote" },
    h("span", { class: "lit-quote-text" }, e.sentence.length > 420 ? `${e.sentence.slice(0, 420)}…` : e.sentence),
    " ",
    h("button", { class: "lit-link", type: "button", onclick: () => open(e.page, phrase(e.sentence)) }, page),
  );
}

export function message(text: string, more?: string): HTMLElement {
  return h("div", { class: "lit-empty" }, h("div", { class: "lit-empty-title" }, text), more ? h("div", { class: "lit-muted" }, more) : null);
}
