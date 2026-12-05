// What the engine sends (src-tauri/src/literature.rs and pro/literature),
// and the pieces the page, the paper line and the dataset tab share.

export interface Evidence {
  page: number;
  sentence: string;
}
export interface NamedDb {
  id: string;
  name: string;
  family: string;
}
export interface PaperRow {
  path: string;
  title: string | null;
  year: number | null;
  cloud: boolean;
  pending: boolean;
  scanned: boolean;
  pages: number | null;
  error: string | null;
  databases: NamedDb[];
  frequency: string | null;
  size: string | null;
  confidence: "section" | "body" | null;
  dataTitle: string | null;
  /** A model checked these findings, and the databases it took out (`db:<id>`). */
  checked?: boolean;
  modelChanged?: string[];
}
/** The model checking what the rules found (stage 2). */
export interface ModelStatus {
  using: string | null;
  name: string | null;
  checking: [number, number] | null;
  /** What is being downloaded ("runtime" or "model"), how much, of how much. */
  download: [string, number, number] | null;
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
  /** Those used, and those only named ("mentioned"), which are not shown. */
  databases: (NamedDb & { use: "used" | "mentioned"; evidence: Evidence[]; byModel?: boolean })[];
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
  papers: { path: string; title: string | null; year: number | null; database: string; page: number | null; sentence: string | null }[];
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

/** A database's chip, coloured by its family. */
export function dbChip(d: { id: string; name: string; family: string }, opts: { onClick?: () => void; title?: string; on?: boolean } = {}): HTMLElement {
  return h(
    opts.onClick ? "button" : "span",
    {
      class: `lit-chip fam-${d.family}${opts.on ? " on" : ""}`,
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
