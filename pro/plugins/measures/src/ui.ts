// The pieces the page and the dataset tab share: elements, and an entry
// shown whole (definition, variants in the literature, notes, fields, code,
// references).

import type { Token } from "../../../../src/plugins/types.ts";
import { checked, paper } from "./book.ts";
import { fit, LANGS, ready, type Catalogue, type Dataset, type Entry, type Lang, type Reference, type Row } from "./catalogue.ts";
import { md } from "./md.ts";
import { langList, langName, type Words } from "./words.ts";

type Child = Node | string | number | null | undefined | false;

/** An element with its attributes, handlers and children; text is always text. */
export function h<K extends keyof HTMLElementTagNameMap>(tag: K, props: Record<string, unknown> | null = null, ...children: (Child | Child[])[]): HTMLElementTagNameMap[K] {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(props ?? {})) {
    if (v === undefined || v === null || v === false) continue;
    if (k.startsWith("on") && typeof v === "function") (el as unknown as Record<string, unknown>)[k] = v;
    else if (k === "class") el.className = String(v);
    else if (k === "value" || k === "checked" || k === "disabled" || k === "selected") (el as unknown as Record<string, unknown>)[k] = v;
    else el.setAttribute(k, v === true ? "" : String(v));
  }
  for (const c of children.flat()) {
    if (c === null || c === undefined || c === false) continue;
    el.append(typeof c === "number" ? String(c) : c);
  }
  return el;
}

export function message(text: string, more?: string): HTMLElement {
  return h("div", { class: "ms-empty" }, h("div", { class: "ms-empty-title" }, text), more ? h("div", { class: "ms-muted" }, more) : null);
}

async function copyText(text: string): Promise<void> {
  try {
    await navigator.clipboard.writeText(text);
  } catch {
    const t = h("textarea", { style: "position: fixed; opacity: 0" }, text);
    document.body.append(t);
    t.select();
    document.execCommand("copy");
    t.remove();
  }
}

const KEPT_LANG = "frds.measures.language";
/** The language of the code last looked at, kept on this computer. */
export function keptLang(): Lang {
  try {
    const l = localStorage.getItem(KEPT_LANG);
    if (l && (LANGS as string[]).includes(l)) return l as Lang;
  } catch {}
  return "stata";
}
function keepLang(l: Lang) {
  try {
    localStorage.setItem(KEPT_LANG, l);
  } catch {}
}

/** How a project's data serves an entry: some dataset has all it needs, or some has part, or none. */
export function status(entry: Entry, book: Catalogue, datasets: Dataset[]): "ready" | "partial" | "none" {
  const table = book.tables.get(entry.table)!;
  const fits = datasets.map((d) => fit(entry, table, d)).filter((f) => f.from);
  return fits.some(ready) ? "ready" : fits.length ? "partial" : "none";
}

export interface EntryView {
  entry: Entry;
  book: Catalogue;
  w: Words;
  locale: string;
  /** The one dataset the page is shown for, with its own names for the fields (the dataset tab). */
  only?: Dataset;
  /** Syntax colouring, where the host gives it. */
  highlight?: (text: string, language: string) => Token[][] | null;
  /** Where the plugin's own files are, for the fonts maths is set in. */
  assetUrl: (relative: string) => string;
  /** Open a paper's page at doi.org in the browser. */
  openDoi: (doi: string) => void;
}

/** A DOI that opens the paper's page when clicked. */
function doiLink(doi: string, o: EntryView): HTMLElement {
  return h("button", { type: "button", class: "ms-doi", title: o.w.openDoi, "data-doi": doi, onclick: () => o.openDoi(doi) }, doi);
}

/**
 * A paper, set out as phds.io sets a reference out: the title; the authors,
 * surnames in bold; the journal in italics with the year, volume, issue and
 * pages; and the DOI, which opens the paper.
 */
function reference(s: Reference, o: EntryView): HTMLElement {
  const more = s.doi ? paper(s.doi) : null;
  // Full names where Crossref has them; else the surnames the entry gives.
  const people: Child[] = more?.authors?.length
    ? more.authors.flatMap((a, i) => [i ? "; " : "", a.given ? `${a.given} ` : "", h("strong", null, a.family)])
    : s.authors.split(/, | and /).flatMap((a, i) => [i ? "; " : "", h("strong", null, a)]);
  const issue = more?.volume ? ` ${more.volume}${more.issue ? `(${more.issue})` : ""}` : "";
  return h(
    "div",
    { class: "ms-ref", id: `ms-ref-${s.key}` },
    h("div", { class: "ms-ref-title" }, s.title),
    h("div", { class: "ms-ref-authors" }, people),
    h("div", { class: "ms-ref-where" }, s.journal ? h("em", null, s.journal) : null, ` ${s.year}${issue}${more?.pages ? `, ${more.pages.replace("-", "–")}` : ""}`, s.doi ? doiLink(s.doi, o) : null),
    s.note ? h("div", { class: "ms-muted" }, s.note) : null,
  );
}

/** Who a row of the variants table is: a paper, a definition in common use, or published code. */
function rowSource(row: Row, o: EntryView): Child {
  if (row.key.startsWith("common")) return h("span", { class: "ms-muted" }, o.w.commonUse);
  if (row.key.startsWith("code:")) {
    const p = o.book.published.get(row.key.slice(5));
    if (!p) return row.key;
    const label = o.w.publishedCode(`${p.by} (${p.year})`);
    return p.url.startsWith("https://doi.org/")
      ? h("button", { type: "button", class: "ms-doi ms-src", title: p.title, onclick: () => o.openDoi(p.url.slice("https://doi.org/".length)) }, label)
      : h("span", { title: `${p.title} · ${p.url}` }, label);
  }
  const r = o.entry.references.find((x) => x.key === row.key);
  return r ? h("span", { title: r.title }, `${r.authors.split(/, | and /)[0]}${/, | and /.test(r.authors) ? " et al." : ""} (${r.year})`) : row.key;
}

/** The text of a row's source, for "this code follows …". */
function rowLabel(row: Row | undefined, o: EntryView): string {
  if (!row) return "";
  const el = rowSource(row, o);
  return typeof el === "string" ? el : (el as HTMLElement)?.textContent ?? "";
}

/** An entry shown whole. A language picked redraws its code. */
export function entryView(o: EntryView): HTMLElement {
  const { entry, book, w } = o;
  const table = book.tables.get(entry.table)!;
  const f = o.only ? fit(entry, table, o.only) : null;
  const langs = LANGS.filter((l) => entry.code?.blocks[l] !== undefined);
  let lang: Lang = langs.includes(keptLang()) ? keptLang() : langs[0];
  const root = h("div", { class: "ms-entry" });
  const codeBox = h("div", { class: "ms-code" });

  const drawCode = () => {
    const text = entry.code!.blocks[lang]!;
    const tokens = o.highlight?.(text, lang) ?? null;
    const pre = h(
      "pre",
      { "data-language": lang },
      tokens ? tokens.flatMap((line, i) => [...line.map((t) => (t.kind === "plain" ? t.text : h("span", { class: `tok-${t.kind}` }, t.text))), i < tokens.length - 1 ? "\n" : ""]) : text,
    );
    const copy: HTMLButtonElement = h(
      "button",
      {
        type: "button",
        class: "ms-copy",
        onclick: async () => {
          await copyText(text + "\n");
          copy.textContent = w.copied;
          setTimeout(() => (copy.textContent = w.copy), 1500);
        },
      },
      w.copy,
    );
    const tabs = h(
      "div",
      { class: "ms-tabs" },
      langs.map((l) =>
        h(
          "button",
          {
            type: "button",
            class: `ms-tab${l === lang ? " on" : ""}`,
            "data-language": l,
            onclick: () => {
              lang = l;
              keepLang(l);
              drawCode();
            },
          },
          langName(l),
        ),
      ),
      copy,
    );
    codeBox.replaceChildren(tabs, pre);
  };

  const parts: (Child | Child[])[] = [];
  parts.push(
    h("h1", null, entry.name),
    h("div", { class: "ms-meta" }, h("span", null, entry.area), h("span", { class: "ms-tag" }, table.name)),
    h("p", { class: "ms-summary" }, entry.summary),
    h("h3", null, w.definition),
    md(entry.definition, o.assetUrl),
  );

  // Who defines the measure how, and where they say so.
  parts.push(
    h("h3", null, w.variantsLit),
    h(
      "div",
      { class: "ms-table" },
      h(
        "table",
        null,
        h("thead", null, h("tr", null, h("th", null, w.source), entry.choices.map((c) => h("th", null, c)), h("th", null, w.where))),
        h(
          "tbody",
          null,
          entry.variants.map((row) =>
            h("tr", { "data-key": row.key }, h("td", { class: "ms-src-cell" }, rowSource(row, o)), row.cells.map((c) => h("td", null, md(c, o.assetUrl, true))), h("td", { class: "ms-where" }, row.where)),
          ),
        ),
      ),
    ),
  );

  const range = entry.range ? w.range(entry.range.min, entry.range.max, entry.range.note) : null;
  if (entry.notes || range) parts.push(h("h3", null, w.notes), entry.notes ? md(entry.notes, o.assetUrl) : null, range ? h("p", { class: "ms-muted" }, range) : null);

  // The fields, with what each is and, for a file, the file's own name for it.
  const label = (c: string) => table.fields[c] ?? (c === table.entity ? w.firm : c === table.time ? w.period : "");
  parts.push(
    h("h3", null, w.fields),
    h(
      "div",
      { class: `ms-grid${f ? "" : " two"}` },
      entry.fields.flatMap((c) => [
        h("code", null, c),
        h("span", null, label(c)),
        f ? (f.names[c] ? h("code", { class: "ms-have", title: w.yourColumn }, f.names[c]) : h("span", { class: "ms-lack" }, w.notInFile)) : null,
      ]),
    ),
  );

  if (entry.code && langs.length) {
    drawCode();
    const done = checked(entry);
    parts.push(
      h("h3", null, w.code),
      h("p", { class: "ms-muted" }, w.follows(rowLabel(entry.variants.find((v) => v.key === entry.code!.follows), o)), " ", w.asWritten),
      codeBox,
      h(
        "div",
        { class: `ms-check${done ? " yes" : ""}` },
        done ? `${w.checked(langList(done.ran, o.locale), done.on, done.date)}${langs.includes("stata") && !done.ran.includes("stata") ? ` ${w.stataNotRun}` : ""}` : w.notChecked,
      ),
    );
  }

  if (entry.references.length) parts.push(h("h3", null, w.references), entry.references.map((s) => reference(s, o)));

  root.replaceChildren(...(parts.flat().filter((p) => p !== null && p !== undefined && p !== false) as (Node | string)[]));
  return root;
}
