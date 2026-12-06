// The pieces the page and the dataset tab share: elements, and an entry
// shown whole (definition, fields, code, what to take care with, sources).

import type { Token } from "../../../../src/plugins/types.ts";
import { checked, paper } from "./book.ts";
import { fit, LANGS, needs, ready, type Catalogue, type Dataset, type Entry, type Lang, type Source } from "./catalogue.ts";
import { drawStep } from "./draw.ts";
import { target, write } from "./emit.ts";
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

/** The datasets an entry can be written for: those from its database, the ready ones first. */
export function candidates(entry: Entry, book: Catalogue, datasets: Dataset[]): Dataset[] {
  const table = book.tables.get(entry.table)!;
  const fits = datasets.map((d) => ({ d, f: fit(entry.variants[0], table, d) })).filter((x) => x.f.from);
  return [...fits.filter((x) => ready(x.f)), ...fits.filter((x) => !ready(x.f))].map((x) => x.d);
}

/** How a project's data serves an entry: some dataset has all it needs, or some has part, or none. */
export function status(entry: Entry, book: Catalogue, datasets: Dataset[]): "ready" | "partial" | "none" {
  const table = book.tables.get(entry.table)!;
  const fits = datasets.map((d) => fit(entry.variants[0], table, d)).filter((f) => f.from);
  return fits.some(ready) ? "ready" : fits.length ? "partial" : "none";
}

export interface EntryView {
  entry: Entry;
  book: Catalogue;
  w: Words;
  locale: string;
  /** The project's datasets the code can be written for; the first is taken at first. */
  datasets: Dataset[];
  /** The one dataset the code is for, with no choice of another (the dataset tab). */
  only?: Dataset;
  /** Syntax colouring, where the host gives it. */
  highlight?: (text: string, language: string) => Token[][] | null;
  /** Where the plugin's own files are, for the fonts formulas are set in. */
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
function reference(s: Source, o: EntryView): HTMLElement {
  const more = s.doi ? paper(s.doi) : null;
  // Full names where Crossref has them; else the surnames the entry gives.
  const people: Child[] = more?.authors?.length
    ? more.authors.flatMap((a, i) => [i ? "; " : "", a.given ? `${a.given} ` : "", h("strong", null, a.family)])
    : s.authors.split(/, | and /).flatMap((a, i) => [i ? "; " : "", h("strong", null, a)]);
  const issue = more?.volume ? ` ${more.volume}${more.issue ? `(${more.issue})` : ""}` : "";
  return h(
    "div",
    { class: "ms-ref" },
    h("div", { class: "ms-ref-title" }, s.title),
    h("div", { class: "ms-ref-authors" }, people),
    h("div", { class: "ms-ref-where" }, s.journal ? h("em", null, s.journal) : null, ` ${s.year}${issue}${more?.pages ? `, ${more.pages.replace("-", "–")}` : ""}`, s.doi ? doiLink(s.doi, o) : null),
    s.note ? h("div", { class: "ms-muted" }, s.note) : null,
  );
}

/** An entry shown whole. What is picked in it (a variant, a language, a file) redraws it. */
export function entryView(o: EntryView): HTMLElement {
  const { entry, book, w } = o;
  const table = book.tables.get(entry.table)!;
  const files = o.only ? [o.only] : candidates(entry, book, o.datasets);
  let variant = entry.variants[0];
  let lang = keptLang();
  // The first file that has all the measure needs; else no file in particular.
  let data: Dataset | null = o.only ?? files.find((d) => ready(fit(variant, table, d))) ?? null;
  const root = h("div", { class: "ms-entry" });

  const draw = () => {
    const f = data ? fit(variant, table, data) : null;
    const text = write(entry, variant, table, lang, target(table, data ?? undefined, f ?? undefined));
    const parts: (Child | Child[])[] = [];

    parts.push(
      h("h1", null, entry.name),
      h("div", { class: "ms-meta" }, h("span", null, entry.area), h("span", { class: "ms-tag" }, table.name), entry.kind === "recipe" ? h("span", { class: "ms-tag" }, w.recipe) : null),
      h("p", null, entry.summary),
    );

    if (entry.variants.length > 1)
      parts.push(
        h("h3", null, w.variants),
        h(
          "div",
          { class: "ms-chips" },
          entry.variants.map((v) =>
            h(
              "button",
              {
                type: "button",
                class: `ms-chip${v === variant ? " on" : ""}`,
                "data-variant": v.id,
                onclick: () => {
                  variant = v;
                  draw();
                },
              },
              v.id === "standard" ? w.standard : v.name,
            ),
          ),
        ),
        variant.note ? h("p", { class: "ms-muted" }, variant.note) : null,
      );

    if (entry.kind === "formula") parts.push(h("h3", null, w.definition), h("div", { class: "ms-math" }, variant.steps.map((s) => drawStep(s, table, w.math, o.assetUrl))));
    else parts.push(h("h3", null, w.how), h("ol", { class: "ms-steps" }, entry.how.map((s) => h("li", null, s))));

    // The fields, with what each is and the file's own name for it.
    const label = (c: string) => table.fields[c] ?? (c === table.entity ? w.firm : c === table.time ? w.period : "");
    parts.push(
      h("h3", null, w.fields),
      h(
        "div",
        { class: `ms-grid${f ? "" : " two"}` },
        needs(variant, table).flatMap((c) => [
          h("code", null, c),
          h("span", null, label(c)),
          f ? (f.names[c] ? h("code", { class: "ms-have", title: w.yourColumn }, f.names[c]) : h("span", { class: "ms-lack" }, w.notInFile)) : null,
        ]),
      ),
    );

    // The file the code is written for.
    if (!o.only) {
      parts.push(h("h3", null, w.written));
      if (!files.length) parts.push(h("p", { class: "ms-muted" }, w.noData));
      else
        parts.push(
          h(
            "select",
            {
              class: "ms-pick",
              onchange: (e: Event) => {
                const path = (e.target as HTMLSelectElement).value;
                data = files.find((d) => d.path === path) ?? null;
                draw();
              },
            },
            h("option", { value: "", selected: !data }, w.noFile),
            files.map((d) => {
              const df = fit(variant, table, d);
              return h("option", { value: d.path, selected: d === data, title: d.path }, `${d.name}: ${ready(df) ? w.ready : w.lacks(df.missing.join(", "))}`);
            }),
          ),
        );
    } else if (f && f.missing.length) parts.push(h("p", { class: "ms-lack" }, w.lacks(f.missing.join(", "))));

    // The code, a language at a time.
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
    parts.push(
      h("h3", null, w.code),
      h(
        "div",
        { class: "ms-code" },
        h(
          "div",
          { class: "ms-tabs" },
          LANGS.map((l) =>
            h(
              "button",
              {
                type: "button",
                class: `ms-tab${l === lang ? " on" : ""}`,
                "data-language": l,
                onclick: () => {
                  lang = l;
                  keepLang(l);
                  draw();
                },
              },
              langName(l),
            ),
          ),
          copy,
        ),
        pre,
      ),
    );

    const done = checked(entry);
    parts.push(
      h(
        "div",
        { class: `ms-check${done ? " yes" : ""}` },
        done ? `${w.checked(langList(done.ran, o.locale), done.on, done.date)}${done.ran.includes("stata") ? "" : ` ${w.stataNotRun}`}` : w.notChecked,
      ),
    );

    const care = [...entry.notes, ...(entry.range ? [w.range(entry.range.min, entry.range.max, entry.range.note)] : []), ...(variant.lags && table.latest ? [table.latest.note] : [])];
    if (care.length) parts.push(h("h3", null, w.care), h("ul", { class: "ms-notes" }, care.map((n) => h("li", null, n))));

    if (entry.sources.length || entry.origin)
      parts.push(
        h("h3", null, w.sources),
        entry.sources.map((s) => reference(s, o)),
        entry.origin ? h("div", { class: "ms-muted" }, w.origin(entry.origin)) : null,
      );

    // Read against code a scholar has published: another thing than having been run.
    const held = entry.against.filter((a) => o.book.published.has(a.code));
    if (!held.length) parts.push(h("h3", null, w.against), h("div", { class: "ms-muted ms-nocode" }, w.noCode));
    else
      parts.push(
        h("h3", null, w.against),
        h("div", { class: "ms-muted" }, w.againstWhat),
        held.map((a) => {
          const p = o.book.published.get(a.code)!;
          return h(
            "div",
            { class: `ms-against ${a.verdict}` },
            h("span", { class: "ms-verdict" }, a.verdict === "same" ? w.same : a.verdict === "formula" ? w.sameFormula : w.differs),
            ` ${p.by} (${p.year}). ${p.title}.${p.journal ? ` ${p.journal}.` : ""} `,
            h("span", { class: "ms-file" }, a.file),
            // A replication package with a DOI opens as a paper does.
            p.url.startsWith("https://doi.org/") ? doiLink(p.url.slice("https://doi.org/".length), o) : null,
            a.note ? h("div", { class: "ms-muted" }, a.note) : null,
          );
        }),
        entry.values ? h("div", { class: "ms-against same ms-values" }, h("span", { class: "ms-verdict" }, w.valuesHeld), ` ${entry.values}`) : null,
      );

    root.replaceChildren(...(parts.flat().filter((p) => p !== null && p !== undefined && p !== false) as (Node | string)[]));
  };
  draw();
  return root;
}
