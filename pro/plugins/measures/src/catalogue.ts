// The book of measures: the entries (pro/measures/entries, one Markdown page
// each) and the tables they are built from (pro/measures/tables.toml), read
// and checked; and which of a project's datasets an entry can be built from.

import { parse as parseToml } from "smol-toml";

export type Lang = "stata" | "sas" | "r" | "python" | "sql";
export const LANGS: Lang[] = ["stata", "sas", "r", "python", "sql"];
/** A language as a page's Code section names it, in a `###` heading. */
export const LANG_HEADINGS: Record<string, Lang> = { stata: "stata", sas: "sas", r: "r", python: "python", sql: "sql" };

/** A table of a database, as a measure needs to know it. */
export interface Table {
  id: string;
  /** The database's id in Literature's catalogue, and the table's there, which datasets are recognised by. */
  database: string;
  tableId: string;
  name: string;
  /** The column that names the firm (or security, bank), and whether it is text. */
  entity: string;
  entityText: boolean;
  /** The column of the period, and what it holds: a year's number, or a date in a month. */
  time: string;
  period: "year" | "month";
  /** What the data is called in code that has not loaded a file of the user's. */
  frame: string;
  /** The records to keep first, when the file has the columns that say which. */
  filter: { note: string; columns: string[]; code: Record<Lang, string> } | null;
  /**
   * The column that tells apart two records of one firm and period, where a
   * table has such pairs: the record with the latest is the one kept before
   * looking at an earlier period.
   */
  latest: { by: string; note: string } | null;
  /** The fields measures use, with what each is. */
  fields: Record<string, string>;
  /** The fields that are dates, and those that are codes kept as text: what a file with no types has to be told. */
  dates: string[];
  texts: string[];
}

/** Code a scholar has published, which entries' definitions are read against. */
export interface Published {
  id: string;
  by: string;
  year: number;
  title: string;
  journal: string | null;
  url: string;
  /** The commit, or the date of the copy, that was read. */
  version: string;
}

/** A row of an entry's "Variants in the literature": who defines the measure how, and where they say so. */
export interface Row {
  /** A paper's key (in the References), `common` or `common-<name>` for a definition in common use, or `code:<id>` for published code. */
  key: string;
  /** The cells under the entry's choices, in order: Markdown, with maths in $…$. */
  cells: string[];
  /** Where the source says so: a page, section, table, footnote, or a file of code; "—" when it is not known. */
  where: string;
}

export interface Reference {
  key: string;
  authors: string;
  year: number;
  title: string;
  journal: string | null;
  doi: string | null;
  note: string | null;
}

export interface Entry {
  id: string;
  name: string;
  area: string;
  summary: string;
  /** Names a project's own variable of this measure often has. */
  aliases: string[];
  table: string;
  /** The columns of the table the definition uses (with the firm and the period, when it looks back). */
  fields: string[];
  /** The middle columns of the variants table. */
  choices: string[];
  /** What the values are expected to be, from the definition. */
  range: { min: number | null; max: number | null; note: string | null } | null;
  /** The Definition section, as Markdown with maths in $…$ and $$…$$. */
  definition: string;
  variants: Row[];
  /** The Notes section, as Markdown; null when there is none. */
  notes: string | null;
  /** The code, if the page gives it: the variant it follows, and a block a language. */
  code: { follows: string; blocks: Partial<Record<Lang, string>> } | null;
  references: Reference[];
}

export interface Catalogue {
  tables: Map<string, Table>;
  /** The published code entries are read against, by id. */
  published: Map<string, Published>;
  entries: Entry[];
  /** The areas in the order the book shows them. */
  areas: string[];
  /** The areas gathered under a few headings, as the page lists them down its side; every area is in one. */
  groups: { name: string; areas: string[] }[];
  /** What is wrong with the files, for the check; the app shows what could be read. */
  problems: string[];
}

/**
 * A mark of a code block's text: the record of a run on real data
 * (pro/measures/verified.json) holds for the block with this mark and no other.
 */
export function mark(text: string): string {
  let [a, b] = [0x811c9dc5, 0x01000193];
  for (let i = 0; i < text.length; i++) {
    const ch = text.charCodeAt(i);
    a = Math.imul(a ^ ch, 0x01000193);
    b = Math.imul(b + ch, 0x85ebca6b) ^ (b >>> 13);
  }
  return (a >>> 0).toString(16).padStart(8, "0") + (b >>> 0).toString(16).padStart(8, "0");
}

type Raw = Record<string, unknown>;
const text = (v: unknown): string | null => (typeof v === "string" && v.trim() ? v.trim() : null);
const list = (v: unknown): string[] => (Array.isArray(v) ? v.filter((x): x is string => typeof x === "string") : []);
const rows = (v: unknown): Raw[] => (Array.isArray(v) ? v.filter((x): x is Raw => !!x && typeof x === "object") : []);

function readPublished(raw: Raw, problems: string[]): Map<string, Published> {
  const out = new Map<string, Published>();
  for (const c of rows(raw.code)) {
    const id = text(c.id);
    const need = ["by", "title", "url", "version"].filter((k) => !text(c[k]));
    if (!id || need.length || typeof c.year !== "number") {
      problems.push(`tables.toml: published code ${id ?? "?"} lacks ${need.join(", ") || "an id or a year"}`);
      continue;
    }
    out.set(id, { id, by: text(c.by)!, year: c.year, title: text(c.title)!, journal: text(c.journal), url: text(c.url)!, version: text(c.version)! });
  }
  return out;
}

function readTables(source: string, problems: string[], published: Map<string, Published>): Map<string, Table> {
  const out = new Map<string, Table>();
  let raw: Raw;
  try {
    raw = parseToml(source) as Raw;
  } catch (e) {
    problems.push(`tables.toml: ${String(e)}`);
    return out;
  }
  for (const [k, v] of readPublished(raw, problems)) published.set(k, v);
  for (const t of rows(raw.table)) {
    const id = text(t.id);
    const need = ["database", "table", "name", "entity", "time", "frame"].filter((k) => !text(t[k]));
    if (!id || need.length) {
      problems.push(`tables.toml: table ${id ?? "?"} lacks ${need.join(", ") || "an id"}`);
      continue;
    }
    const f = t.filter as Raw | undefined;
    const code = (f?.code ?? {}) as Raw;
    const filter = f
      ? { note: text(f.note) ?? "", columns: list(f.columns).map((c) => c.toLowerCase()), code: Object.fromEntries(LANGS.map((l) => [l, text(code[l]) ?? ""])) as Record<Lang, string> }
      : null;
    if (filter) for (const l of LANGS) if (!filter.code[l]) problems.push(`tables.toml: ${id}'s filter has no ${l}`);
    const fields: Record<string, string> = {};
    for (const [k, v] of Object.entries((t.fields ?? {}) as Raw)) if (typeof v === "string") fields[k.toLowerCase()] = v;
    out.set(id, {
      id,
      database: text(t.database)!,
      tableId: text(t.table)!,
      name: text(t.name)!,
      entity: text(t.entity)!.toLowerCase(),
      entityText: t.entity_text === true,
      time: text(t.time)!.toLowerCase(),
      period: t.period === "month" ? "month" : "year",
      frame: text(t.frame)!,
      filter,
      latest: text((t.latest as Raw | undefined)?.by) ? { by: text((t.latest as Raw).by)!.toLowerCase(), note: text((t.latest as Raw).note) ?? "" } : null,
      fields,
      dates: list(t.dates).map((c) => c.toLowerCase()),
      texts: list(t.texts).map((c) => c.toLowerCase()),
    });
    for (const c of [...list(t.dates), ...list(t.texts)]) if (!fields[c.toLowerCase()]) problems.push(`tables.toml: ${id} names "${c}" as a date or a text, which is not a field of it`);
  }
  return out;
}

const NAME = /^[a-z][a-z0-9_]{0,23}$/;
const SECTIONS = ["Definition", "Variants in the literature", "Notes", "Code", "References"];
const REQUIRED = new Set(["Definition", "Variants in the literature"]);
const FRONT = new Set(["id", "name", "area", "table", "fields", "aliases", "summary", "choices", "range"]);

/** A value of the front matter, which is flat: text (quoted or not), a list in brackets, or a map in braces of numbers and text. */
function yamlValue(v: string): unknown {
  v = v.trim();
  const scalar = (s: string): unknown => {
    s = s.trim();
    if (s.startsWith('"')) return JSON.parse(s);
    if (/^-?\d+(\.\d+)?$/.test(s)) return Number(s);
    return s;
  };
  // Commas inside quotes are not separators.
  const items = (s: string) => (s.trim() ? (s.match(/"(?:[^"\\]|\\.)*"|[^,]+/g) ?? []).map((x) => x.trim()).filter(Boolean) : []);
  if (v.startsWith("[") && v.endsWith("]")) return items(v.slice(1, -1)).map(scalar);
  if (v.startsWith("{") && v.endsWith("}"))
    return Object.fromEntries(
      items(v.slice(1, -1)).map((kv) => {
        const i = kv.indexOf(":");
        return [kv.slice(0, i).trim(), scalar(kv.slice(i + 1))];
      }),
    );
  return scalar(v);
}

/** A table row's cells: split on bars outside maths that are not escaped. */
export function cells(line: string): string[] {
  const out: string[] = [];
  let cur = "";
  let math = false;
  const s = line.trim().replace(/^\|/, "").replace(/\|$/, "");
  for (let i = 0; i < s.length; i++) {
    const c = s[i];
    if (c === "\\" && s[i + 1] === "|" && !math) {
      cur += "|";
      i++;
    } else if (c === "\\" && math) {
      cur += c + (s[i + 1] ?? "");
      i++;
    } else if (c === "$") {
      math = !math;
      cur += c;
    } else if (c === "|" && !math) {
      out.push(cur.trim());
      cur = "";
    } else cur += c;
  }
  out.push(cur.trim());
  return out;
}

const KEY = /^(?:[a-z][a-z0-9]*|common(?:-[a-z0-9_]+)?|code:[a-z0-9_]+)$/;

function readReferences(text: string, where: string, problems: string[]): Reference[] {
  const out: Reference[] = [];
  for (const line of text.split("\n")) {
    if (!line.trim()) continue;
    if (/^\s{2,}\S/.test(line) && out.length) {
      out[out.length - 1].note = [out[out.length - 1].note, line.trim()].filter(Boolean).join(" ");
      continue;
    }
    const m = /^- \[([a-z][a-z0-9]*)\] (.+?) \((\d{4})\)\. (.+)$/.exec(line);
    if (!m) {
      problems.push(`${where}: a reference is "- [key] Authors (year). Title. *Journal*. doi:…", not "${line.trim().slice(0, 60)}"`);
      continue;
    }
    let rest = m[4];
    let doi: string | null = null;
    let journal: string | null = null;
    const d = /\s*doi:(\S+)\s*$/.exec(rest);
    if (d) {
      doi = d[1];
      rest = rest.slice(0, d.index);
    }
    const j = /\s*\*([^*]+)\*\.?\s*$/.exec(rest);
    if (j) {
      journal = j[1];
      rest = rest.slice(0, j.index);
    }
    out.push({ key: m[1], authors: m[2], year: Number(m[3]), title: rest.trim().replace(/\.$/, ""), journal, doi, note: null });
  }
  return out;
}

function readEntry(file: string, source: string, tables: Map<string, Table>, published: Map<string, Published>, problems: string[]): Entry | null {
  const fm = /^---\n([\s\S]*?)\n---\n/.exec(source);
  if (!fm) {
    problems.push(`${file}: no front matter (between two "---" lines)`);
    return null;
  }
  const raw: Record<string, unknown> = {};
  for (const line of fm[1].split("\n")) {
    if (!line.trim()) continue;
    const i = line.indexOf(":");
    const k = line.slice(0, i).trim();
    if (i < 0 || !FRONT.has(k)) {
      problems.push(`${file}: "${line.trim()}" is not one of the front matter's keys (${[...FRONT].join(", ")})`);
      continue;
    }
    try {
      raw[k] = yamlValue(line.slice(i + 1));
    } catch {
      problems.push(`${file}: the front matter's ${k} cannot be read`);
    }
  }
  const id = text(raw.id);
  const need = ["name", "area", "summary", "table"].filter((k) => !text(raw[k]));
  if (!id || need.length) {
    problems.push(`${file}: lacks ${need.join(", ") || "an id"}`);
    return null;
  }
  if (!NAME.test(id)) problems.push(`${file}: the id "${id}" is not a variable's name (lower case, at most 24 characters)`);
  if (file.replace(/\.md$/, "") !== id) problems.push(`${file}: the id is "${id}", not the file's name`);
  const table = tables.get(text(raw.table)!);
  if (!table) problems.push(`${file}: no table "${raw.table}" in tables.toml`);
  const fields = list(raw.fields).map((f) => f.toLowerCase());
  if (!fields.length) problems.push(`${file}: no fields`);
  if (table) for (const f of fields) if (!table.fields[f] && f !== table.entity && f !== table.time) problems.push(`${file}: "${f}" is not a field of ${table.id}`);
  const choices = list(raw.choices);
  if (!choices.length) problems.push(`${file}: no choices (the variants table's middle columns)`);

  // The sections, in order.
  const body = source.slice(fm[0].length);
  const parts = body.split(/^## (.+)$/m);
  if (parts[0].trim()) problems.push(`${file}: text before the first section`);
  const sections = new Map<string, string>();
  let last = -1;
  for (let i = 1; i < parts.length; i += 2) {
    const name = parts[i].trim();
    const at = SECTIONS.indexOf(name);
    if (at < 0) problems.push(`${file}: "${name}" is not a section a page has (${SECTIONS.join(", ")})`);
    else if (at <= last) problems.push(`${file}: "${name}" is out of order (${SECTIONS.join(", ")})`);
    else {
      last = at;
      sections.set(name, parts[i + 1].trim());
    }
  }
  for (const s of REQUIRED) if (!sections.has(s)) problems.push(`${file}: no "${s}" section`);

  const references = sections.has("References") ? readReferences(sections.get("References")!, file, problems) : [];
  const refKeys = new Set(references.map((r) => r.key));
  if (refKeys.size < references.length) problems.push(`${file}: two references have one key`);

  // The variants table.
  const variants: Row[] = [];
  const lines = (sections.get("Variants in the literature") ?? "").split("\n").filter((l) => l.trim().startsWith("|"));
  if (lines.length < 3) problems.push(`${file}: the variants table needs a header, its rule and a row`);
  else {
    const head = cells(lines[0]);
    const want = ["Source", ...choices, "Where"];
    if (head.join("|") !== want.join("|")) problems.push(`${file}: the variants table's header is "${head.join(" | ")}", not "${want.join(" | ")}"`);
    for (const l of lines.slice(2)) {
      const c = cells(l);
      if (c.length !== want.length) {
        problems.push(`${file}: a variants row has ${c.length} cells, not ${want.length}: "${l.slice(0, 50)}"`);
        continue;
      }
      const key = /^\[([^\]]+)\]$/.exec(c[0])?.[1] ?? "";
      if (!KEY.test(key)) problems.push(`${file}: "${c[0]}" is not a source's key ([paperkey], [common], [common-name] or [code:id])`);
      else if (key.startsWith("code:") && !published.has(key.slice(5))) problems.push(`${file}: no published code "${key.slice(5)}" in tables.toml`);
      else if (!key.startsWith("code:") && !key.startsWith("common") && !refKeys.has(key)) problems.push(`${file}: the key [${key}] is not in the References`);
      // Published code may be read in more than one of its files; a paper or a common definition is one row.
      if (!key.startsWith("code:") && variants.some((v) => v.key === key)) problems.push(`${file}: two variants rows have the key [${key}]`);
      if (!c.at(-1)) problems.push(`${file}: the variants row [${key}] says nowhere where ("—" when it is not known)`);
      variants.push({ key, cells: c.slice(1, -1), where: c.at(-1)! });
    }
  }

  // The code: whose variant, and a block a language.
  let code: Entry["code"] = null;
  if (sections.has("Code")) {
    const c = sections.get("Code")!;
    const follows = /^Follows: \[([^\]]+)\]$/m.exec(c)?.[1] ?? "";
    if (!follows) problems.push(`${file}: the code does not say which variant it follows ("Follows: [key]")`);
    else if (!variants.some((v) => v.key === follows)) problems.push(`${file}: the code follows [${follows}], which is not a variants row`);
    const blocks: Partial<Record<Lang, string>> = {};
    const subs = c.split(/^### (.+)$/m);
    for (let i = 1; i < subs.length; i += 2) {
      const lang = LANG_HEADINGS[subs[i].trim().toLowerCase()];
      const fence = /^(`{3,})[a-z]*\n([\s\S]*?)\n\1\s*$/.exec(subs[i + 1].trim());
      if (!lang) problems.push(`${file}: "${subs[i].trim()}" is not a language the code is given in (${LANGS.join(", ")})`);
      else if (!fence) problems.push(`${file}: the ${subs[i].trim()} code is not one fenced block`);
      else if (blocks[lang]) problems.push(`${file}: the ${subs[i].trim()} code is given twice`);
      else blocks[lang] = fence[2];
    }
    if (!Object.keys(blocks).length) problems.push(`${file}: a Code section with no code`);
    code = { follows, blocks };
  }


  const r = raw.range as Record<string, unknown> | undefined;
  return {
    id,
    name: text(raw.name)!,
    area: text(raw.area)!,
    summary: text(raw.summary)!,
    aliases: list(raw.aliases).map((a) => a.toLowerCase()),
    table: text(raw.table)!,
    fields,
    choices,
    range: r && typeof r === "object" ? { min: typeof r.min === "number" ? r.min : null, max: typeof r.max === "number" ? r.max : null, note: text(r.note) } : null,
    definition: sections.get("Definition") ?? "",
    variants,
    notes: sections.get("Notes") || null,
    code,
    references,
  };
}

/** The headings the areas are gathered under (`[[group]]` in tables.toml); an area under none is under the last, "Other". */
function readGroups(source: string, areas: string[], problems: string[]): { name: string; areas: string[] }[] {
  let raw: Raw = {};
  try {
    raw = parseToml(source) as Raw;
  } catch {
    // Said already, where the tables were read.
  }
  const out: { name: string; areas: string[] }[] = [];
  const placed = new Set<string>();
  for (const g of rows(raw.group)) {
    const name = text(g.name);
    if (!name) {
      problems.push("tables.toml: a group needs a name");
      continue;
    }
    const mine = list(g.areas).filter((a) => areas.includes(a) && !placed.has(a));
    for (const a of mine) placed.add(a);
    if (mine.length) out.push({ name, areas: mine });
  }
  const rest = areas.filter((a) => !placed.has(a));
  if (rest.length) out.push({ name: "Other", areas: rest });
  return out;
}

/** The book, from its files' text: `tables.toml`, and each entry by its file's name. */
export function read(tablesSource: string, entrySources: Record<string, string>): Catalogue {
  const problems: string[] = [];
  // The same book however the files' lines end, so a block's text, and the mark of it, do not depend on the checkout.
  const lf = (text: string) => text.replace(/\r\n?/g, "\n");
  const published = new Map<string, Published>();
  const tables = readTables(lf(tablesSource), problems, published);
  const entries: Entry[] = [];
  for (const file of Object.keys(entrySources).sort()) {
    const e = readEntry(file, lf(entrySources[file]), tables, published, problems);
    if (!e) continue;
    if (entries.some((x) => x.id === e.id)) problems.push(`${file}: another entry has the id "${e.id}"`);
    else if (tables.has(e.table)) entries.push(e);
  }
  entries.sort((a, b) => a.name.localeCompare(b.name));
  const areas = [...new Set(entries.map((e) => e.area))].sort();
  const groups = readGroups(lf(tablesSource), areas, problems);
  return { tables, published, entries, areas, groups, problems };
}

/** A dataset of the project's, as the app tells of it (src-tauri/src/commands/measures.rs). */
export interface Dataset {
  path: string;
  name: string;
  format: string;
  columns: string[];
  identities: { database: string; name: string; family: string; table: string | null; table_name: string | null; evidence: string[] }[];
}

/** How a dataset serves a measure. */
export interface Fit {
  /** It is the measure's table: CRSP's monthly file, not its daily one. */
  from: boolean;
  /** The fields it lacks. */
  missing: string[];
  /** Its own name for each field it has, by the field's lower-case name. */
  names: Record<string, string>;
}

export function fit(entry: Entry, table: Table, data: Dataset): Fit {
  const have = new Map(data.columns.map((c) => [c.toLowerCase(), c]));
  const names: Record<string, string> = {};
  for (const [lc, c] of have) names[lc] = c;
  return { from: data.identities.some((i) => i.database === table.database && i.table === table.tableId), missing: entry.fields.filter((f) => !have.has(f)), names };
}

/** Whether a dataset is the measure's table and has all it needs. */
export const ready = (f: Fit) => f.from && f.missing.length === 0;

/** The entries a search finds: every word in the name, the summary, an alias, a field or an author. */
export function search(book: Catalogue, query: string): Entry[] {
  const words = query.toLowerCase().split(/\s+/).filter(Boolean);
  if (!words.length) return book.entries;
  return book.entries.filter((e) => {
    const hay = [e.name, e.summary, e.area, e.id, ...e.aliases, ...e.fields, ...e.references.map((s) => `${s.authors} ${s.year}`)].join(" ").toLowerCase();
    return words.every((w) => hay.includes(w));
  });
}
