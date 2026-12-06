// The book of measures: the entries (pro/measures/entries, one file each)
// and the tables they are built from (pro/measures/tables.toml), read and
// checked; and which of a project's datasets an entry can be built from.

import { parse as parseToml } from "smol-toml";
import { columns, parse, unwritable, type Node } from "./formula.ts";

export type Lang = "stata" | "sas" | "r" | "python" | "sql";
export const LANGS: Lang[] = ["stata", "sas", "r", "python", "sql"];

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

export interface Step {
  /** The variable made. */
  name: string;
  label: string | null;
  expr: string;
  tree: Node;
  /**
   * When set, the step is a sum: of `tree` over the records that have the
   * same value of this and are of the same period (a firm's industry's
   * sales). Missing where this is missing, or where no record has a value.
   */
  within: Node | null;
}

export interface Variant {
  id: string;
  name: string;
  note: string | null;
  /** In order; the last is the measure itself. */
  steps: Step[];
  /** The table's fields used, in the order they come up. */
  fields: string[];
  /** Whether a step looks at an earlier period, so the firm and the period are needed too. */
  lags: boolean;
  /** Whether a step sums within a group, so the period is needed too. */
  groups: boolean;
}

export interface Source {
  authors: string;
  year: number;
  title: string;
  journal: string | null;
  doi: string | null;
  note: string | null;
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

/** An entry's definition held against a file of published code. */
export interface Against {
  code: string;
  /** The file, and where in it. */
  file: string;
  /**
   * Whether that code builds the measure as the entry does: "same" in all;
   * "formula" when the formula is the same and what differs is what it does
   * with missing data or which records it keeps; "differs" when the formula does.
   */
  verdict: "same" | "formula" | "differs";
  /** How it differs, or what else to know. */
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
  /** A formula, which code is written from; or a recipe, whose code the entry gives. */
  kind: "formula" | "recipe";
  /** The standard first. A recipe has one, with no steps. */
  variants: Variant[];
  notes: string[];
  sources: Source[];
  /** Where the entry's definition was taken from, when not from the sources read directly. */
  origin: string | null;
  /** The published code the definition was read against, line by line. */
  against: Against[];
  /** Where the entry's values, run on real data, were held against values a scholar has published: what was found. */
  values: string | null;
  /** What the values are expected to be, from the definition. */
  range: { min: number | null; max: number | null; note: string | null } | null;
  /** A recipe's steps in words, and its code. */
  how: string[];
  code: Partial<Record<Lang, string>>;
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

/** A variant's steps read, with what is wrong said under `where`. */
function readVariant(raw: Raw, id: string, name: string, result: string, table: Table | undefined, where: string, problems: string[]): Variant | null {
  const formula = text(raw.formula);
  if (!formula) {
    problems.push(`${where}: no formula`);
    return null;
  }
  const steps: Step[] = [];
  const made = new Set<string>();
  const fields: string[] = [];
  let lags = false;
  let groups = false;
  const add = (stepName: string, label: string | null, expr: string, group: string | null = null) => {
    let tree: Node;
    let within: Node | null = null;
    try {
      tree = parse(expr);
      if (group) within = parse(group);
    } catch (e) {
      problems.push(`${where}: ${(e as Error).message}`);
      return false;
    }
    if (within) {
      groups = true;
      // A sum is over the records as they are, before anything looks back; and the sums come first.
      if ([...columns(tree), ...columns(within)].some((c) => c.lag)) problems.push(`${where}: a sum within a group ("${stepName}") cannot look at an earlier period`);
      if (steps.some((s) => !s.within)) problems.push(`${where}: a sum within a group ("${stepName}") comes before the steps that are not`);
      const badGroup = unwritable(within);
      if (badGroup) problems.push(`${where}: ${badGroup} in "${group}"`);
      for (const c of columns(within)) {
        if (!made.has(c.name) && table && !table.fields[c.name]) problems.push(`${where}: "${c.name}" is not a field of ${table.id} or an earlier step`);
        if (!made.has(c.name) && !fields.includes(c.name)) fields.push(c.name);
      }
    }
    const bad = unwritable(tree);
    if (bad) problems.push(`${where}: ${bad} in "${expr}"`);
    if (!NAME.test(stepName)) problems.push(`${where}: "${stepName}" is not a name a step can have (lower case, at most 24 characters)`);
    if (made.has(stepName) || table?.fields[stepName]) problems.push(`${where}: step "${stepName}" has the name of a field or an earlier step`);
    for (const c of columns(tree)) {
      if (c.lag) lags = true;
      if (made.has(c.name)) continue;
      if (table && !table.fields[c.name]) problems.push(`${where}: "${c.name}" is not a field of ${table.id} or an earlier step`);
      if (!fields.includes(c.name)) fields.push(c.name);
    }
    steps.push({ name: stepName, label, expr, tree, within });
    made.add(stepName);
    return true;
  };
  for (const s of rows(raw.step)) {
    const stepName = text(s.name);
    const expr = text(s.expr);
    if (!stepName || !expr) {
      problems.push(`${where}: a step needs a name and an expr`);
      continue;
    }
    add(stepName, text(s.label), expr, text(s.within));
  }
  if (!add(result, name, formula, text(raw.within))) return null;
  return { id, name, note: text(raw.note), steps, fields, lags, groups };
}

function readEntry(file: string, source: string, tables: Map<string, Table>, published: Map<string, Published>, problems: string[]): Entry | null {
  let raw: Raw;
  try {
    raw = parseToml(source) as Raw;
  } catch (e) {
    problems.push(`${file}: ${String(e)}`);
    return null;
  }
  const id = text(raw.id);
  const need = ["name", "area", "summary", "table"].filter((k) => !text(raw[k]));
  if (!id || need.length) {
    problems.push(`${file}: lacks ${need.join(", ") || "an id"}`);
    return null;
  }
  if (!NAME.test(id)) problems.push(`${file}: the id "${id}" is not a variable's name (lower case, at most 24 characters)`);
  if (file.replace(/\.toml$/, "") !== id) problems.push(`${file}: the id is "${id}", not the file's name`);
  const table = tables.get(text(raw.table)!);
  if (!table) problems.push(`${file}: no table "${raw.table}" in tables.toml`);
  const kind = raw.kind === "recipe" ? "recipe" : "formula";
  const name = text(raw.name)!;
  const variants: Variant[] = [];
  const code: Partial<Record<Lang, string>> = {};
  if (kind === "formula") {
    const first = readVariant(raw, "standard", name, id, table, file, problems);
    if (!first) return null;
    variants.push(first);
    for (const v of rows(raw.variant)) {
      const vid = text(v.id);
      const vname = text(v.name);
      if (!vid || !vname || !NAME.test(vid)) {
        problems.push(`${file}: a variant needs an id (a variable's name) and a name`);
        continue;
      }
      const read = readVariant(v, vid, vname, `${id}_${vid}`.slice(0, 24), table, `${file} (${vid})`, problems);
      if (read) variants.push(read);
    }
  } else {
    const fields = list(raw.fields).map((f) => f.toLowerCase());
    for (const f of fields) if (table && !table.fields[f] && f !== table.entity && f !== table.time) problems.push(`${file}: "${f}" is not a field of ${table.id}`);
    variants.push({ id: "standard", name, note: null, steps: [], fields, lags: true, groups: false });
    const given = (raw.code ?? {}) as Raw;
    for (const l of LANGS) {
      const c = typeof given[l] === "string" ? (given[l] as string).replace(/^\n+|\s+$/g, "") : "";
      if (c) code[l] = c;
      else problems.push(`${file}: a recipe needs ${l} code`);
    }
    if (!list(raw.how).length) problems.push(`${file}: a recipe says how it is built, in "how"`);
  }
  const sources: Source[] = [];
  for (const s of rows(raw.source)) {
    const authors = text(s.authors);
    const title = text(s.title);
    if (!authors || !title || typeof s.year !== "number") {
      problems.push(`${file}: a source needs authors, a year and a title`);
      continue;
    }
    sources.push({ authors, year: s.year, title, journal: text(s.journal), doi: text(s.doi), note: text(s.note) });
  }
  const against: Against[] = [];
  for (const a of rows(raw.against)) {
    const code = text(a.code);
    const where = text(a.file);
    const verdict = a.verdict === "same" || a.verdict === "formula" || a.verdict === "differs" ? a.verdict : null;
    if (!code || !where || !verdict) {
      problems.push(`${file}: code a definition is read against needs a code, a file and a verdict (same, formula or differs)`);
      continue;
    }
    if (!published.has(code)) problems.push(`${file}: no published code "${code}" in tables.toml`);
    if (verdict !== "same" && !text(a.note)) problems.push(`${file}: code that is not the same (${where}) says how, in its note`);
    against.push({ code, file: where, verdict, note: text(a.note) });
  }
  const r = raw.range as Raw | undefined;
  return {
    id,
    name,
    area: text(raw.area)!,
    summary: text(raw.summary)!,
    aliases: list(raw.aliases).map((a) => a.toLowerCase()),
    table: text(raw.table)!,
    kind,
    variants,
    notes: list(raw.notes),
    sources,
    origin: text(raw.origin),
    against,
    values: text(raw.values),
    range: r ? { min: typeof r.min === "number" ? r.min : null, max: typeof r.max === "number" ? r.max : null, note: text(r.note) } : null,
    how: list(raw.how),
    code,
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
  // The same book however the files' lines end, so a recipe's code, and the mark of it, do not depend on the checkout.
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

/** How a dataset serves a variant of a measure. */
export interface Fit {
  /** It is the measure's table: CRSP's monthly file, not its daily one. */
  from: boolean;
  /** The fields it lacks (and the firm or period column, when the measure looks back). */
  missing: string[];
  /** Its own name for each field it has, by the field's lower-case name. */
  names: Record<string, string>;
}

/** The columns a variant needs of its table: its fields, and the firm and period when it looks back. */
export function needs(variant: Variant, table: Table): string[] {
  const all = [...variant.fields];
  if (variant.lags) for (const k of [table.entity, table.time]) if (!all.includes(k)) all.push(k);
  if (variant.groups && !all.includes(table.time)) all.push(table.time);
  return all;
}

export function fit(variant: Variant, table: Table, data: Dataset): Fit {
  const have = new Map(data.columns.map((c) => [c.toLowerCase(), c]));
  const names: Record<string, string> = {};
  for (const [lc, c] of have) names[lc] = c;
  return { from: data.identities.some((i) => i.database === table.database && i.table === table.tableId), missing: needs(variant, table).filter((f) => !have.has(f)), names };
}

/** Whether a dataset is the variant's table and has all it needs. */
export const ready = (f: Fit) => f.from && f.missing.length === 0;

/** The entries a search finds: every word in the name, the summary, an alias, a field or an author. */
export function search(book: Catalogue, query: string): Entry[] {
  const words = query.toLowerCase().split(/\s+/).filter(Boolean);
  if (!words.length) return book.entries;
  return book.entries.filter((e) => {
    const hay = [e.name, e.summary, e.area, e.id, ...e.aliases, ...e.variants.flatMap((v) => [v.name, ...v.fields]), ...e.sources.map((s) => `${s.authors} ${s.year}`)].join(" ").toLowerCase();
    return words.every((w) => hay.includes(w));
  });
}
