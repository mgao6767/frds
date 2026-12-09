// The book as shipped with the plugin: the entries and tables of
// pro/measures, put into the module when it is built, and the record of the
// entries whose code was run on real data.

import { mark, read, type Catalogue, type Entry, type Lang } from "./catalogue.ts";
import tables from "../../../measures/tables.toml?raw";
import papers from "../../../measures/papers.json";
import verified from "../../../measures/verified.json";

const files = import.meta.glob("../../../measures/entries/*.md", { query: "?raw", import: "default", eager: true }) as Record<string, string>;

let book: Catalogue | null = null;

export function catalogue(): Catalogue {
  book ??= read(tables, Object.fromEntries(Object.entries(files).map(([path, text]) => [path.split("/").pop()!, text])));
  return book;
}

/** A paper as Crossref has it: the authors' full names, the volume, the issue and the pages. */
export interface Paper {
  authors?: { given: string; family: string }[];
  volume?: string;
  issue?: string;
  pages?: string;
}

/** What Crossref has of a paper, by its DOI; null where it was not found there. */
export const paper = (doi: string): Paper | null => (papers as Record<string, Paper>)[doi.toLowerCase()] ?? null;

/** A run of an entry's code on real data: the languages that were run and agreed, on what, and when. */
export interface Checked {
  ran: Lang[];
  on: string;
  date: string;
}

/** The record of an entry's run, for the languages whose code is still the code that was run. */
export function checked(entry: Entry): Checked | null {
  const r = (verified as Record<string, { ran: Lang[]; on: string; date: string; code: Partial<Record<Lang, string>> }>)[entry.id];
  if (!r || !entry.code) return null;
  const ran = r.ran.filter((l) => entry.code!.blocks[l] !== undefined && r.code[l] === mark(entry.code!.blocks[l]!));
  return ran.length ? { ran, on: r.on, date: r.date } : null;
}
