// The book as shipped with the plugin: the entries and tables of
// pro/measures, put into the module when it is built, and the record of the
// entries whose code was run on real data.

import { read, type Catalogue, type Entry } from "./catalogue.ts";
import { stamp } from "./emit.ts";
import tables from "../../../measures/tables.toml?raw";
import papers from "../../../measures/papers.json";
import verified from "../../../measures/verified.json";

const files = import.meta.glob("../../../measures/entries/*.toml", { query: "?raw", import: "default", eager: true }) as Record<string, string>;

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
  ran: string[];
  on: string;
  date: string;
}

/** The record of an entry's run, if the code run is the code written now. */
export function checked(entry: Entry): Checked | null {
  const r = (verified as Record<string, { code: string; ran: string[]; on: string; date: string }>)[entry.id];
  const table = catalogue().tables.get(entry.table);
  return r && table && r.code === stamp(entry, table) ? { ran: r.ran, on: r.on, date: r.date } : null;
}
