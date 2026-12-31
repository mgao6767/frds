// A fix to paste, for issues whose remedy is plain: codes for missing set to
// missing, placeholder dates set to missing, codes padded back with zeros,
// spellings made one, copies of rows dropped. Written for Stata, R, Python
// (pandas) and SAS, on the dataset as loaded (`df` in R and Python; a data
// step in SAS). Issues that need judgement (a value far off, an order broken)
// have none: the condition picks their rows out instead.

import type { Issue } from "./types.ts";

export type FixLanguage = "stata" | "r" | "python" | "sas";
export const FIX_LANGUAGES: [FixLanguage, string][] = [
  ["stata", "Stata"],
  ["r", "R"],
  ["python", "Python"],
  ["sas", "SAS"],
];

const STORE = "frds.dataCheck.fixLanguage";

export function fixLanguage(): FixLanguage {
  try {
    const v = localStorage.getItem(STORE);
    if (FIX_LANGUAGES.some(([k]) => k === v)) return v as FixLanguage;
  } catch {
    /* storage unavailable */
  }
  return "stata";
}

export function setFixLanguage(l: FixLanguage): void {
  try {
    localStorage.setItem(STORE, l);
  } catch {
    /* storage unavailable */
  }
}

/** A number as code: no thousands separators, no exponent where avoidable. */
const num = (x: number) => (Number.isInteger(x) ? String(x) : String(Number(x.toPrecision(12))));
/** Text in double quotes, for R and Python; single for SAS. */
const dq = (s: string) => `"${s.replace(/\\/g, "\\\\").replace(/"/g, '\\"')}"`;
/** Text for Stata, which has no backslash escapes: in compound quotes, so a quote within is itself, and with
 * the signs that start a macro (`$`, a backtick) held off. */
const stq = (s: string) => "`\"" + s.replace(/[$`]/g, "\\$&") + "\"'";
const sq = (s: string) => `'${s.replace(/'/g, "''")}'`;
/** A column in R: `df$x` where the name allows, else `df[["x"]]`. */
const rcol = (c: string) => (/^[A-Za-z.][A-Za-z0-9._]*$/.test(c) ? `df$${c}` : `df[[${dq(c)}]]`);
const pycol = (c: string) => `df[${dq(c)}]`;
/** SAS names that are not plain: as name literals. */
const sas = (c: string) => (/^[A-Za-z_][A-Za-z0-9_]*$/.test(c) ? c : `${sq(c)}n`);
const MONTHS = ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"];

/** Variants mapped to the form most often written: [variant, main]. */
function mapping(i: Issue): [string, string][] {
  const p = i.p as { groups?: [string, number][][]; pairs?: [string, number, string, number][]; map?: [string, string][] };
  // Every variant, where the check gave them all; else those shown.
  if (p.map?.length) return p.map;
  if (i.kind === "text-variants") return (p.groups ?? []).flatMap((g) => g.slice(1).map(([v]) => [v, g[0][0]] as [string, string]));
  if (i.kind === "misspelt") return (p.pairs ?? []).map(([rare, , common]) => [rare, common]);
  return [];
}

/** The fix for an issue in a language, or null where there is no plain one. */
export function fixCode(i: Issue, lang: FixLanguage, dtypeOf: (column: string) => string): string | null {
  const p = i.p as Record<string, any>;
  const col = i.column ?? "";
  switch (i.kind) {
    case "missing-code": {
      const cols: string[] = p.columns?.length ? p.columns : [col];
      const v = num(Number(p.value));
      if (lang === "stata") return `mvdecode ${cols.join(" ")}, mv(${v})`;
      if (lang === "r") return cols.map((c) => `${rcol(c)}[${rcol(c)} %in% ${v}] <- NA`).join("\n");
      if (lang === "python") return `df[${JSON.stringify(cols)}] = df[${JSON.stringify(cols)}].replace(${v}, float("nan"))`;
      return cols.map((c) => `if ${sas(c)} = ${v} then ${sas(c)} = .;`).join("\n");
    }
    case "placeholder-date": {
      const d = String(p.date);
      const [y, m, day] = d.split("-").map(Number);
      const ts = /^TIMESTAMP/i.test(dtypeOf(col));
      if (lang === "stata") {
        const lit = `${String(day).padStart(2, "0")}${MONTHS[m - 1]}${y}`;
        return ts ? `replace ${col} = . if dofc(${col}) == td(${lit})` : `replace ${col} = . if ${col} == td(${lit})`;
      }
      if (lang === "r") return ts ? `${rcol(col)}[as.Date(${rcol(col)}) == as.Date(${dq(d)})] <- NA` : `${rcol(col)}[${rcol(col)} == as.Date(${dq(d)})] <- NA`;
      if (lang === "python") return ts ? `df.loc[${pycol(col)}.dt.normalize() == ${dq(d)}, ${dq(col)}] = pd.NaT` : `df.loc[${pycol(col)} == ${dq(d)}, ${dq(col)}] = pd.NaT`;
      const lit = `'${String(day).padStart(2, "0")}${MONTHS[m - 1].toUpperCase()}${y}'d`;
      return ts ? `if datepart(${sas(col)}) = ${lit} then ${sas(col)} = .;` : `if ${sas(col)} = ${lit} then ${sas(col)} = .;`;
    }
    case "zeros-lost": {
      const n = Number(p.length);
      const zeros = "0".repeat(n);
      if (lang === "stata") return `replace ${col} = substr("${zeros}" + ${col}, -${n}, .) if strlen(${col}) < ${n} & regexm(${col}, "^[0-9]+$")`;
      if (lang === "r") return `short <- grepl("^[0-9]+$", ${rcol(col)}) & nchar(${rcol(col)}) < ${n}\n${rcol(col)}[short] <- paste0(strrep("0", ${n} - nchar(${rcol(col)}[short])), ${rcol(col)}[short])`;
      if (lang === "python") return `short = ${pycol(col)}.str.fullmatch(r"[0-9]+", na=False)\ndf.loc[short, ${dq(col)}] = ${pycol(col)}[short].str.zfill(${n})`;
      return `if prxmatch('/^[0-9]+$/', strip(${sas(col)})) and length(${sas(col)}) < ${n} then ${sas(col)} = put(input(${sas(col)}, ${n}.), z${n}.);`;
    }
    case "text-variants":
    case "misspelt": {
      const map = mapping(i);
      if (!map.length) return null;
      if (lang === "stata") return map.map(([v, to]) => `replace ${col} = ${stq(to)} if ${col} == ${stq(v)}`).join("\n");
      if (lang === "r") return map.map(([v, to]) => `${rcol(col)}[${rcol(col)} %in% ${dq(v)}] <- ${dq(to)}`).join("\n");
      if (lang === "python") return `${pycol(col)} = ${pycol(col)}.replace({${map.map(([v, to]) => `${dq(v)}: ${dq(to)}`).join(", ")}})`;
      return map.map(([v, to]) => `if ${sas(col)} = ${sq(v)} then ${sas(col)} = ${sq(to)};`).join("\n");
    }
    case "repeated-rows":
      if (lang === "stata") return "duplicates drop";
      if (lang === "r") return "df <- df[!duplicated(df), ]";
      if (lang === "python") return "df = df.drop_duplicates()";
      return "proc sort data=have out=want noduprecs;\n  by _all_;\nrun;";
  }
  return null;
}
