// The plugin's words, in the languages frds ships. The entries themselves
// (names, summaries, definitions, notes) are in English.

export interface Words {
  title: string;
  hint: string;
  panel: string;
  search: string;
  onlyReady: string;
  count(n: number): string;
  noMatch: string;
  pick: string;
  definition: string;
  variantsLit: string;
  source: string;
  where: string;
  /** A row of the variants table that is no paper's: the main definition, or a named one. */
  commonUse: string;
  /** Published code a row is: "Code: Jensen, Kelly and Pedersen (2023)". */
  publishedCode(who: string): string;
  fields: string;
  yourColumn: string;
  notInFile: string;
  firm: string;
  period: string;
  lacks(columns: string): string;
  code: string;
  /** Which row of the variants table the code follows. */
  follows(source: string): string;
  /** The code uses the table's field names, not a file's. */
  asWritten: string;
  copy: string;
  copied: string;
  notes: string;
  references: string;
  range(min: number | null, max: number | null, note: string | null): string;
  openDoi: string;
  all: string;
  checked(langs: string, on: string, date: string): string;
  stataNotRun: string;
  notChecked: string;
  needs: string;
  looksLike: string;
  by: string;
  notKnown: string;
  notKnownHow: string;
  canMake(n: number): string;
  noneReady: string;
  noneForTable(tables: string): string;
  needsMore(n: number): string;
  statusReady: string;
  statusPartial: string;
  needsPro: string;
}

const LANG: Record<string, string> = { stata: "Stata", sas: "SAS", r: "R", python: "Python", sql: "SQL" };
export const langName = (l: string) => LANG[l] ?? l;
const listed = (items: string[], and: string) => (items.length < 2 ? items.join("") : `${items.slice(0, -1).join(", ")} ${and} ${items[items.length - 1]}`);

const en: Words = {
  title: "Measures",
  hint: "A reference book of the measures used in the literature",
  panel: "Measures",
  search: "Search measures, fields, authors",
  onlyReady: "This project's data can make",
  count: (n) => (n === 1 ? "1 measure" : `${n} measures`),
  noMatch: "No measure matches.",
  pick: "Pick a measure to see how the literature defines it.",
  definition: "Definition",
  variantsLit: "Variants in the literature",
  source: "Source",
  where: "Where",
  commonUse: "In common use",
  publishedCode: (who) => `Code: ${who}`,
  fields: "Fields",
  yourColumn: "In your file",
  notInFile: "not in the file",
  firm: "the firm, or security",
  period: "the period",
  lacks: (c) => `lacks ${c}`,
  code: "Code",
  follows: (s) => `This code follows ${s}.`,
  asWritten: "The code names the table's fields as WRDS does. Where your file names its columns otherwise, rename them first.",
  copy: "Copy",
  copied: "Copied",
  notes: "Notes",
  references: "References",
  range: (min, max, note) =>
    `Expected ${min !== null && max !== null ? `between ${min} and ${max}` : min !== null ? `to be ${min} or more` : `to be ${max} or less`}${note ? `, ${note}` : ""}. A value outside comes from an unusual input, such as a negative amount, and is worth a look.`,
  openDoi: "Open the paper at doi.org, in the browser",
  all: "All measures",
  checked: (langs, on, date) => `The ${langs} code was run on ${on} on ${date} and gave the same values, row by row.`,
  stataNotRun: "The Stata code was not run.",
  notChecked: "This code has not been run on real data.",
  needs: "Built from",
  looksLike: "This looks like",
  by: "by",
  notKnown: "frds does not recognise where this file comes from.",
  notKnownHow: "Measures are offered for files from Compustat Fundamentals Annual and the CRSP Monthly Stock File. The Measures page on the toolbar has the whole book.",
  canMake: (n) => (n === 1 ? "This file can make 1 measure" : `This file can make ${n} measures`),
  noneReady: "This file has not all the columns of any measure.",
  noneForTable: (tables) => `The book has no measures built from this table yet. They are offered for: ${tables}.`,
  needsMore: (n) => (n === 1 ? "1 more needs columns the file lacks" : `${n} more need columns the file lacks`),
  statusReady: "This project's data can make it",
  statusPartial: "This project's data lacks some of its fields",
  needsPro: "Measures is part of frds Pro.",
};

const zh: Words = {
  title: "指标",
  hint: "文献中所用指标的参考手册",
  panel: "指标",
  search: "搜索指标、字段、作者",
  onlyReady: "本项目数据可构建",
  count: (n) => `${n} 个指标`,
  noMatch: "没有匹配的指标。",
  pick: "选择一个指标，查看文献如何定义它。",
  definition: "定义",
  variantsLit: "文献中的不同定义",
  source: "出处",
  where: "位置",
  commonUse: "常用定义",
  publishedCode: (who) => `代码：${who}`,
  fields: "字段",
  yourColumn: "你的文件中",
  notInFile: "文件中没有",
  firm: "公司或证券",
  period: "期间",
  lacks: (c) => `缺少 ${c}`,
  code: "代码",
  follows: (s) => `此代码依照：${s}。`,
  asWritten: "代码使用 WRDS 的字段名。若你的文件列名不同，请先重命名。",
  copy: "复制",
  copied: "已复制",
  notes: "注意",
  references: "参考文献",
  range: (min, max, note) => `通常${min !== null && max !== null ? `介于 ${min} 与 ${max} 之间` : min !== null ? `不小于 ${min}` : `不大于 ${max}`}${note ? `（${note}）` : ""}。超出范围的值源于异常的输入（如负数），值得检查。`,
  openDoi: "在浏览器中打开该论文（doi.org）",
  all: "全部指标",
  checked: (langs, on, date) => `${langs} 代码已于 ${date} 在 ${on} 上运行，逐行结果一致。`,
  stataNotRun: "Stata 代码未运行。",
  notChecked: "此代码尚未在真实数据上运行。",
  needs: "数据来源",
  looksLike: "此文件看起来是",
  by: "依据",
  notKnown: "frds 未能识别此文件的来源。",
  notKnownHow: "指标适用于 Compustat Fundamentals Annual 与 CRSP Monthly Stock File 的文件。工具栏上的“指标”页面有完整手册。",
  canMake: (n) => `此文件可构建 ${n} 个指标`,
  noneReady: "此文件不具备任何指标所需的全部列。",
  noneForTable: (tables) => `手册中尚无由此表构建的指标。目前适用于：${tables}。`,
  needsMore: (n) => `另有 ${n} 个指标缺少所需的列`,
  statusReady: "本项目数据可构建",
  statusPartial: "本项目数据缺少部分字段",
  needsPro: "指标是 frds Pro 的功能。",
};

export function words(locale: string | undefined): Words {
  return locale?.toLowerCase().startsWith("zh") ? zh : en;
}

/** "SAS, R, Python and SQL", in the language shown. */
export function langList(langs: string[], locale: string | undefined): string {
  return locale?.toLowerCase().startsWith("zh") ? langs.map(langName).join("、") : listed(langs.map(langName), "and");
}
