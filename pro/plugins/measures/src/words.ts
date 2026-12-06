// The plugin's words, in the languages frds ships. The entries themselves
// (names, summaries, notes) are in English.

import type { MathWords } from "./draw.ts";

export interface Words {
  title: string;
  hint: string;
  panel: string;
  search: string;
  onlyReady: string;
  count(n: number): string;
  noMatch: string;
  pick: string;
  recipe: string;
  definition: string;
  how: string;
  variants: string;
  standard: string;
  fields: string;
  yourColumn: string;
  notInFile: string;
  firm: string;
  period: string;
  written: string;
  noFile: string;
  ready: string;
  lacks(columns: string): string;
  code: string;
  copy: string;
  copied: string;
  care: string;
  sources: string;
  against: string;
  againstWhat: string;
  same: string;
  sameFormula: string;
  noCode: string;
  valuesHeld: string;
  differs: string;
  origin(what: string): string;
  range(min: number | null, max: number | null, note: string | null): string;
  /** The words a formula is written with. */
  math: MathWords;
  openDoi: string;
  all: string;
  checked(langs: string, on: string, date: string): string;
  stataNotRun: string;
  notChecked: string;
  noData: string;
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
  hint: "A reference book of measures, with code for your own data",
  panel: "Measures",
  search: "Search measures, fields, authors",
  onlyReady: "This project's data can make",
  count: (n) => (n === 1 ? "1 measure" : `${n} measures`),
  noMatch: "No measure matches.",
  pick: "Pick a measure to see how it is defined and built.",
  recipe: "Recipe",
  definition: "Definition",
  how: "How it is built",
  variants: "Variants",
  standard: "Standard",
  fields: "Fields",
  yourColumn: "In your file",
  notInFile: "not in the file",
  firm: "the firm, or security",
  period: "the period",
  written: "Written for",
  noFile: "No file in particular",
  ready: "ready",
  lacks: (c) => `lacks ${c}`,
  code: "Code",
  copy: "Copy",
  copied: "Copied",
  care: "Take care",
  sources: "Sources",
  against: "Read against published code",
  againstWhat: "The definition was held, line by line, against code scholars have published. Same formula: the formula is the same, and what differs is what the code does with missing data or which records it keeps.",
  same: "Same",
  sameFormula: "Same formula",
  valuesHeld: "Values",
  noCode: "No published code was found to read this definition against.",
  differs: "Differs",
  origin: (w) => `Definition from the ${w}.`,
  range: (min, max, note) =>
    `Expected ${min !== null && max !== null ? `between ${min} and ${max}` : min !== null ? `to be ${min} or more` : `to be ${max} or less`}${note ? `, ${note}` : ""}. A value outside comes from an unusual input, such as a negative amount, and is worth a look.`,
  math: { orMissing: (x, y) => `${x}\\;\\text{or}\\;${y}\\;\\text{if missing}`, where: "where", otherwise: "otherwise", if: "if", same: "same" },
  openDoi: "Open the paper at doi.org, in the browser",
  all: "All measures",
  checked: (langs, on, date) => `The ${langs} code was run on ${on} on ${date} and gave the same values, row by row.`,
  stataNotRun: "The Stata code is written from the same formula and was not run.",
  notChecked: "This entry's code has not been run on real data.",
  noData: "No dataset in this project is recognised as one this measure is built from. The code is written for no file in particular.",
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
  hint: "指标手册，并按你的数据生成代码",
  panel: "指标",
  search: "搜索指标、字段、作者",
  onlyReady: "本项目数据可构建",
  count: (n) => `${n} 个指标`,
  noMatch: "没有匹配的指标。",
  pick: "选择一个指标，查看其定义与构建方法。",
  recipe: "步骤",
  definition: "定义",
  how: "构建方法",
  variants: "变体",
  standard: "标准",
  fields: "字段",
  yourColumn: "你的文件中",
  notInFile: "文件中没有",
  firm: "公司或证券",
  period: "期间",
  written: "代码针对",
  noFile: "不针对具体文件",
  ready: "可用",
  lacks: (c) => `缺少 ${c}`,
  code: "代码",
  copy: "复制",
  copied: "已复制",
  care: "注意",
  sources: "出处",
  against: "与已公开的代码对照",
  againstWhat: "此定义已与学者公开的代码逐行对照。“公式相同”指公式一致，不同之处在于对缺失值的处理或样本的筛选。",
  same: "相同",
  sameFormula: "公式相同",
  valuesHeld: "数值",
  noCode: "未找到可供对照的已公开代码。",
  differs: "不同",
  origin: (w) => `定义取自 ${w}。`,
  range: (min, max, note) => `通常${min !== null && max !== null ? `介于 ${min} 与 ${max} 之间` : min !== null ? `不小于 ${min}` : `不大于 ${max}`}${note ? `（${note}）` : ""}。超出范围的值源于异常的输入（如负数），值得检查。`,
  math: { orMissing: (x, y) => `${x}\\;\\text{，缺失时取}\\;${y}`, where: "当", otherwise: "否则", if: "当", same: "同" },
  openDoi: "在浏览器中打开该论文（doi.org）",
  all: "全部指标",
  checked: (langs, on, date) => `${langs} 代码已于 ${date} 在 ${on} 上运行，逐行结果一致。`,
  stataNotRun: "Stata 代码由同一公式生成，未运行。",
  notChecked: "此条目的代码尚未在真实数据上运行。",
  noData: "本项目中没有识别出可构建此指标的数据集。代码不针对具体文件。",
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
