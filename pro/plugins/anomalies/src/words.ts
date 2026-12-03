// The panel's words, in the languages frds ships.

export interface Words {
  title: string;
  reading: string;
  checking: string;
  noNumbers: string;
  none: string;
  showHint: string;
  compareWith: string;
  wholeColumn: string;
  sameGroup(column: string): string;
  firstRows(rows: number, total: number): string;
  allRows(rows: number): string;
  checked(columns: number, rows: string): string;
  found(n: number): string;
  row(n: number): string;
  failed(why: string): string;
  rareSign(column: string, share: number): string;
  atypicalTitle: string;
  atypicalNote(rows: string): string;
  lookingAtRows: string;
  because(score: number, vars: [string, number][]): string;
  farFromColumn(column: string, low: string, high: string): string;
  timesGroup(ratio: number, group: string, usual: string): string;
  farFromGroup(group: string, low: string, high: string): string;
}

const n = (x: number, locale: string) => x.toLocaleString(locale);
const pct = (x: number, locale: string) => (x * 100).toLocaleString(locale, { maximumSignificantDigits: 2 }) + "%";
const times = (r: number, locale: string) => (r >= 1 ? `${n(r, locale)}×` : `1/${n(Math.round(1 / r), locale)}`);

const en: Words = {
  title: "Unusual values",
  reading: "Reading the data…",
  checking: "Checking…",
  noNumbers: "No numeric columns to check.",
  none: "Nothing stands out.",
  showHint: "Show in the grid",
  compareWith: "Compare each value with",
  wholeColumn: "its column",
  sameGroup: (c) => `rows with the same ${c}`,
  firstRows: (rows, total) => `the first ${n(rows, "en")} of ${n(total, "en")} rows`,
  allRows: (rows) => `${n(rows, "en")} rows`,
  checked: (columns, rows) => `Checked ${columns} column${columns === 1 ? "" : "s"} of ${rows}`,
  found: (k) => `${k} unusual`,
  row: (k) => `row ${n(k, "en")}`,
  failed: (why) => `Could not check: ${why}`,
  rareSign: (c, share) => `Negative, as only ${pct(share, "en")} of ${c} is.`,
  farFromColumn: (c, low, high) => `Far outside ${c}'s usual range, ${low} to ${high}.`,
  timesGroup: (r, g, usual) => `About ${times(r, "en")} this ${g}'s usual ${usual}.`,
  atypicalTitle: "Rows least like the others",
  atypicalNote: (rows) => `By an Isolation Forest over ${rows}: values that together are rare. Unusual, not necessarily wrong`,
  lookingAtRows: "Looking for the rows least like the others…",
  because: (score, vars) =>
    `Score ${score.toFixed(2)}${vars.length ? `, mostly from ${vars.map(([c, s]) => `${c} (${pct(s, "en")})`).join(", ")}` : ""}.`,
  farFromGroup: (g, low, high) => `Far from this ${g}'s usual ${low} to ${high}.`,
};

const zh: Words = {
  title: "异常值",
  reading: "正在读取数据…",
  checking: "正在检查…",
  noNumbers: "没有可检查的数值列。",
  none: "没有发现异常。",
  showHint: "在表格中显示",
  compareWith: "每个值与之比较的是",
  wholeColumn: "所在列",
  sameGroup: (c) => `${c} 相同的行`,
  firstRows: (rows, total) => `前 ${n(rows, "zh-CN")} 行（共 ${n(total, "zh-CN")} 行）`,
  allRows: (rows) => `${n(rows, "zh-CN")} 行`,
  checked: (columns, rows) => `已检查 ${columns} 列，${rows}`,
  found: (k) => `${k} 个异常`,
  row: (k) => `第 ${n(k, "zh-CN")} 行`,
  failed: (why) => `无法检查：${why}`,
  rareSign: (c, share) => `为负值，而 ${c} 中只有 ${pct(share, "zh-CN")} 为负。`,
  farFromColumn: (c, low, high) => `远超出 ${c} 的通常范围 ${low} 至 ${high}。`,
  timesGroup: (r, g, usual) => `约为该 ${g} 通常值 ${usual} 的 ${times(r, "zh-CN")}。`,
  atypicalTitle: "与其他行最不相同的行",
  atypicalNote: (rows) => `由孤立森林基于${rows}得出：这些值的组合少见。少见，但不一定有误`,
  lookingAtRows: "正在查找与其他行最不相同的行…",
  because: (score, vars) => `得分 ${score.toFixed(2)}${vars.length ? `，主要来自 ${vars.map(([c, s]) => `${c}（${pct(s, "zh-CN")}）`).join("、")}` : ""}。`,
  farFromGroup: (g, low, high) => `远离该 ${g} 的通常范围 ${low} 至 ${high}。`,
};

export function words(locale: string | undefined): Words {
  return locale?.startsWith("zh") ? zh : en;
}
