// The panel's and page's words, in the languages frds ships.

import type { RuleGroup, RuleId, Unmet } from "./types.ts";

export interface Words {
  title: string;
  reading: string;
  checking: string;
  lookingAtRows: string;
  noNumbers: string;

  // Large files: asked first, and checked in full a chunk at a time.
  about(seconds: number): string;
  estimating: string;
  askTitle(rows: number, columns: number): string;
  askBody: string;
  quickCheck: string;
  quickSub(rows: number, total: number): string;
  wholeCheck: string;
  wholeSub: string;
  fitsCheck: string;
  wholeOffer(rows: number, total: number): string;
  wholeRunning(done: number, total: number): string;
  left(seconds: number): string;
  stop: string;
  wholeChecked(columns: number, total: number): string;
  wholeFailed(why: string): string;
  failed(why: string): string;
  openPage: string;
  showHint: string;

  // Settings.
  compareWith: string;
  allRows: string;
  sameAs(columns: string[]): string;
  custom: string;
  addKey: string;
  removeKey(name: string): string;
  chooseKey: string;
  grouping(groups: number, typical: number, ungrouped: number): string;
  noGroups: string;
  tooSmall: string;
  timeOrder: string;
  noOrder: string;
  timeHint: string;
  show: string;
  levels: { fewer: string; balanced: string; more: string };
  levelHint: string;
  columns: string;
  columnsChecked(checked: number, all: number): string;
  /** The checks, as rules that can be turned off. */
  checks: string;
  checksOn(on: number, apply: number): string;
  checksNote: string;
  takesLonger: string;
  checksDefault: string;
  checksOwn: string;
  makeDefault: string;
  useDefault: string;
  ruleGroups: Record<RuleGroup, string>;
  ruleNames: Record<RuleId, string>;
  /** Why a rule does not apply to this file. */
  unmet: Record<Unmet, string>;
  fromRowsRead: string;
  choose: string;
  rolesNote: string;
  roleOf(column: string): string;
  roleNames: Record<"measure" | "code" | "category" | "time" | "id" | "text", string>;
  /** Why a column's role was guessed, from what was seen of it. */
  because(why: string, distinct: string): string;
  again: string;
  remembered: string;
  useGuesses: string;
  againHint: string;
  done: string;
  guessed: string;

  // Status.
  checkedOf(columns: number, rows: number, total: number): string;
  checkedSpread(columns: number, rows: number, blocks: number, total: number): string;
  seconds(s: number): string;

  // Overview.
  values: string;
  observations: string;
  repeatedKeys: string;
  repeatedRows: string;
  valuesSub(columns: number): string;
  observationsSub(scored: number, total: number): string;
  repeatedKeysSub(key: string[]): string;
  repeatedKeysNone: string;
  repeatedRowsSub: string;
  pending: string;

  // Where to look.
  whereToLook: string;
  nothing: string;
  repeatedRowsSkipped: string;
  byColumn: string;
  byGroup(group: string): string;
  filterBy(what: string): string;
  clearFilter: string;

  // Lists.
  strength: string;
  column: string;
  row: string;
  value: string;
  usual: string;
  why: string;
  group: string;
  rowN(n: number): string;
  more(n: number): string;
  noneHere: string;
  standsOutIn: string;
  unlike(n: number, group: string | null): string;
  pastExtremes: string;
  forestNote: string;
  forestTip: string;
  strengthLevels: { high: string; medium: string; low: string };
  legend: { 3: string; 2: string; 1: string };
  notChecked: string;
  short: { far: string; times(r: number, g: string): string; farGroup(g: string): string; sign: string; spike: string; spikeTimes(r: number): string; pair(o: string): string };
  sameKey(key: string): string;
  sameRow: string;
  rowsList(rows: number[]): string;

  // Reasons.
  rareSign(column: string, share: number): string;
  farFromColumn(column: string, low: string, high: string): string;
  timesGroup(ratio: number, group: string, usual: string): string;
  farFromGroup(group: string, low: string, high: string): string;
  spike(before: string, after: string): string;
  spikeTimes(ratio: number, before: string, after: string): string;
  pair(other: string, expected: string): string;
  forest(vars: [string, number][]): string;
}

const n = (x: number, locale: string) => x.toLocaleString(locale);
const pct = (x: number, locale: string) => (x * 100).toLocaleString(locale, { maximumSignificantDigits: 2 }) + "%";
const times = (r: number, locale: string) => (r >= 1 ? `${n(r, locale)}×` : `1/${n(Math.round(1 / r), locale)}`);
const s = (k: number) => (k === 1 ? "" : "s");

/** A time to wait, rounded as people say it: 5 s, 3 min, 1 h 20 min. */
function duration(seconds: number, locale: string): string {
  const zh = locale.startsWith("zh");
  if (seconds < 60) return zh ? `${Math.max(1, Math.round(seconds))} 秒` : `${Math.max(1, Math.round(seconds))} s`;
  const min = Math.round(seconds / 60);
  if (min < 60) return zh ? `${min} 分钟` : `${min} min`;
  const h = Math.floor(min / 60);
  const m = Math.round((min % 60) / 5) * 5;
  return zh ? `${h} 小时${m ? ` ${m} 分钟` : ""}` : `${h} h${m ? ` ${m} min` : ""}`;
}

const en: Words = {
  title: "Data check",
  reading: "Reading the data…",
  checking: "Checking…",
  lookingAtRows: "Looking at whole rows…",
  about: (x) => `about ${duration(x, "en")}`,
  estimating: "estimating…",
  askTitle: (r, c) => `A large file: ${n(r, "en")} rows and ${n(c, "en")} columns.`,
  askBody: "Checking it takes a while, so choose how.",
  quickCheck: "Quick check",
  quickSub: (r, t) => (r < t ? `a sample of ${n(r, "en")} rows` : `all ${n(t, "en")} rows`),
  wholeCheck: "Check every row",
  wholeSub: "the sample first, then every row a chunk at a time, so memory stays low",
  fitsCheck: "Check",
  wholeOffer: (r, t) => `Checked ${n(r, "en")} of ${n(t, "en")} rows.`,
  wholeRunning: (d, t) => `Checking every row: ${n(d, "en")} of ${n(t, "en")}`,
  left: (x) => `about ${duration(x, "en")} left`,
  stop: "Stop",
  wholeChecked: (c, t) => `Checked ${c} column${s(c)} of every row, all ${n(t, "en")}`,
  wholeFailed: (why) => `Could not check every row: ${why}`,
  noNumbers: "No columns to check.",
  failed: (why) => `Could not check: ${why}`,
  openPage: "Open full analysis",
  showHint: "Show in the grid",

  compareWith: "Compare each value with",
  allRows: "All rows",
  sameAs: (cols) => `Same ${cols.join(" + ")}`,
  custom: "Custom…",
  addKey: "Add a column…",
  removeKey: (c) => `Remove ${c}`,
  chooseKey: "Choose columns whose values together pick out the rows to compare, such as a firm and a year.",
  grouping: (g, t, u) =>
    `${n(g, "en")} group${s(g)} of about ${n(t, "en")} rows.` + (u ? ` ${n(u, "en")} rows in smaller groups are compared with their whole column.` : ""),
  noGroups: "Each value is compared with its whole column.",
  tooSmall: "No groups have 5 rows or more, so each value is compared with its whole column. Choose fewer columns to group by.",
  timeOrder: "In order of",
  noOrder: "No order",
  timeHint: "Used to spot one-period spikes and duplicate keys.",
  show: "Show",
  levels: { fewer: "Fewer", balanced: "Balanced", more: "More" },
  levelHint: "Fewer lists only the most striking; More lists milder ones too.",
  columns: "Columns",
  columnsChecked: (c, a) => `${c} of ${a} columns checked`,
  checks: "Checks",
  checksOn: (on, apply) => `${on} of the ${apply} that apply to this file are on`,
  checksNote: "Each check looks for one kind of problem. Turn off any you do not want; those that cannot apply to this file say why.",
  takesLonger: "takes longer",
  checksDefault: "These are the checks every file starts with.",
  checksOwn: "These differ from the checks every file starts with.",
  makeDefault: "Use these for every file",
  useDefault: "Back to the usual ones",
  ruleGroups: { values: "A column's values", text: "Text", time: "Over time", between: "Between columns", rows: "Rows" },
  ruleNames: {
    "missing-codes": "Codes standing for missing",
    far: "Values far from the rest",
    units: "Values in other units",
    sign: "Values of the wrong sign",
    bounds: "Values held at a bound",
    scales: "Answers off their scale",
    columns: "Columns copied, constant or mostly missing",
    spelling: "Spellings and numbers kept as text",
    "padded-codes": "Codes that lost leading zeros",
    "placeholder-dates": "Placeholder dates",
    spikes: "One-period spikes",
    "level-shifts": "Changes of level",
    "carried-forward": "Values carried forward",
    coverage: "Periods missing, thin or crowded",
    frequency: "Changes of frequency",
    "time-order": "Rows out of time order",
    pairs: "Values out of line with another column",
    orders: "Orders between columns",
    totals: "Totals and their parts",
    "fixed-attributes": "Attributes fixed for each entity",
    rows: "Rows that do not fit",
    "repeated-keys": "Repeated keys",
    "copied-rows": "Copied rows",
  },
  unmet: {
    "no-such-columns": "no columns of the kind it looks at",
    "no-time": "no column of dates or periods",
    "irregular-times": "the times are at no regular step",
    "rows-read-in-blocks": "the rows read are blocks from across the file, not rows in order",
    "no-entity": "no column says what each row is of",
    "not-a-panel": "not entities followed over regular periods",
    "not-every-column-read": "not every column was read",
    "series-spread": "each series' rows are spread through the file, not together",
  },
  fromRowsRead: "from the rows read",
  choose: "Choose…",
  rolesNote: "What each column holds decides how it is checked. Change a guess that is wrong; identifiers are not checked.",
  roleOf: (c) => `What ${c} holds`,
  roleNames: { measure: "measurement", code: "coded answers", category: "category", time: "time", id: "identifier", text: "text" },
  because: (why, k) =>
    ({
      type: "stored as a date or time",
      "id-name": "its name reads as an identifier",
      "code-name": "its name reads as a code",
      "time-name": "whole numbers, named as a time",
      few: `only ${k} different values`,
      many: `text of ${k} or more different values`,
      distinct: "whole numbers, nearly every one different",
      measure: `numbers of ${k} or more different values`,
    })[why] ?? "",
  again: "Check again",
  remembered: "These settings are the ones you chose for this file before.",
  useGuesses: "Use the guesses instead",
  againHint: "Read the file again, as it is now, and check it with these settings",
  done: "Done",
  guessed: "guessed",

  checkedOf: (c, r, t) => `Checked ${c} column${s(c)} of ${r < t ? `the first ${n(r, "en")} of ${n(t, "en")}` : n(r, "en")} rows`,
  checkedSpread: (c, r, b, t) => `Checked ${c} column${s(c)} of ${n(r, "en")} rows, in ${b} blocks spread across all ${n(t, "en")}`,
  seconds: (x) => `${x.toFixed(1)} s`,

  values: "Values",
  observations: "Rows",
  repeatedKeys: "Duplicate keys",
  repeatedRows: "Exact duplicates",
  valuesSub: (c) => `stand out, in ${c} column${s(c)}`,
  observationsSub: (sc, t) => (sc < t ? `don't fit, across columns (in ${n(sc, "en")} rows read)` : "don't fit, across columns"),
  repeatedKeysSub: (k) => `${k.join(" + ")} more than once`,
  repeatedKeysNone: "no columns pick out a single row",
  repeatedRowsSub: "identical rows",
  pending: "…",

  whereToLook: "Where to look",
  nothing: "Nothing stands out.",
  repeatedRowsSkipped: "not counted in every row (too many rows to hold, or text not read)",
  notChecked: "Not checked",
  byColumn: "By column",
  byGroup: (g) => `By ${g}`,
  filterBy: (w) => `Only ${w}`,
  clearFilter: "Show all",

  strength: "Strength",
  column: "Column",
  row: "Row",
  value: "Value",
  usual: "Usual",
  why: "Why",
  group: "Group",
  rowN: (k) => `row ${n(k, "en")}`,
  more: (k) => `Show ${n(k, "en")} more`,
  noneHere: "None.",
  standsOutIn: "Why",
  unlike: (k, g) => `${n(k, "en")} value${s(k)} unlike ${g ? `this ${g}'s usual` : "the rest"}.`,
  pastExtremes: "Values that stand out",
  forestNote: "Rows with several values unlike the rest at once, or that stand apart overall.",
  forestTip: "A row is listed when values in two or more unrelated columns stand out together, or when an Isolation Forest isolates it far faster than the other rows; then each column's share comes from exact TreeSHAP.",
  strengthLevels: { high: "High", medium: "Medium", low: "Low" },
  legend: { 3: "likely error", 2: "worth checking", 1: "for context" },
  short: {
    far: "Far outside the column's range",
    times: (r, g) => `About ${times(r, "en")} this ${g}'s usual`,
    farGroup: (g) => `Far from this ${g}'s usual`,
    sign: "Rare negative",
    spike: "One-period spike",
    spikeTimes: (r) => `One-period spike, about ${times(r, "en")}`,
    pair: (o) => `Out of line with ${o}`,
  },
  sameKey: (k) => `Same ${k}`,
  sameRow: "Identical rows",
  rowsList: (rows) => `rows ${rows.map((r) => n(r + 1, "en")).join(", ")}`,

  rareSign: (c, share) => `Negative, as only ${pct(share, "en")} of ${c} is.`,
  farFromColumn: (c, low, high) => `Far outside ${c}'s usual range, ${low} to ${high}.`,
  timesGroup: (r, g, usual) => `About ${times(r, "en")} this ${g}'s usual ${usual}.`,
  farFromGroup: (g, low, high) => `Far from this ${g}'s usual ${low} to ${high}.`,
  spike: (b, a) => `Jumps away from ${b} before and ${a} after.`,
  spikeTimes: (r, b, a) => `About ${times(r, "en")} the values around it, ${b} and ${a}.`,
  pair: (o, e) => `Out of line with ${o}: about ${e} would fit.`,
  forest: (vars) => `Mostly ${vars.map(([c, sh]) => `${c} (${pct(sh, "en")})`).join(", ")}.`,
};

const zh: Words = {
  title: "数据检查",
  reading: "正在读取数据…",
  checking: "正在检查…",
  lookingAtRows: "正在检查整行…",
  about: (x) => `约 ${duration(x, "zh-CN")}`,
  estimating: "正在估计…",
  askTitle: (r, c) => `大文件：${n(r, "zh-CN")} 行，${n(c, "zh-CN")} 列。`,
  askBody: "检查需要一些时间，请选择检查方式。",
  quickCheck: "快速检查",
  quickSub: (r, t) => (r < t ? `抽取 ${n(r, "zh-CN")} 行` : `全部 ${n(t, "zh-CN")} 行`),
  wholeCheck: "检查每一行",
  wholeSub: "先检查样本，再分块检查每一行，占用内存少",
  fitsCheck: "检查",
  wholeOffer: (r, t) => `已检查 ${n(t, "zh-CN")} 行中的 ${n(r, "zh-CN")} 行。`,
  wholeRunning: (d, t) => `正在检查每一行：${n(d, "zh-CN")} / ${n(t, "zh-CN")}`,
  left: (x) => `还需约 ${duration(x, "zh-CN")}`,
  stop: "停止",
  wholeChecked: (c, t) => `已检查每一行的 ${c} 列，共 ${n(t, "zh-CN")} 行`,
  wholeFailed: (why) => `无法检查每一行：${why}`,
  noNumbers: "没有可检查的列。",
  failed: (why) => `无法检查：${why}`,
  openPage: "打开完整分析",
  showHint: "在表格中显示",

  compareWith: "每个值与之比较的是",
  allRows: "所有行",
  sameAs: (cols) => `相同的 ${cols.join(" + ")}`,
  custom: "自定义…",
  addKey: "添加列…",
  removeKey: (c) => `移除 ${c}`,
  chooseKey: "选择若干列，它们的值组合起来确定要相互比较的行，例如公司和年份。",
  grouping: (g, t, u) => `共 ${n(g, "zh-CN")} 组，每组约 ${n(t, "zh-CN")} 行。` + (u ? `较小组中的 ${n(u, "zh-CN")} 行与整列比较。` : ""),
  noGroups: "每个值与其整列比较。",
  tooSmall: "没有组达到 5 行，因此每个值与其整列比较。请减少用于分组的列。",
  timeOrder: "排序依据",
  noOrder: "不排序",
  timeHint: "用于发现单期突变和重复的键。",
  show: "显示",
  levels: { fewer: "较少", balanced: "适中", more: "较多" },
  levelHint: "“较少”只列出最突出的；“较多”也列出较轻微的。",
  columns: "列",
  columnsChecked: (c, a) => `已检查 ${c} / ${a} 列`,
  checks: "检查项",
  checksOn: (on, apply) => `适用于此文件的 ${apply} 项中已启用 ${on} 项`,
  checksNote: "每个检查项只找一类问题。不需要的可以关闭；不适用于此文件的会说明原因。",
  takesLonger: "耗时较长",
  checksDefault: "这些是每个文件默认启用的检查项。",
  checksOwn: "这些与每个文件默认启用的检查项不同。",
  makeDefault: "用于所有文件",
  useDefault: "恢复默认",
  ruleGroups: { values: "列中的值", text: "文本", time: "随时间", between: "列与列之间", rows: "行" },
  ruleNames: {
    "missing-codes": "代表缺失的编码",
    far: "远离其余的值",
    units: "单位不同的值",
    sign: "符号有误的值",
    bounds: "停在边界的值",
    scales: "超出量表的回答",
    columns: "重复、恒定或大多缺失的列",
    spelling: "拼写不一与以文本存储的数字",
    "padded-codes": "丢失前导零的代码",
    "placeholder-dates": "占位日期",
    spikes: "单期突变",
    "level-shifts": "水平变化",
    "carried-forward": "沿用的值",
    coverage: "缺失、过少或过多的时期",
    frequency: "频率变化",
    "time-order": "未按时间排序的行",
    pairs: "与另一列不一致的值",
    orders: "列之间的大小关系",
    totals: "合计与分项",
    "fixed-attributes": "每个个体固定的属性",
    rows: "多列同时不符的行",
    "repeated-keys": "重复的键",
    "copied-rows": "重复的行",
  },
  unmet: {
    "no-such-columns": "没有它所检查的那类列",
    "no-time": "没有日期或期间列",
    "irregular-times": "时间间隔不规则",
    "rows-read-in-blocks": "读取的是文件各处的若干块，而非按顺序的行",
    "no-entity": "没有说明每行属于谁的列",
    "not-a-panel": "不是按固定期间跟踪的个体",
    "not-every-column-read": "并非每一列都已读取",
    "series-spread": "每条序列的行分散在文件各处，而非连在一起",
  },
  fromRowsRead: "依据已读取的行",
  choose: "选择…",
  rolesNote: "每列的内容决定如何检查它。若推测有误请更改；标识列不做检查。",
  roleOf: (c) => `${c} 的内容`,
  roleNames: { measure: "测量值", code: "编码的回答", category: "类别", time: "时间", id: "标识", text: "文本" },
  because: (why, k) =>
    ({
      type: "以日期或时间类型存储",
      "id-name": "名称像标识",
      "code-name": "名称像代码",
      "time-name": "整数，名称像时间",
      few: `仅有 ${k} 个不同的值`,
      many: `至少 ${k} 个不同值的文本`,
      distinct: "整数，几乎各不相同",
      measure: `至少 ${k} 个不同值的数字`,
    })[why] ?? "",
  again: "重新检查",
  remembered: "这些是您之前为此文件选择的设置。",
  useGuesses: "改用推断的设置",
  againHint: "按文件当前内容重新读取，并用这些设置检查",
  done: "完成",
  guessed: "推测",

  checkedOf: (c, r, t) => `已检查 ${c} 列，${r < t ? `前 ${n(r, "zh-CN")} 行（共 ${n(t, "zh-CN")} 行）` : `${n(r, "zh-CN")} 行`}`,
  checkedSpread: (c, r, b, t) => `已检查 ${c} 列，${n(r, "zh-CN")} 行，分 ${b} 段取自全部 ${n(t, "zh-CN")} 行`,
  seconds: (x) => `${x.toFixed(1)} 秒`,

  values: "值",
  observations: "行",
  repeatedKeys: "重复的键",
  repeatedRows: "完全重复的行",
  valuesSub: (c) => `较为突出，分布在 ${c} 列中`,
  observationsSub: (sc, t) => (sc < t ? `多列同时偏离（在读取的 ${n(sc, "zh-CN")} 行中）` : "多列同时偏离"),
  repeatedKeysSub: (k) => `${k.join(" + ")} 出现不止一次`,
  repeatedKeysNone: "没有能唯一确定一行的列",
  repeatedRowsSub: "完全相同的行",
  pending: "…",

  whereToLook: "值得关注",
  nothing: "没有发现突出的地方。",
  repeatedRowsSkipped: "未逐行统计（行数过多无法容纳，或有文本列未读取）",
  notChecked: "未检查",
  byColumn: "按列",
  byGroup: (g) => `按 ${g}`,
  filterBy: (w) => `仅 ${w}`,
  clearFilter: "显示全部",

  strength: "强度",
  column: "列",
  row: "行",
  value: "值",
  usual: "通常",
  why: "原因",
  group: "组",
  rowN: (k) => `第 ${n(k, "zh-CN")} 行`,
  more: (k) => `再显示 ${n(k, "zh-CN")} 条`,
  noneHere: "无。",
  standsOutIn: "原因",
  unlike: (k, g) => `${n(k, "zh-CN")} 个值不同于${g ? `该 ${g} 的通常值` : "其他行"}。`,
  pastExtremes: "突出的值",
  forestNote: "同时有多个值与其他行不同，或整体上与其他行明显不同的行。",
  forestTip: "当两个及以上互不相关的列同时出现突出的值，或孤立森林比其他行更快地将其孤立时，该行会被列出；此时各列的贡献由精确的 TreeSHAP 计算。",
  strengthLevels: { high: "高", medium: "中", low: "低" },
  legend: { 3: "可能有误", 2: "值得检查", 1: "供参考" },
  short: {
    far: "远超出该列的通常范围",
    times: (r, g) => `约为该 ${g} 通常值的 ${times(r, "zh-CN")}`,
    farGroup: (g) => `远离该 ${g} 的通常值`,
    sign: "罕见的负值",
    spike: "单期突变",
    spikeTimes: (r) => `单期突变，约 ${times(r, "zh-CN")}`,
    pair: (o) => `与 ${o} 不一致`,
  },
  sameKey: (k) => `相同的 ${k}`,
  sameRow: "完全相同的行",
  rowsList: (rows) => `第 ${rows.map((r) => n(r + 1, "zh-CN")).join("、")} 行`,

  rareSign: (c, share) => `为负值，而 ${c} 中只有 ${pct(share, "zh-CN")} 为负。`,
  farFromColumn: (c, low, high) => `远超出 ${c} 的通常范围 ${low} 至 ${high}。`,
  timesGroup: (r, g, usual) => `约为该 ${g} 通常值 ${usual} 的 ${times(r, "zh-CN")}。`,
  farFromGroup: (g, low, high) => `远离该 ${g} 的通常范围 ${low} 至 ${high}。`,
  spike: (b, a) => `偏离了前一期的 ${b} 和后一期的 ${a}。`,
  spikeTimes: (r, b, a) => `约为前后值（${b} 和 ${a}）的 ${times(r, "zh-CN")}。`,
  pair: (o, e) => `与 ${o} 不一致：约 ${e} 才相符。`,
  forest: (vars) => `主要来自 ${vars.map(([c, sh]) => `${c}（${pct(sh, "zh-CN")}）`).join("、")}。`,
};

export function words(locale: string | undefined): Words {
  return locale?.startsWith("zh") ? zh : en;
}

export { times };
