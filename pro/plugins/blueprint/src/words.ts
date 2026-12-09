// The blueprint view's words, in English and Simplified Chinese.

export interface Words {
  kicker: string;
  plan: string;
  text: string;
  steps: (n: number) => string;
  compiledTo: (lang: string) => string;
  lang: Record<string, string>;
  kinds: Record<string, string>;
  from: string;
  and: string;
  reads: string;
  rowIs: (entity: string, time?: string) => string;
  keeps: string;
  orAny: string;
  latest: (entity: string, time: string, by: string) => string;
  makes: string;
  on: string;
  relation: Record<string, (left: string, right: string) => string>;
  keep: Record<string, (left: string) => string>;
  model: string;
  onePer: (keys: string, by: string) => string;
  keepsColumns: string;
  distinct: string;
  aggregateBy: (by: string) => string;
  aggregateAll: string;
  annotate: (by: string) => string;
  models: (n: number) => string;
  winsorise: (lo: string, hi: string, by: string | null) => string;
  winsoriseKeeps: string;
  summarize: string;
  feRow: (name: string) => string;
  clusterRow: string;
  sameSample: string;
  fe: (list: string) => string;
  noFe: string;
  cluster: (list: string) => string;
  noCluster: string;
  table: string;
  saves: string;
  state: { same: string; changed: string; missing: string };
  status: {
    same: (script: string) => string;
    changed: (n: number, script: string) => string;
    none: (script: string) => string;
    extra: (ids: string) => string;
  };
  verified: string;
  firstOf: (keys: string, order: string) => string;
  deriveBy: (by: string) => string;
  appends: (tag: string | null) => string;
  reshape: (to: string, i: string, j: string, stubs: string) => string;
  unmatched: (l: string) => string;
  oldVersion: string;
}

const en: Words = {
  kicker: "Blueprint",
  plan: "Steps",
  text: "Text",
  steps: (n) => `${n} step${n === 1 ? "" : "s"}`,
  compiledTo: (lang) => `compiled to ${lang} in`,
  lang: { stata: "Stata", python: "Python" },
  kinds: { load: "Load", select: "Select", filter: "Filter", derive: "Derive", aggregate: "Aggregate", join: "Join", append: "Append", reshape: "Reshape", estimate: "Estimate", table: "Table", restrict: "Restrict", construct: "Construct", annotate: "Annotate", winsorise: "Winsorise", merge: "Merge", regress: "Regress", summarize: "Summarize" },
  from: "from",
  and: "and",
  reads: "Reads",
  rowIs: (entity, time) => (time ? `One row per ${entity} × ${time}.` : `One row per ${entity}.`),
  keeps: "Keeps the rows where",
  orAny: "any of",
  latest: (entity, time, by) => `Then one row per ${entity} × ${time}: the one with the latest ${by}.`,
  makes: "Makes",
  on: "on",
  relation: {
    "1:1": (l, r) => `one row of ${l} to one of ${r}`,
    "m:1": (l, r) => `many rows of ${l} to one of ${r}`,
    "1:m": (l, r) => `one row of ${l} to many of ${r}`,
  },
  keep: {
    left: (l) => `Keeps every row of ${l}, matched or not.`,
    matched: () => "Keeps the rows found on both sides.",
    all: () => "Keeps every row of both sides.",
  },
  model: "Estimates",
  onePer: (keys, by) => `Then one row per ${keys}: the one with the largest ${by}.`,
  keepsColumns: "Keeps the columns",
  distinct: "Drops rows that repeat another in every column.",
  aggregateBy: (by) => `One row per ${by}, with:`,
  aggregateAll: "One row for all the data, with:",
  annotate: (by) => `Adds to each row statistics of its ${by}:`,
  models: (n) => `Estimates ${n} models, the columns of one table`,
  winsorise: (lo, hi, by) => `Sets values below the ${lo} percentile and above the ${hi}${by ? ` within each ${by}` : ""} to those percentiles, for`,
  winsoriseKeeps: "No row is dropped; missing values stay missing.",
  summarize: "A table of summary statistics (observations, mean, SD and quartiles) of",
  feRow: (name) => `${name} fixed effects`,
  clusterRow: "Clustered by",
  sameSample: "Every column uses the same rows: those with every variable of every model.",
  fe: (list) => `Fixed effects for ${list}`,
  noFe: "No fixed effects",
  cluster: (list) => `standard errors clustered by ${list}`,
  noCluster: "standard errors not clustered",
  table: "Its table",
  saves: "Saves its data to",
  state: { same: "as compiled", changed: "changed since compiled", missing: "not in the script" },
  status: {
    same: (s) => `${s} is this blueprint, compiled: every step's section matches.`,
    changed: (n, s) => `${n} step${n === 1 ? " has" : "s have"} changed since ${s} was compiled: compile the blueprint again.`,
    none: (s) => `${s} is not there yet: the blueprint has not been compiled.`,
    extra: (ids) => `The script also has steps the blueprint no longer has: ${ids}.`,
  },
  verified: "Each step is checked against the data when it is added, and the checks are written into the script as assertions.",
  firstOf: (keys, order) => `Then one row per ${keys}: the one with ${order.startsWith("-") ? `the largest ${order.slice(1)}` : `the smallest ${order}`}.`,
  deriveBy: (by) => `Group functions over the rows of each ${by}.`,
  appends: (tag) => `Stacks their rows${tag ? `; ${tag} says which each came from` : ""}.`,
  reshape: (to, i, j, stubs) => (to === "long" ? `Wide to long: the columns ${stubs} become one row per ${i} and ${j}.` : `Long to wide: the rows of each ${i} become columns ${stubs}, one per ${j}.`),
  unmatched: (l) => `Keeps the rows of ${l} that found no match.`,
  oldVersion: "Written in version 0 of the blueprint language: frds upgrades it as it reads it, and the blueprint tools save it in the current version.",
};

const zh: Words = {
  kicker: "蓝图",
  plan: "步骤",
  text: "文本",
  steps: (n) => `${n} 个步骤`,
  compiledTo: (lang) => `编译为 ${lang}，位于`,
  lang: { stata: "Stata", python: "Python" },
  kinds: { load: "读取", select: "选列", filter: "筛选", derive: "构造", aggregate: "汇总", join: "合并", append: "追加", reshape: "变形", estimate: "估计", table: "描述统计", restrict: "筛选", construct: "构造", annotate: "组内统计", winsorise: "缩尾", merge: "合并", regress: "回归", summarize: "描述统计" },
  from: "来自",
  and: "和",
  reads: "读取",
  rowIs: (entity, time) => (time ? `每个 ${entity} × ${time} 一行。` : `每个 ${entity} 一行。`),
  keeps: "保留满足以下条件的行",
  orAny: "以下任一",
  latest: (entity, time, by) => `然后每个 ${entity} × ${time} 保留一行：${by} 最晚的那一行。`,
  makes: "生成",
  on: "按",
  relation: {
    "1:1": (l, r) => `${l} 的一行对应 ${r} 的一行`,
    "m:1": (l, r) => `${l} 的多行对应 ${r} 的一行`,
    "1:m": (l, r) => `${l} 的一行对应 ${r} 的多行`,
  },
  keep: {
    left: (l) => `保留 ${l} 的所有行，无论是否匹配。`,
    matched: () => "只保留两边都有的行。",
    all: () => "保留两边的所有行。",
  },
  model: "估计",
  onePer: (keys, by) => `然后每个 ${keys} 保留一行：${by} 最大的那一行。`,
  keepsColumns: "保留以下列",
  distinct: "删除各列完全重复的行。",
  aggregateBy: (by) => `每个 ${by} 一行，计算：`,
  aggregateAll: "全部数据合为一行，计算：",
  annotate: (by) => `为每行加上其所在 ${by} 的统计量：`,
  models: (n) => `估计 ${n} 个模型，作为同一张表的各列`,
  winsorise: (lo, hi, by) => `将低于第 ${lo} 百分位、高于第 ${hi} 百分位的值${by ? `（在每个 ${by} 内）` : ""}设为该百分位，变量为`,
  winsoriseKeeps: "不删除任何行；缺失值仍为缺失。",
  summarize: "描述统计表（观测数、均值、标准差与四分位数），变量为",
  feRow: (name) => `${name} 固定效应`,
  clusterRow: "聚类",
  sameSample: "各列使用相同的行：即每个模型的所有变量都不缺失的行。",
  fe: (list) => `控制 ${list} 固定效应`,
  noFe: "不含固定效应",
  cluster: (list) => `标准误按 ${list} 聚类`,
  noCluster: "标准误不聚类",
  table: "回归表",
  saves: "将数据保存到",
  state: { same: "与编译一致", changed: "编译后已更改", missing: "不在脚本中" },
  status: {
    same: (s) => `${s} 即本蓝图的编译结果：每个步骤都一致。`,
    changed: (n, s) => `${s} 编译后有 ${n} 个步骤已更改：请重新编译蓝图。`,
    none: (s) => `${s} 尚不存在：蓝图还未编译。`,
    extra: (ids) => `脚本中还有蓝图已不包含的步骤：${ids}。`,
  },
  verified: "每个步骤在加入时都会对照数据检查，检查结果会作为断言写入脚本。",
  firstOf: (keys, order) => `然后每个 ${keys} 保留一行：${order.startsWith("-") ? `${order.slice(1)} 最大` : `${order} 最小`}的那一行。`,
  deriveBy: (by) => `组内函数在每个 ${by} 内计算。`,
  appends: (tag) => `纵向追加各数据的行${tag ? `；${tag} 标明每行的来源` : ""}。`,
  reshape: (to, i, j, stubs) => (to === "long" ? `宽变长：${stubs} 各列变为每个 ${i} 与 ${j} 一行。` : `长变宽：每个 ${i} 的各行变为 ${stubs} 各列，每个 ${j} 一列。`),
  unmatched: (l) => `只保留 ${l} 中未匹配的行。`,
  oldVersion: "以蓝图语言第 0 版写成：frds 读取时会自动升级，蓝图工具会以当前版本保存。",
};

export const words = (locale?: string): Words => (locale === "zh-CN" ? zh : en);
