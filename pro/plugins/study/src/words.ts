// The plan view's words, in English and Simplified Chinese.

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
}

const en: Words = {
  kicker: "Study plan",
  plan: "Plan",
  text: "Text",
  steps: (n) => `${n} step${n === 1 ? "" : "s"}`,
  compiledTo: (lang) => `compiled to ${lang} in`,
  lang: { stata: "Stata", python: "Python" },
  kinds: { load: "Load", restrict: "Restrict", construct: "Construct", merge: "Merge", regress: "Regress" },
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
  fe: (list) => `Fixed effects for ${list}`,
  noFe: "No fixed effects",
  cluster: (list) => `standard errors clustered by ${list}`,
  noCluster: "standard errors not clustered",
  table: "Its table",
  saves: "Saves its data to",
  state: { same: "as compiled", changed: "changed since compiled", missing: "not in the script" },
  status: {
    same: (s) => `${s} is this plan, compiled: every step's section matches.`,
    changed: (n, s) => `${n} step${n === 1 ? " has" : "s have"} changed since ${s} was compiled: compile the plan again.`,
    none: (s) => `${s} is not there yet: the plan has not been compiled.`,
    extra: (ids) => `The script also has steps the plan no longer has: ${ids}.`,
  },
  verified: "Each step is checked against the data when it is added, and the checks are written into the script as assertions.",
};

const zh: Words = {
  kicker: "研究计划",
  plan: "计划",
  text: "文本",
  steps: (n) => `${n} 个步骤`,
  compiledTo: (lang) => `编译为 ${lang}，位于`,
  lang: { stata: "Stata", python: "Python" },
  kinds: { load: "读取", restrict: "筛选", construct: "构造", merge: "合并", regress: "回归" },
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
  fe: (list) => `控制 ${list} 固定效应`,
  noFe: "不含固定效应",
  cluster: (list) => `标准误按 ${list} 聚类`,
  noCluster: "标准误不聚类",
  table: "回归表",
  saves: "将数据保存到",
  state: { same: "与编译一致", changed: "编译后已更改", missing: "不在脚本中" },
  status: {
    same: (s) => `${s} 即本计划的编译结果：每个步骤都一致。`,
    changed: (n, s) => `${s} 编译后有 ${n} 个步骤已更改：请重新编译计划。`,
    none: (s) => `${s} 尚不存在：计划还未编译。`,
    extra: (ids) => `脚本中还有计划已不包含的步骤：${ids}。`,
  },
  verified: "每个步骤在加入时都会对照数据检查，检查结果会作为断言写入脚本。",
};

export const words = (locale?: string): Words => (locale === "zh-CN" ? zh : en);
