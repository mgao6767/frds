// What the engine (pro/engine, in Rust) sends back, as the panel and page
// read it: what the dataset is, and what in it to look at.

export type Role = "measure" | "code" | "id" | "time" | "category" | "text";
export type Kind = "panel" | "series" | "events" | "cross-section" | "table";
export type Frequency = "day" | "week" | "month" | "quarter" | "year" | "regular" | "irregular" | "mixed";
export type Level = "fewer" | "balanced" | "more";

/** Value scores above this are listed, by level (1 is a column's own extremes). */
export const VALUE_CUT: Record<Level, number> = { fewer: 5, balanced: 3, more: 2 };

export interface Planned {
  name: string;
  dtype: string;
  role: Role;
  /** Distinct values, as counted on a sample. */
  distinct: number;
  /** Why the role was guessed. */
  because?: "type" | "id-name" | "code-name" | "time-name" | "few" | "many" | "distinct" | "measure";
}

export interface Shape {
  kind: Kind;
  rows: number;
  entity: string | null;
  entities: number;
  time: string | null;
  timeUnit: "day" | "second" | "year" | "number" | null;
  frequency: Frequency | null;
  span: [number, number] | null;
  periods: number;
  key: string[] | null;
  keyRepeats: number;
  balanced: number | null;
  codes: number;
  /** What each value is compared with by default: the entity, or the key without its time. */
  within: string[];
}

export interface Plan {
  roles: Planned[];
  shape: Shape;
}

export type Reason =
  | { kind: "column"; median: number; low: number; high: number }
  | { kind: "group"; median: number; low: number; high: number; ratio: number | null }
  | { kind: "sign"; share: number }
  | { kind: "spike"; before: number; after: number; ratio: number | null }
  | { kind: "pair"; other: string; expected: number };

export interface Finding {
  row: number;
  column: string;
  value: number;
  /** How unusual: about 1 is the column's own extremes. */
  score: number;
  reason: Reason;
}

export interface ValueFinding extends Finding {
  /** The row's group, as an index into `groups`, or -1. */
  group: number;
}

export interface Observation {
  row: number;
  strength: number;
  cells: { column: string; value: number; score: number }[];
  lift: number | null;
  because: { column: string; value: number; share: number }[];
  group: number;
}

export interface Repeats {
  key: string[];
  sets: number;
  rows: number;
  examples: number[][];
}

export interface Analysis {
  rows: number;
  checked: string[];
  grouping: { within: string[]; groups: number; typical: number; ungrouped: number } | null;
  values: ValueFinding[];
  valuesTotal: number;
  observations: Observation[] | null;
  forestRows: number;
  repeatedKeys: Repeats | null;
  repeatedRows: Repeats | null;
  byColumn: { column: string; values: number; worst: number }[];
  byGroup: { group: number; label: string; values: number; observations: number; rows: number }[];
  groupLabels: Record<number, string>;
}

export type IssueKind =
  | "missing-code"
  | "at-bound"
  | "off-scale"
  | "text-variants"
  | "misspelt"
  | "numbers-as-text"
  | "identical"
  | "constant"
  | "placeholder-date"
  | "missing-stretch"
  | "mostly-missing"
  | "thin-periods"
  | "gaps"
  | "level-shift"
  | "values"
  | "rows"
  | "repeated-keys"
  | "repeated-rows"
  | "order"
  | "carried-forward"
  | "zeros-lost"
  | "crowded-periods"
  | "frequency-change"
  | "out-of-order"
  | "not-constant"
  | "total"
  | "mixed-frequencies";

/** What a next step is told for: each kind of issue, values by their reason, and a key many rows share. */
export type NextKey = Exclude<IssueKind, "values"> | "sign" | "shift" | "spike" | "pair" | "far" | "key-shared";

export interface Issue {
  kind: IssueKind;
  /** 3: likely an error; 2: worth checking; 1: for context. */
  weight: 1 | 2 | 3;
  column?: string;
  count: number;
  rows: number[];
  p: Record<string, unknown>;
  condition?: string;
  drill?: { tab: "values" | "observations" | "repeats"; filter?: Record<string, unknown> };
}

/** The checks, as rules that can be turned off (the engine's `rules::RULES`). */
export type RuleId =
  | "missing-codes"
  | "far"
  | "units"
  | "sign"
  | "bounds"
  | "scales"
  | "columns"
  | "spelling"
  | "padded-codes"
  | "placeholder-dates"
  | "spikes"
  | "level-shifts"
  | "carried-forward"
  | "coverage"
  | "frequency"
  | "time-order"
  | "pairs"
  | "orders"
  | "totals"
  | "fixed-attributes"
  | "rows"
  | "repeated-keys"
  | "copied-rows";
/** The rules that take longest (the engine's timings): off unless turned on, for a file or for every file. */
export const COSTLY: readonly RuleId[] = ["rows", "pairs", "spikes"];
export type RuleGroup = "values" | "text" | "time" | "between" | "rows";
/** Why a rule does not apply to a file. */
export type Unmet = "no-such-columns" | "no-time" | "irregular-times" | "rows-read-in-blocks" | "no-entity" | "not-a-panel" | "not-every-column-read" | "series-spread";

/** What became of a rule on a file. */
export interface Ran {
  id: RuleId;
  group: RuleGroup;
  kinds: string[];
  state: "ran" | "off" | "skipped";
  unmet?: Unmet;
  /** Told from the rows read, where one pass over every row cannot tell it. */
  fromRowsRead: boolean;
}

export interface Examined extends Analysis {
  issues: Issue[];
  /** What became of each rule: ran, turned off, or not applying to this file. */
  ran?: Ran[];
  /** Orders between columns kept in every row compared: [lower, upper]. */
  orders?: [string, string][];
}
