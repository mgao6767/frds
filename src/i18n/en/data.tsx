// English messages: data. See docs/translating.md.
//
// Counts that can be large (rows) are passed already formatted with
// formatNumber, so they read as the language writes numbers.

import type { ReactNode } from "react";
import type { VariableUse } from "../../api";

export type StatName = "min" | "max" | "mean" | "std" | "p25" | "median" | "p75";

export const data = {
  // A dataset in the grid.
  "data.opening": (name: string) => `Opening ${name}…`,
  "data.rows": (rows: string) => `${rows} rows`,
  "data.rowsOf": (shown: string, total: string) => `${shown} of ${total} rows`,
  /** A large file's rows are being counted; `rows` is a guess so far. */
  "data.rowsCounting": (rows: string) => `about ${rows} rows (counting)`,
  /** A compressed or JSON file being counted; `rows` have been read so far. */
  "data.rowsCountingAtLeast": (rows: string) => `${rows}+ rows (counting)`,
  "data.largeHint":
    "Too large to load: rows are read from the file as you scroll. Filters, sorts and statistics read the whole file.",
  "data.columns": (n: number) => `${n} columns`,
  "data.schema": "Schema",
  "data.pageMissing": (name: string) =>
    `This page about ${name} comes from a plugin that is not loaded now. It may need frds Pro, or have been turned off in Settings ▸ Plugins.`,
  "data.hideSchema": "Hide schema",
  "data.showSchema": "Show schema",
  "data.filterPlaceholder": "Filter rows, e.g. ret > 0.05 AND ticker = 'IBM'. Click a column header to sort.",
  "data.filterPlaceholderLarge":
    "Filter rows, e.g. ret > 0.05. Click a column header to sort. Both read the whole file, which takes a while for a file this size.",
  "data.filter": "Filter",
  "data.filtering": "Filtering…",
  "data.sorting": "Sorting…",
  "data.sortingAsc": (column: string) => `Sorting by ${column}, smallest first…`,
  "data.sortingDesc": (column: string) => `Sorting by ${column}, largest first…`,
  "data.sortingRest": (first: string, column: string, others: string) => `Showing the first ${first} rows by ${column}; sorting the other ${others}…`,
  "data.sortRefused": "A sort is running. Stop it before sorting again.",
  "data.stop": "Stop",
  "data.clear": "Clear",
  "data.noColumns": "No columns.",

  // The schema panel.
  "data.filterColumns": (n: number) => `Filter ${n} columns`,
  "data.computingStats": "Working out statistics in the background…",
  /** `percent` is already written with one decimal: "12.5". */
  "data.missingPercent": (percent: string) => `${percent}% missing`,
  "data.noMissing": "no missing",
  "data.unique": (n: string) => `~${n} unique`,
  "data.stat": (name: StatName): string => name,

  // Value counts.
  "data.countingValues": "Counting values…",
  "data.showMostCommon": "Show most common values",
  "data.mostCommonLargeHint": "counting them reads the whole file",
  "data.mostCommon": "Most common values",
  /** `percent` is already written with one decimal. */
  "data.countTitle": (rows: string, percent: string) => `${rows} rows (${percent}%)`,
  "data.missingValue": "missing",
  "data.emptyValue": "(empty)",

  // The scripts that mention a variable.
  "data.lookingInScripts": "Looking in scripts…",
  "data.noScriptMentions": (name: string): ReactNode => <>No script mentions <code className="var-name">{name}</code>.</>,
  "data.mentionedIn": (n: number) => `Mentioned in ${n} script${n === 1 ? "" : "s"}`,
  "data.showInLineage": "Show in lineage",
  /** A badge on a line that makes the variable: the code is `creates` or `changes`. */
  "data.sets": (sets: NonNullable<VariableUse["sets"]>): string => sets,
  "data.useLinked": "This script also reads or writes this dataset",
  "data.useUnlinked": "This script does not read this dataset; the name may refer to something else",

  // The scripts that create and use a dataset.
  "data.createdBy": "Created by",
  "data.usedBy": "Used by",
  "data.noScriptFound": "no script found",
  "data.scriptLine": (script: string, line: number) => `${script}, line ${line}`,
  "data.probably": (target: string, script: string, line: number) => `Probably: ${target} in ${script}, line ${line}`,

  // A dataset whose rows cannot be shown (Stata, SPSS, Excel).
  "data.reading": (name: string) => `Reading ${name}…`,
  "data.variables": (n: number) => `${n} variables`,
  "data.filterVariables": "Filter variables by name or label",
  "data.variable": "Variable",
  "data.type": "Type",
  "data.sheet": "Sheet",
  "data.label": "Label",
  "data.noPreview": (format: string) => `Row preview for ${format} files is not available yet.`,

  // The query view.
  "data.run": "Run",
  "data.running": "Running…",
  "data.queryHint": (): ReactNode => (
    <>
      Ctrl+Enter to run. File names are relative to the project folder; use <code>*</code> to read many files at once and{" "}
      <code>JOIN</code> to combine them. Stata, SAS, SPSS, Excel, R and Feather files are read as their tabs read them, one name each. Queries read files and show the result here.
    </>
  ),
  "data.result": "Result",
  "data.milliseconds": (ms: number) => `${ms} ms`,
};
