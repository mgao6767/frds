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
  "data.freezeTo": (name: string) => `Freeze columns up to ${name}`,
  "data.unfreeze": "Unfreeze columns",
  "data.hideColumn": (name: string) => `Hide ${name}`,
  "data.showHidden": (n: number) => (n ? `Show hidden columns (${n})` : "Show hidden columns"),
  "data.showAll": "Show all columns",
  "data.hiddenCount": (n: number) => (n === 1 ? "1 column hidden" : `${n} columns hidden`),
  "data.copy": "Copy",
  "data.copiedFirst": (n: number, of: number) => `Copied the first ${n.toLocaleString("en")} of ${of.toLocaleString("en")} rows selected.`,
  /** A cell's menu and a common value: `value` as shown, shortened if long; null for a missing one. */
  "data.onlyRows": (name: string, value: string | null) => `Only rows where ${name} is ${value ?? "missing"}`,
  "data.leaveOutRows": (name: string, value: string | null) => `Leave out rows where ${name} is ${value ?? "missing"}`,
  "data.follow": (name: string, value: string) => `Follow ${name} ${value} through the project`,
  "data.filterColumnsHint": "Press Enter to show the first column found in the rows",
  "data.hideDetails": "Hide details",
  "data.showDetails": "Show details",
  "data.showCodes": "Hide value labels",
  "data.showLabels": "Show value labels",
  "data.showSchema": "Show schema",
  "data.filterPlaceholder": (example: string) => `Filter rows, e.g. ${example}. Click a column header to sort.`,
  "data.filterPlaceholderLarge": (example: string) =>
    `Filter rows (reads the whole file), e.g. ${example}. Click a column header to sort.`,
  "data.filterPlaceholderPlain": "Filter rows with a condition on the columns. Click a column header to sort.",
  "data.filter": "Filter",
  "data.filtering": "Filtering…",
  "data.sorting": "Sorting…",
  /** After what a filter or sort of a large file is doing; `size` is written with its unit. */
  "data.readsWhole": (size: string) => `This reads the whole file, ${size}.`,
  /** The same at the end of a menu item that starts it. */
  "data.reads": (size: string) => `reads ${size}`,
  "data.sortingAsc": (column: string) => `Sorting by ${column}, smallest first…`,
  "data.sortingDesc": (column: string) => `Sorting by ${column}, largest first…`,
  "data.sortingRest": (first: string, column: string, others: string) => `Showing the first ${first} rows by ${column}; sorting the other ${others}…`,
  "data.sortRefused": "A filter or sort is running. Stop it before starting another.",
  "data.stop": "Stop",
  "data.clear": "Clear",
  "data.noColumns": "No columns.",
  "data.openAgain": "Open again",
  /** The row of a workbook's sheet names below its rows. */
  "data.sheets": "Sheets",
  "data.rowsUnread": "The dataset is not loaded.",
  "data.loadRows": "Load",

  // The schema panel.
  "data.filterColumns": (n: number) => `Filter ${n} columns`,
  "data.computingStats": "Working out statistics in the background…",
  /** Which rows the panel's statistics are of, while a filter is on. */
  "data.statsOfView": (rows: string) => (rows === "1" ? "Of the 1 row shown" : `Of the ${rows} rows shown`),
  "data.statsOfFile": "Of the whole file",
  "data.describeFile": "Describe the whole file",
  "data.describeView": "Describe the rows shown",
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
  /** `where`: "line 12", or in a notebook "cell 3, line 2". */
  "data.scriptLine": (script: string, where: string) => `${script}, ${where}`,
  "data.probably": (target: string, script: string, where: string) => `Probably: ${target} in ${script}, ${where}`,
  "data.cell": (cell: string) => `cell ${cell}`,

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
  "data.result": "Result",
  "data.milliseconds": (ms: number) => `${ms} ms`,
  // A dataset's overview: the dashboard beside its rows.
  "data.mode": "Show",
  "data.modeRows": "Rows",
  "data.modeOverview": "Overview",
  "ov.working": "Reading the data…",
  "ov.readWhole": (rows: string) => `From all ${rows} rows.`,
  "ov.readBlocks": (read: string, rows: string) =>
    `Shapes, shares and relationships come from ${read} of the ${rows} rows, read in blocks spread across the file.`,
  "ov.readFirst": (read: string, rows: string) => `Shapes, shares and relationships come from the first ${read} of the ${rows} rows.`,
  "ov.workingEvery": "Reading every row…",
  "ov.readEvery": (rows: string, some: string) =>
    `From all ${rows} rows. Percentiles, rank correlations and copied rows come from ${some} of them.`,
  "ov.readChoice": "Rows read",
  "ov.readSome": "A sample",
  "ov.readAll": "Every row",
  "ov.rows": "Rows",
  "ov.columns": "Columns",
  "ov.missingCells": "Cells missing",
  "ov.completeRows": "Rows with nothing missing",
  "ov.repeatedRows": "Rows that copy another",
  "ov.kind": (kind: string) =>
    ({ number: "Number", flag: "Two values", category: "Category", time: "Date", id: "Identifier", text: "Text" })[kind] ?? kind,
  "ov.notes": "Worth knowing",
  "ov.notesNone": "Nothing stands out in the rows read.",
  "ov.columnsHead": "Columns",
  "ov.missingHead": "Missing values",
  "ov.relatedHead": "Relationships",
  "ov.timeHead": "Over time",
  /** One thing worth knowing; `a` and `b` are column names, `v` a number or share already written out. */
  "ov.note": (kind: string, a: ReactNode, b: ReactNode, v: string, text: string): ReactNode => {
    switch (kind) {
      case "empty":
        return <>{a} has no values.</>;
      case "constant":
        return <>{a} is the same in every row{text ? ` (${text})` : ""}.</>;
      case "mostlyMissing":
        return <>{a} is missing in {v} of rows.</>;
      case "numbersAsText":
        return <>{a} is stored as text but reads as numbers.</>;
      case "dateAsNumber":
        return <>{a} holds dates written as numbers ({text}).</>;
      case "piledBoth":
        return <>{a} has {v} of its values at its smallest and as many at its largest: it looks winsorised or capped.</>;
      case "piledHigh":
        return <>{v} of {a} sits at its largest value, {text}: it may be capped there.</>;
      case "piledLow":
        return <>{v} of {a} sits at its smallest value, {text}: it may be cut off there.</>;
      case "mostlyZero":
        return <>{a} is zero in {v} of rows.</>;
      case "heavyTails":
        return <>{a} has heavy tails: {v} of its values lie far outside the usual range.</>;
      case "skewedRight":
        return <>{a} is strongly skewed, with a long tail of large values.</>;
      case "skewedLeft":
        return <>{a} is strongly skewed, with a long tail of small values.</>;
      case "infinite":
        return <>{a} holds {v} infinite values.</>;
      case "sameAs":
        return <>{a} and {b} carry the same information (correlation {v}).</>;
      case "movesWith":
        return <>{a} and {b} move closely together (correlation {v}).</>;
      case "startsAt":
        return <>{a} has no values before {text}.</>;
      case "endsAt":
        return <>{a} has no values after {text}.</>;
      case "keyRepeats":
        return b ? <>{v} rows share their {a} and {b} with another row.</> : <>{v} rows share their {a} with another row.</>;
      case "keyUnique":
        return b ? <>Each row is one {a} at one {b}: none comes twice.</> : <>Each row has its own {a}: none comes twice.</>;
      case "rowsRepeat":
        return <>{v} rows are exact copies of another row.</>;
      default:
        return <>{a}</>;
    }
  },
  "ov.find": "Find a column",
  "ov.allKinds": "All kinds",
  "ov.sort": "Order",
  "ov.sortFile": "As in the file",
  "ov.sortMissing": "Most missing first",
  "ov.sortSkew": "Most skewed first",
  "ov.sortDistinct": "Most different values first",
  "ov.showAll": (n: number) => `Show all ${n}`,
  "ov.noColumns": "No column matches.",
  "ov.noMissing": "None missing",
  "ov.missing": (share: string) => `${share} missing`,
  "ov.distinct": (n: string, more: boolean) => `${n}${more ? "+" : ""} different values`,
  "ov.other": (n: string) => `${n} other`,
  "ov.chars": (a: number, b: number) => (a === b ? `${a} characters` : `${a}–${b} characters`),
  "ov.stat": (name: string) =>
    ({
      min: "Smallest",
      max: "Largest",
      mean: "Mean",
      sd: "Standard deviation",
      median: "Median",
      skew: "Skewness",
      kurtosis: "Excess kurtosis",
      zeros: "Zeros",
      negatives: "Negative",
      missing: "Missing",
      distinct: "Different values",
    })[name] ?? name,
  "ov.close": "Close",
  "ov.scale": "Scale",
  "ov.linear": "Linear",
  "ov.log": "Log",
  "ov.smaller": (n: string) => `${n} smaller`,
  "ov.larger": (n: string) => `${n} larger`,
  "ov.outliers": (share: string, low: string, high: string) =>
    `${share} of values lie outside the usual range: ${low} below and ${high} above (more than 1.5 times the middle half's width beyond it).`,
  "ov.noOutliers": "No value lies outside the usual range (1.5 times the middle half's width beyond it).",
  "ov.wholeFile": "Whole file",
  "ov.rowsRead": "Rows read",
  "ov.values": (n: string) => `${n} rows`,
  "ov.noneMissing": "No value is missing in the rows read.",
  "ov.byColumn": "By column",
  "ov.together": "Missing together",
  "ov.togetherHint": "Each line is a set of columns missing in the same rows.",
  "ov.absentOverTime": (time: string) => `Over time, by ${time}`,
  "ov.absentHint": "Darker: more of the column missing in that stretch of time.",
  "ov.moreColumns": (n: number) => `and ${n} more`,
  "ov.relatedHint": "Correlations between columns of numbers. Identifiers, dates and categories are left out.",
  "ov.pearson": "Pearson",
  "ov.spearman": "Spearman (ranks)",
  "ov.strongest": "Strongest",
  "ov.relatedNone": "Fewer than two columns of numbers to compare.",
  "ov.relatedMore": (n: number) => `${n} more columns are not shown.`,
  "ov.positive": "Move together",
  "ov.negative": "Move apart",
  "ov.entity": "Entity",
  "ov.time": "Time",
  "ov.none": "None",
  "ov.guessed": "Chosen by frds from the columns; change them if they are not the key.",
  "ov.noTime": "No column of dates, years or months was found. Choose one if there is.",
  "ov.panelWorking": "Reading every row's key…",
  "ov.entities": "Entities",
  "ov.periods": "Periods",
  "ov.step": (step: string) => ({ year: "yearly", quarter: "quarterly", month: "monthly", day: "daily" })[step] ?? step,
  "ov.covers": "Covers",
  "ov.perEntity": "Rows per entity (median)",
  "ov.range": (a: string, b: string) => `${a} to ${b}`,
  "ov.inEvery": "Entities in every period",
  "ov.withGaps": "Entities with gaps",
  "ov.repeatedKeys": "Rows repeating a key",
  "ov.rowsOverTime": "Rows over time",
  "ov.entered": "Entities first seen",
  "ov.left": "Entities last seen",
  "ov.perEntityHist": "Entities by how many rows they have",
  "ov.entitiesMore": "More than 5 million entities: figures by entity are of the first 5 million.",
  "ov.unkeyed": (n: string) => `${n} rows have no time or no entity and are left out.`,
};
