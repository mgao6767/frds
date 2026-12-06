// English messages: lineage. See docs/translating.md.

import type { ReactNode } from "react";
import { formatNumber } from "../locale";
import type { ColumnTouch, NodeKind } from "../../api";


/** "3 hours", "2 days": how much later, roughly. */
function later(s: number): string {
  const [n, unit] = s < 3600 ? [Math.max(1, Math.round(s / 60)), "minute"] : s < 86400 ? [Math.round(s / 3600), "hour"] : [Math.round(s / 86400), "day"];
  return `${n} ${unit}${n === 1 ? "" : "s"}`;
}

export const lineage = {
  "lineage.role.sets": (lines: string) => `sets at ${lines}`,
  "lineage.role.changes": (lines: string) => `changes at ${lines}`,
  "lineage.role.uses": (n: number) => `uses on ${n} line${n === 1 ? "" : "s"}`,
  "lineage.role.has": (name: string): ReactNode => <>has <code className="var-name">{name}</code></>,
  "lineage.role.passes": (name: string): ReactNode => <>passes <code className="var-name">{name}</code> on without naming it</>,
  "lineage.dup.sameFile": "Same variables, rows and file size; probably the same data saved twice",
  "lineage.dup.sameShape": "Same variables and number of rows",
  "lineage.dup.sameLabel": (label: string) => `Same label: “${label}”`,
  "lineage.dup.sameName": "Names that differ only in case or underscores",

  /** A badge for what a node is; `missing` is a file a script names that is not there. */
  "lineage.kind": (kind: NodeKind | "column"): string => (kind === "missing" ? "not found" : kind),
  /** What a script does with a column, as a badge: the code is `sets`, `changes` or `uses`. */
  "lineage.how": (how: ColumnTouch["how"]): string => how,
  "lineage.focusPlaceholder": "Focus on a file or a column…",
  "lineage.building": "Building the project graph…",
  "lineage.columnTitle": (name: string): ReactNode => <>Column <code className="var-name">{name}</code></>,
  "lineage.wholeProject": "Whole project",
  "lineage.wholeProjectHint": "Show every link in the project",
  "lineage.steps": "Steps",
  "lineage.centre": "Centre on the file in focus",
  "lineage.focusHere": "Focus here",
  "lineage.legend": "Legend",
  "lineage.legendClose": "Close",
  "lineage.legend.dataset": "Dataset",
  "lineage.legend.script": "Script, notebook or LaTeX file",
  "lineage.legend.file": "Other file: a table, figure, PDF or log",
  "lineage.legend.missing": "Named in a script but not found",
  "lineage.legend.selected": "The file in focus",
  "lineage.legend.upstream": "What it is made from",
  "lineage.legend.downstream": "What is made from it",
  "lineage.legend.edge": "Read or written: the arrow points the way data goes",
  "lineage.legend.uncertain": "A guess: the path was matched by its end, or with unknown parts",
  "lineage.legend.stale": "May be out of date: older than what makes it",
  "lineage.legend.git": "Changed since the last Git commit (M modified, A added, U not in Git)",
  "lineage.legend.how": "Scroll to move around; hold Ctrl (⌘ on a Mac) and scroll to zoom. Click a file to focus on it, double-click to open it, right-click for more.",
  "lineage.stepsAll": "All",
  "lineage.following": (name: string): ReactNode => <>Following <code className="var-name">{name}</code>…</>,
  "lineage.columnNowhere": (name: string): ReactNode => <>No dataset or script in the project has <code className="var-name">{name}</code>.</>,
  "lineage.noLinks":
    "There are no scripts or datasets in this project yet. Lineage draws Stata, Python, R, SQL and notebook files and the data they read and write.",
  "lineage.columnNote":
    "Matched by name, ignoring case; a rename starts a new name. Dashed links go through a script that never names the column, which may drop it.",
  "lineage.noScriptNames": "No script names it.",
  /** A file in focus that no script was found to read or write. */
  "lineage.fileAlone": (name: string) =>
    `No script in the project was found to read or write ${name}. frds cannot follow paths a script builds while it runs, such as names made in a loop.`,
  "lineage.open": "Open",
  /** The heading over files with no link; `drawn` of `n` are drawn. */
  "lineage.unlinked": (n: number, drawn: number) =>
    `No links found (${formatNumber(n)})${drawn < n ? `: the first ${formatNumber(drawn)}, by path` : ""}`,
  "lineage.nothingDepends": "Nothing in the project depends on this.",
  /** `depth` is how many steps are drawn, 0 for all. */
  "lineage.impact": (scripts: number, outputs: number, depth: number) =>
    `If this changes, ${scripts} script${scripts === 1 ? "" : "s"} and ${outputs} output${outputs === 1 ? "" : "s"} are affected${
      depth ? ` within ${depth} step${depth === 1 ? "" : "s"}` : ""
    }.`,
  "lineage.project": "Project",
  "lineage.selected": "Selected file",
  "lineage.affected": "Affected",
  "lineage.dependsOnTitle": "Depends on",
  "lineage.projectSummary": (scripts: number, datasets: number, links: number) =>
    `${scripts} scripts · ${datasets} datasets · ${links} links. Click a file, or pick a file or column above, to draw only what leads to it and what follows from it.`,
  "lineage.brokenLinks": "Broken links",
  "lineage.noneFound": "None found",
  "lineage.scriptLine": (script: string, line: number) => `${script}, line ${line}`,
  "lineage.stale": "May be out of date",
  "lineage.staleHint": "Files a script writes that are older than the script or what it reads. Run the script again if it changed. Sync apps and Git checkouts can change file times, so check before trusting this.",
  "lineage.staleBecause": (name: string, seconds: number) => `older than ${name}, changed ${later(seconds)} later`,
  "lineage.staleUpstream": (name: string) => `made from ${name}, which may be out of date`,
  "lineage.manifest": "Replication manifest",
  "lineage.manifestHint": "The project's data, code and outputs as Markdown for a replication package's README (Index ▸ Replication Manifest)",
  "manifest.title": "Replication manifest",
  "manifest.hint": "Drafted from the project's files and scripts. Copy it into your README; frds writes no file.",
  "manifest.copy": "Copy Markdown",
  "manifest.copied": "Copied",
  "manifest.showMarkdown": "Show Markdown",
  "manifest.showFormatted": "Show formatted",
  "manifest.refresh": "Refresh",
  "manifest.making": "Drafting the manifest…",
  "lineage.orphans": "Orphans",
  "lineage.orphansHint": "Datasets that no script reads or writes.",
  "lineage.duplicates": "Possible duplicates",
  "lineage.sameVariable": "Same variable, different names",
  /** A variable's name, shown as code, and the dataset it is in. */
  "timeline.title": "Timeline",
  "timeline.hint": "When each file last changed. Click a file for what it is made from and what is made from it.",
  "timeline.loading": "Reading the project…",
  "timeline.range.week": "Week",
  "timeline.range.month": "Month",
  "timeline.range.year": "Year",
  "timeline.range.all": "All",
  "timeline.filter": "Filter by name",
  "timeline.lane.scripts": "Scripts",
  "timeline.lane.data": "Datasets",
  "timeline.lane.outputs": "Outputs",
  "timeline.lane.documents": "Documents",
  "timeline.raw": "raw data",
  "timeline.mayBeStale": "may be out of date",
  "timeline.commit": "commit",
  "timeline.help": "Wheel to move, Ctrl+wheel to zoom, drag to pan",
  "timeline.zoomIn": "Click to zoom in",
  "timeline.focus": "Focus here",
  "timeline.sessions": (n: string, files: string) => `${n} sessions, ${files} files in view`,
  "timeline.leftOut": (n: string) => `${n} files in bulk folders left out`,
  "timeline.nothingInView": "Nothing changed in this span.",
  "timeline.empty": "No scripts, datasets or outputs yet.",
  "timeline.count.scripts": (n: string) => `${n} scripts`,
  "timeline.count.data": (n: string) => `${n} datasets`,
  "timeline.count.outputs": (n: string) => `${n} outputs`,
  "timeline.count.documents": (n: string) => `${n} documents`,
  "timeline.moreFiles": (n: string) => `and ${n} more`,
  "timeline.moreSessions": (n: string) => `Show more (${n} earlier sessions)`,
  "timeline.limit": "A file is shown when it last changed, not every time it did; in Git, commits mark earlier changes. A session is changes with no gap over 30 minutes.",
  "timeline.changed": (when: string) => `changed ${when}`,
  "timeline.staleBecause": (file: string, by: string) => `May be out of date: ${file} changed ${by} after it.`,
  "timeline.staleUpstream": (file: string) => `May be out of date: it is made from ${file}, which may be.`,
  "timeline.madeBy": "Made by",
  "timeline.madeFrom": "Made from",
  "timeline.reads": "Reads",
  "timeline.writes": "Writes",
  "timeline.readBy": "Read by",
  "timeline.sameTime": "same time",
  "timeline.after": (d: string) => `${d} after`,
  "timeline.before": (d: string) => `${d} before`,
  "timeline.days": (n: string) => `${n} days`,
  "timeline.hours": (n: string) => `${n} hours`,
  "timeline.minutes": (n: string) => (n === "1" ? "1 minute" : `${n} minutes`),
  "timeline.open": "Open",
  "timeline.showLineage": "Show in lineage",
};
