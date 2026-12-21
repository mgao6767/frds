// English messages: files. See docs/translating.md.

import type { ReactNode } from "react";
import type { Definition } from "../../api";

const DEF_WORDS: Record<Definition["kind"], string> = {
  function: "function",
  class: "class",
  program: "program",
  table: "table",
  column: "sets",
  change: "changes",
  variable: "variable",
  macro: "macro",
};

export const files = {
  // Right-click menus
  "files.menu.revealFinder": "Reveal in Finder",
  "files.menu.revealExplorer": "Reveal in File Explorer",
  "files.menu.revealFolder": "Open Containing Folder",
  "files.menu.openDefault": "Open in default app",
  "files.menu.openDefaultRefused": "frds only opens data, documents and images in other programs, since other files could run code",
  "files.menu.copyPath": "Copy path",
  "files.menu.copyRelativePath": "Copy relative path",
  "files.menu.copyName": "Copy name",
  "files.menu.pathCopied": "Path copied.",
  "files.menu.relativePathCopied": "Relative path copied.",
  "files.menu.nameCopied": "Name copied.",
  "files.menu.openAsList": "Open as list",
  "files.menu.searchFolder": "Search in this folder",
  "files.menu.useRole": (title: string) => `Use as ${title} folder`,
  "files.menu.stopRole": (title: string) => `Stop using as ${title} folder`,
  "files.role.inherited": (title: string) => `In a ${title} folder`,
  "files.menu.open": "Open",
  "files.menu.openSide": "Open to the side",
  "files.menu.showLineage": "Show in lineage",
  "files.menu.query": "Query this file",
  "files.menu.findReaders": "Find scripts that read it",
  "files.menu.findWrites": "Find what it writes",
  "files.menu.role": "Treat as",
  "files.menu.roleAutomatic": "Automatic",
  "files.role.raw": "Raw data",
  "files.role.derived": "Derived data",
  "files.role.script": "Scripts",
  "files.role.output": "Outputs",
  "files.role.document": "Documents",
  "files.role.other": "Other",
  "files.roles.folders": "By folder",
  "files.roles.roles": "By what each file is for, and its type",
  "files.types.none": "No extension",
  "files.roles.bulk": (n: string) => `${n} files in bulk folders not shown`,
  "files.roles.set": "Role set by you",
  "files.roles.openList": "Open as a list",
  "files.roles.loading": "Working out what each file is for…",
  "files.roles.summary": (n: number, files: string, size: string) => `${files} file${n === 1 ? "" : "s"} · ${size}`,
  "files.roles.filter": "Filter by name or folder",
  "files.roles.empty": "No files.",
  "files.folder.folder": "Folder",

  // Side bar
  "files.sidebar.switchProject": "Switch project",
  "files.sidebar.addFolder": "Add a folder to this project",
  "files.sidebar.rescan": "Look for changes in every folder of the project (F5)",
  "files.sidebar.folderCount": (n: number, count: string) => `${count} folder${n === 1 ? "" : "s"}`,
  "files.sidebar.closeProject": "Close project",
  "files.sidebar.newProject": "New project…",
  "files.sidebar.noFolders": "This project has no folders yet.",
  "files.sidebar.addFolderLink": "Add a folder…",
  "files.sidebar.unavailableTitle": (path: string) => `${path}\nNot available right now (unplugged or offline?)`,
  "files.sidebar.addAnother": "Add another folder…",
  "files.sidebar.remove": "Remove from project",
  "files.sidebar.removeHint": "Nothing on disk is changed",
  "files.sidebar.unavailable": "unavailable",
  "files.sidebar.searchFolder": "Search in this folder",
  "files.sidebar.removeTitle": "Remove this folder from the project (nothing is deleted)",

  // A file's tab
  "files.tab.opening": (name: string) => `Opening ${name}…`,
  "files.tab.cloudOnly": (name: ReactNode): ReactNode => <>{name} is only in the cloud.</>,
  "files.tab.cloudOff": "Downloading cloud-only files is turned off in Settings.",
  "files.tab.cloudAsk": "Opening it downloads it to this computer through your sync app (OneDrive, Dropbox, iCloud…).",
  "files.tab.download": "Download and open",
  "files.tab.downloadAgain": "Try again",
  "files.tab.downloading": (name: string) => `Downloading ${name}…`,
  "files.tab.downloadingHint": "Your sync app is fetching it; a large file can take a while. It opens when it is here.",
  "files.tab.noViewer": "No viewer for this kind of file.",
  "files.tab.showAsText": "Show it as text",

  // Kinds of file, in the folder list
  "files.kind.dir": "Folder",
  "files.kind.data": "Dataset",
  "files.kind.code": "Script",
  "files.kind.paper": "PDF",
  "files.kind.text": "Text",
  "files.kind.other": "File",
  "files.kind.withExt": (kind: string, ext: string) => `${kind} (.${ext})`,

  "files.loading": "Loading…",

  // Folder list
  "files.folder.filter": "Filter this folder",
  "files.folder.summary": (folders: string, files: string, size: string) => `${folders} folders · ${files} files · ${size}`,
  "files.folder.cloud": (n: string) => ` · ${n} only in the cloud`,
  "files.bulk.names": (n: string, ext: string) => `${n} .${ext} files here are listed by name; their contents are not indexed, so search does not find words in them.`,
  "files.bulk.indexed": (n: string, ext: string) => `The contents of the ${n} .${ext} files here are indexed, as asked.`,
  "files.bulk.index": "Index their contents",
  "files.bulk.stop": "Stop indexing their contents",
  "files.folder.name": "Name",
  "files.folder.modified": "Modified",
  "files.folder.kind": "Kind",
  "files.folder.size": "Size",
  "files.folder.noMatch": "Nothing matches.",
  "files.folder.empty": "This folder is empty.",

  // File tree
  "files.tree.empty": "Empty folder",
  "files.tree.cloudTitle": (path: string) => `${path}\nOnly in the cloud; opening it downloads it`,

  // A script's reads, writes and definitions
  "files.io.none": "None found",
  "files.io.unresolvedTitle": (target: string) => `Could not work out the full path of ${target}`,
  "files.io.notFoundTitle": (path: string) => `Not found: ${path}`,
  "files.io.line": (line: string) => `line ${line}`,
  /** Where a line of a notebook is: its code cell, and the line in it. */
  "files.io.cellLine": (cell: string, line: string) => `cell ${cell}, line ${line}`,
  "files.io.unresolved": "unresolved",
  "files.io.workedOut": "worked out",
  "files.io.why": (note: string): string => {
    const [kind, n] = note.split(":");
    if (kind === "agree") return `Part of the path was not written out. ${n} of this script's paths built the same way are files in this folder.`;
    if (kind === "columns") return `Part of the path was not written out. The dataset here has ${n} of the columns this script names.`;
    return "Part of the path was not written out. This is the only place in the project the rest of it is.";
  },
  "files.io.notFound": "not found",
  /** `where`: "line 12", or in a notebook "cell 3, line 2". */
  "files.io.defTitle": (kind: Definition["kind"], name: string, where: string) => `${DEF_WORDS[kind]} ${name}, ${where}`,
  /** Beside a definition in the list: its kind (not for columns) and where it is. */
  "files.io.defLine": (kind: Definition["kind"], where: string) => (kind === "column" ? where : `${DEF_WORDS[kind]} · ${where}`),
  "files.io.counts": (reads: string, writes: string) => `reads ${reads} · writes ${writes}`,
  "files.io.reads": "Reads",
  "files.margin.shape": (rows: string, cols: string) => `${rows} × ${cols}`,
  "files.margin.columns": (cols: string) => `${cols} columns`,
  "files.margin.rows": (rows: string) => `${rows} rows`,
  "files.margin.datasetTitle": (path: string) => `${path}: click for its columns`,
  "files.margin.columnTitle": (name: string, dataset: string) => `${name} as this script saves it in ${dataset}: click for more`,
  "files.margin.unreadable": "Its columns could not be read.",
  "files.margin.more": (n: string) => `and ${n} more`,
  "files.margin.open": "Open",
  "files.margin.lineage": "Show in lineage",
  "files.margin.median": (v: string) => `median ${v}`,
  "files.margin.distinct": (n: string) => `${n} distinct`,
  "files.margin.missing": (p: string) => `${p}% missing`,
  "files.margin.in": (dataset: string) => `in ${dataset}`,
  "files.margin.notWorkedOut": "Its statistics are not worked out yet.",
  "files.margin.workOut": "Work them out",
  "files.margin.working": "Working out…",
  "files.margin.notSaved": "not saved",
  "files.margin.notSavedTitle": (name: string) => `${name} is in none of the datasets this script saves: a temporary column, or dropped before saving`,
  "files.margin.notIn": (files: string) => `Not in the datasets this script saves: ${files}. A temporary column, or one dropped before saving.`,
  "files.margin.uses": (n: string) => (n === "1" ? "Uses 1 column" : `Uses ${n} columns`),
  "files.margin.usesTitle": (names: string) => `Uses ${names}: click for their statistics`,
  "files.margin.from": (files: string) => `from ${files}`,
  "files.margin.notWorkedOutIn": (file: string) => `Statistics of ${file} are not worked out yet.`,
  "files.margin.checking": "Reading the datasets this script saves…",
  "files.margin.unmade": "not made yet",
  "files.margin.unmadeLong": "The datasets this script saves are not there yet: run it to see this column.",
  "files.margin.stat.min": "min",
  "files.margin.stat.q25": "25%",
  "files.margin.stat.median": "median",
  "files.margin.stat.q75": "75%",
  "files.margin.stat.max": "max",
  "files.margin.stat.mean": "mean",
  "files.margin.stat.sd": "sd",
  "files.margin.stat.missing": "missing",
  "files.margin.stat.distinct": "distinct",
  "files.io.writes": "Writes",
  "files.io.defines": "Defines",
  "files.io.setsColumns": "Sets columns",

  // Text view
  "files.text.noDefinition": (name: string) => `No definition of ${name} found in the project`,
  /** A place `name` is defined, in the menu of several: "function f  code/a.do:12". */
  "files.text.defSite": (kind: Definition["kind"], name: string, where: string) => `${DEF_WORDS[kind] ?? kind} ${name}  ${where}`,
  "files.text.goToDefinition": (name: string) => `Go to definition of ${name}`,
  "files.text.showInLineage": (name: string) => `Show ${name} in lineage`,
  "files.text.searchProject": (name: string) => `Search the project for ${name}`,
  "files.text.jsonAsSaved": "Show as saved",
  "files.text.jsonAsSavedHint": "Show the file exactly as it is written",
  "files.text.jsonFormat": "Format",
  "files.text.jsonFormatHint": "Lay the JSON out compactly, short arrays and objects on one line; no value is changed",
  "files.text.copy": "Copy",
  /** The find bar: "3 of 12 for <words>", or "No matches for <words>" when `current` is null. */
  "files.text.findStatus": (current: string | null, total: string, words: ReactNode): ReactNode => (
    <>
      {current ? `${current} of ${total}` : "No matches"} for {words}
    </>
  ),
  "files.text.prevMatch": "Previous match",
  "files.text.nextMatch": "Next match",
  "files.text.stopHighlighting": "Stop highlighting",
  "files.text.ctrlClickHint": "Ctrl+click a name, or click it and press F12, to go to where it is defined",
  "files.text.truncated": "Showing the first 512 KB of this file.",

  // Papers
  "files.paper.reading": (name: string) => `Reading ${name}…`,
  "files.paper.pages": (n: number, count: string) => `PDF · ${count} page${n === 1 ? "" : "s"}`,
  "files.paper.doi": "DOI",

  // Plugin viewers
  "files.plugin.failed": (viewer: string, error: string) => `The ${viewer} viewer could not show this file: ${error}`,

  // Tags and notes
  "files.notes.tags": "Tags",
  "files.notes.removeTag": (tag: string) => `Remove ${tag}`,
  "files.notes.addTag": "Add tag",
  "files.notes.addNote": "Add note",
  "files.notes.placeholder": "Notes about this file, e.g. where it came from or what to watch out for. Saved when you click away.",
  "files.git.modified": "Modified since the last commit",
  "files.git.added": "Added, not yet committed",
  "files.git.untracked": "Not in Git yet",
  "files.git.folder": "Holds files changed since the last commit",
  "files.git.lineAdded": "Added since the last commit",
  "files.git.lineChanged": "Changed since the last commit",
  "files.git.lineDeleted": "Lines deleted here since the last commit",
  "files.git.compareHint": "Click to compare with the last commit",
  "files.git.asAt": (short: string, date: string, summary: string) => `As at ${short}, ${date}: “${summary}”. Read only.`,
};
