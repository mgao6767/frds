// English messages: search. See docs/translating.md.

import type { ReactNode } from "react";

/** Shows a filter word, such as `kind:`, as code. Filter words are never translated. */
type Code = (word: string) => ReactNode;

export const search = {
  "search.placeholder": "Search everything: files, variables, code, comments, notes and papers",
  "search.saveTitle": "Keep this search in the side bar",
  "search.saved": "Saved",
  "search.save": "Save as smart folder",
  "search.help":
    "Type anything. Words match file names, the variables and labels of datasets, the code and comments of scripts, notes, papers and text files, and where names are defined. Every word must match; the last may be the start of a word. Narrow the results with the choices that appear above them.",
  "search.syntax": "Search syntax",
  "search.syntaxHelp": (c: Code): ReactNode => (
    <>
      Filters can also be typed: {c("kind:")} (data, code, paper, text), {c("ext:")}, {c("in:")} (a folder),{" "}
      {c("name:")}, {c("var:")}, {c("tag:")}, {c("reads:")}, {c("writes:")}, {c("uses:")} (code that mentions a
      variable), {c("def:")} (where a function, program, table or column is defined or set), {c("comment:")} (words in
      comments) and {c("found:")} (name, variables, definitions, contents, comments, notes). {c("*")} matches any
      ending; put names with spaces in quotes.
    </>
  ),
  "search.contentsOff": "Searching inside files is turned off in Settings, so only names and variables match.",

  "search.kind.data": "Datasets",
  "search.kind.code": "Scripts",
  "search.kind.paper": "Papers",
  "search.kind.text": "Text and notes",
  "search.kind.other": "Other files",
  "search.kind.dir": "Folders",

  "search.place.name": "File name",
  "search.place.variables": "Variables",
  "search.place.definitions": "Definitions",
  "search.place.contents": "Code and text",
  "search.place.comments": "Comments",
  "search.place.notes": "Notes",
  /** Where a result matched, as a list of the place names above. */
  "search.foundIn": (places: string[]) => places.map((p) => p.toLowerCase()).join(", "),

  "search.chips.kind": "Kind",
  "search.chips.found": "Found in",
  "search.chips.type": "Type",
  "search.chips.folder": "Folder",
  "search.clearChoices": "Clear choices",

  /** `count` is `n` written out as the language writes numbers. */
  "search.results": (n: number, count: string) => `${count} result${n === 1 ? "" : "s"}`,
  "search.showingFirst": (count: string) => `, showing the first ${count}`,
  "search.took": (ms: string) => ` · ${ms} ms`,

  "search.groupBy": "Group by",
  "search.group.none": "Nothing",
  "search.group.kind": "Kind",
  "search.group.folder": "Folder",
  "search.group.type": "File type",
  "search.group.root": "Project folder",
  "search.noExtension": "(no extension)",
  "search.topLevel": "(top level)",

  "search.sortBy": "Sort by",
  "search.sort.relevance": "Relevance",
  "search.sort.name": "Name",
  "search.sort.modified": "Date modified",
  "search.sort.size": "Size",
  "search.sort.path": "Path",

  "search.noneWithChoices": "Nothing matches with these choices.",
  "search.noneForQuery": (query: string) => `Nothing matches every word of “${query}”.`,
  "search.variableBadge": "variable",
  /** `count` is the number of rows written out. */
  "search.rows": (count: string) => ` · ${count} rows`,
  "search.moreMatches": (count: string) => `+${count} more`,

  "search.smartFolders": "Smart folders",
  "search.removeSmartFolder": "Remove smart folder",
  "search.tags": "Tags",
};
