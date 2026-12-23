// English messages: Follow. See docs/translating.md.

const rowsWord = (n: string) => (n === "1" ? "row" : "rows");

export const follow = {
  "follow.title": "Follow",
  "follow.tab": (column: string, value: string) => `Follow ${column} ${value}`,
  "follow.column": "Column",
  "follow.value": "Value",
  "follow.go": "Follow",
  "follow.emptyText": "Name a column and a value to see which of the project's datasets have rows with it.",
  "follow.restored": "Kept from last time. Nothing has been read yet: choose Follow to look again.",
  "follow.loading": "Reading the project's datasets…",
  "follow.failed": (why: string) => `The project's datasets could not be listed: ${why}`,
  "follow.noDatasets": "This project has no datasets.",
  "follow.noColumn": (column: string) => `No dataset has a column named ${column}.`,
  /** `unknown`: how many datasets have columns the index does not know, or null for none. */
  "follow.have": (n: number, of: number, have: string, all: string, column: string, unknown: string | null) =>
    `${have} of ${all} ${of === 1 ? "dataset" : "datasets"} ${n === 1 ? "has" : "have"} ${column}${unknown === null ? "" : `; the columns of ${unknown} are not known`}`,
  "follow.indexing": "The project is still being indexed; more datasets may appear.",
  "follow.looking": "Looking…",
  /** While reading: how many of the datasets asked for are done, and the size of all of them. */
  "follow.progress": (done: string, all: string, size: string) => `${done} of ${all} done, ${size} in all`,
  "follow.stopHint": "Keeps what has been found",
  "follow.foundIn": (looked: number, found: string, all: string) => `Found in ${found} of the ${all} ${looked === 1 ? "dataset" : "datasets"} read`,
  "follow.toRead": (n: number, files: string, size: string) => `${files} large ${n === 1 ? "dataset" : "datasets"} not read, ${size}`,
  /** The same after reading was stopped. */
  "follow.leftToRead": (n: number, files: string, size: string) => `${files} ${n === 1 ? "dataset" : "datasets"} not read, ${size}`,
  "follow.lookAllHint": (size: string) => `Reads ${size}, which may take minutes. You can stop it at any time.`,
  "follow.look": "Look",
  "follow.lookIn": (file: string) => `Look in ${file}`,
  "follow.lookAll": "Look in all",
  "follow.again": "Try again",
  "follow.againIn": (file: string) => `Try ${file} again`,
  "follow.rows": (n: string) => `${n} ${rowsWord(n)}`,
  "follow.none": "No rows",
  "follow.waiting": "Waiting",
  "follow.notRead": (size: string) => `Not read, ${size}`,
  "follow.cloud": "Only in the cloud",
  "follow.unread": "Could not be read",
  "follow.dates": (column: string, first: string, last: string) => (first === last ? `${column} ${first}` : `${column} ${first} to ${last}`),
  "follow.openRows": "Open the dataset, filtered to these rows",
  "follow.open": "Open the dataset",
  "follow.missing": (file: string, others: number) => `Not here, though ${file} ${others === 0 ? "has it" : others === 1 ? "and 1 other dataset have it" : `and ${others} other datasets have it`}. `,
  /** `scripts` stands for links to the scripts, each worded by `follow.script`. */
  "follow.madeBy": (scripts: string) => `Made by ${scripts}`,
  "follow.script": (script: string, line: string) => `${script}, line ${line}`,
  "follow.scriptBetween": "; ",
  "follow.without": (n: string, column: string) => `Without a column named ${column} (${n})`,
  "follow.withoutHint": "Where a dataset names it otherwise, choose the column to look in.",
  "follow.choose": "Choose a column…",
  "follow.chooseIn": (file: string) => `Column to look in, ${file}`,
  "follow.columnsUnknown": (n: string) => `Columns not known (${n})`,
};
