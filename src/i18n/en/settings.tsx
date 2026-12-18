// English messages: settings. See docs/translating.md.

import type { ReactNode } from "react";

export const settings = {
  "settings.language": "Language",
  "settings.languageHint": "Follow the system uses the computer's language when frds is translated into it, and English otherwise",
  "settings.languageSystem": "Follow the system",

  "settings.appearance": "Appearance",
  "settings.theme": "Theme",
  "settings.themeSystem": "Follow the system",
  "settings.themeLight": "Light",
  "settings.themeDark": "Dark",
  "settings.textSize": "Text size",
  "settings.textSizeHint": "Also Ctrl + and Ctrl −",
  "settings.fileIcons": "File icons",
  "settings.rail": "Navigation bar",
  "settings.railLabels": "Show labels",
  "settings.railSize": "Size",
  "settings.railCompact": "Compact",
  "settings.railNormal": "Default",
  "settings.railLarge": "Large",
  "settings.fileIconsHint": "Icons from Material Icon Theme (MIT licence)",
  "settings.wrapLines": "Wrap long lines",
  "settings.wrapLinesHint": "In scripts, text files and code blocks. Off, long lines scroll sideways.",
  "settings.dataInMargin": "Data in the margin",
  "settings.dataInMarginHint": "Beside a script's lines, the datasets they read and write and the columns they set, with their statistics. Statistics of datasets under the large-file size are worked out automatically.",
  "settings.statusBar": "Status bar",
  "settings.statusBarHint": "On the right: what frds itself uses of the computer, and free space on the project's drive",
  "settings.statusCpu": "Processor use",
  "settings.statusMemory": "Memory use",
  "settings.statusDiskIo": "Disk reads and writes",
  "settings.statusDiskFree": "Free disk space",
  "settings.showHidden": "Show hidden files",
  "settings.showHiddenHint": "Files and folders whose names start with a dot",

  "settings.startup": "When frds starts",
  "settings.startupHint": "Open the project you had open, with its tabs, or start on the welcome screen with no tabs",
  "settings.startupRestore": "Pick up where I left off",
  "settings.startupFresh": "Start fresh",
  "settings.checkUpdates": "Look for a newer frds",
  "settings.checkUpdatesHint": "Asks frds.io for the latest version number; nothing about you is sent.",
  "settings.updateOpen": "Open the download page",
  "settings.tabs": "Startup and tabs",
  "settings.datasets": "Datasets",
  "settings.previewTabs": "Preview tabs",
  "settings.previewTabsHint": "A single click shows a file in a tab that the next single click replaces",
  "settings.maxTabs": "Most open tabs",
  "settings.maxTabsHint": "The oldest tab closes when another opens; each open dataset uses memory",
  "settings.overviewRows": "Rows an overview reads at once",
  "settings.overviewRowsHint":
    "A dataset with no more rows than this has every row in its overview. A longer one is summed up from this many of its rows, with a choice there to read every row. More rows take more memory and time.",
  "settings.largeFile": "Read large data files in place (MB)",
  "settings.largeFileHint":
    "Files this size or larger are not loaded: rows are read from the file as you scroll, and filters, sorts and statistics read the whole file. R and Excel files are always loaded.",

  "settings.memory": "Memory for data (GB)",
  "settings.memoryHint":
    "How much memory frds may use for data: for filters, sorts and statistics, and for what a Data check reads ahead and holds at once. More lets a check of every row keep pace with a fast disk. 0 uses a quarter of this computer's memory; at least 2 GB is used, and at most what the computer has.",

  "settings.indexing": "Indexing and search",
  "settings.watchFolders": "Watch folders for changes",
  "settings.watchFoldersHint": "Update the index as soon as files change",
  "settings.rescanMinutes": "Rescan every (minutes)",
  "settings.rescanMinutesHint": "0 turns the periodic rescan off; Index ▸ Rescan Project works any time",
  "settings.indexContents": "Search inside files",
  "settings.indexContentsHint": "Index the text of scripts, notes, text files and PDFs",
  "settings.searchComments": "Search comments",
  "settings.searchCommentsHint": "Let words match in scripts' comments. comment: searches them either way",
  "settings.maxIndexMb": "Largest file to read (MB)",
  "settings.maxIndexMbHint": "Bigger text files are listed by name only",
  "settings.skipFolders": "Folders to skip",
  "settings.skipFoldersHint": "Comma-separated names, skipped wherever they appear",

  "settings.cloud": "Cloud files",
  "settings.cloudOnly": "Files that are only in the cloud",
  "settings.cloudOnlyHint": "OneDrive, Dropbox and iCloud keep some files online only. frds leaves them out of indexing.",
  "settings.cloudAsk": "Ask before downloading",
  "settings.cloudOpen": "Download when opened",
  "settings.cloudNever": "Never download",

  "settings.project": "This project: path variables",
  /** The intro to path variables; `global root` is Stata code and stays as it is. */
  "settings.resolveWithComputer": "Use this computer's details to work out paths",
  "settings.resolveWithComputerHint":
    "Answers c(username), c(hostname), `: env X', os.getenv, Path.home(), ~ and similar from this computer, so a master do-file's branch for this computer is followed. The scripts are read, not run.",

  "settings.pro": "frds Pro",
  "settings.proIntro":
    "frds Pro adds plugins such as Data check, which works out what a dataset is and points to what to look at in it: values and rows that stand out, codes for missing, repeats and gaps, each with why. They come with frds and start working when you enter a licence key.",
  "settings.proKey": "Licence key",
  "settings.proActivate": "Activate",
  "settings.proLicensedTo": (name: string) => `Licensed to ${name}`,
  "settings.proDetails": (id: string, issued: string, expires: string | null) =>
    `Licence ${id}, issued ${issued}${expires ? `, valid until ${expires}` : ""}`,
  "settings.libraryKeep": (n: number) =>
    `Your literature library holds ${n} papers. Without frds Pro it cannot be opened, but its papers, notes, tags and lists are yours: export them as BibTeX and Markdown notes.`,
  "settings.libraryExport": "Export the library…",
  "settings.libraryKept": (n: number) => `Exported ${n} papers.`,
  "settings.proRemove": "Remove licence key",
  "settings.proRemoveHint": "Removes the key from this computer and frees its place, so the key can be used on another",
  "settings.proSubscription": (since: string) => `Subscription since ${since}`,
  "settings.proManage": "Manage subscription",
  "settings.proBuy": "Start a free trial",
  "settings.proActivating": "Activating…",
  "settings.proSaved": (problem: string) => `The saved licence key does not work: ${problem}`,
  "settings.plugins": "Plugins",
  "settings.changes": "Changes",
  "settings.changesIntro":
    "When an AI agent connects, frds marks the project: it notes each file's size and time and keeps copies of scripts up to 2 MB. Changes then lists what the agent changed and which outputs are now out of date. frds can also read each dataset once after the mark, quietly in the background, to say later how many rows were added, dropped or changed and which columns moved. It keeps no text from your data: only counts and, for numbers and dates, the min, max and mean. All of it stays in frds's own folder on this computer.",
  "settings.markOnConnect": "Mark when an agent connects",
  "settings.markOnConnectHint": "Off: mark the project yourself with Mark now on the Changes page",
  "settings.markDatasetsSection": "Datasets",
  "settings.markDatasets": "What to read",
  "settings.markDatasetsHint": "Columns: each column's missing values, distinct values, min, max and mean. Columns and rows: also enough to count rows added, dropped and changed, about 10 bits a row and at most 16 MB a dataset",
  "settings.markDatasetsOff": "Nothing",
  "settings.markDatasetsColumns": "Columns",
  "settings.markDatasetsRows": "Columns and rows",
  "settings.markLargestMb": "Largest to read (MB)",
  "settings.markLargestMbHint": "Larger datasets are compared by size and time only. 0 reads every dataset",
  "settings.markPace": "Pace",
  "settings.markPaceHint": "Gentle uses about a quarter of one processor, so you will not notice it. Normal uses about one, four times as fast. Both give way to everything else on this computer",
  "settings.markPaceGentle": "Gentle",
  "settings.markPaceNormal": "Normal",
  "settings.markCopiesSection": "Copies",
  "settings.markCopies": "Datasets too",
  "settings.markCopiesHint": "Scripts are always copied. Copies of datasets let frds Pro show a changed dataset beside its version from before",
  "settings.markCopyMb": "Largest dataset (MB)",
  "settings.markCopyMbHint": "Larger datasets are not copied",
  "settings.markCopiesMb": "Room in all (MB)",
  "settings.markCopiesMbHint": "Copies of scripts and datasets together, smallest first",
  "settings.pluginsIntro":
    "Viewers and syntax highlighting come from plugins, so they can be updated without reinstalling frds. A newer copy in your plugin folder replaces the one shipped with the app.",
  "settings.pluginsChanged": "Plugin changes take effect after a reload.",
  "settings.reloadNow": "Reload now",
  "settings.agents": "Agents",
  "settings.agentsIntro": "An AI agent on this computer (Claude Code, Codex, Cursor) can check its work on the open project through frds while frds is open: what each file is made from and feeds, what a change would affect, what is now out of date or broken, and a dataset's columns. With frds Pro it can also compare two datasets, run a Data check, and build a study's blueprint. frds reads the project and writes nothing to it.",
  "settings.agentsOn": "Let agents connect",
  "settings.agentsOnHint": "frds listens at an address on this computer only. Web pages cannot use it",
  "settings.agentsPort": "Port",
  "settings.agentsPortHint": "Change it only if another program uses this one",
  "settings.agentsAddress": "Address",
  "settings.agentsAddressHint": "Add it to your agent as an MCP server over HTTP. Open the project in frds first",
  "settings.agentsCopy": "Copy",
  "settings.agentsCopied": "Copied",
  "settings.agentsProblem": (port: number, why: string) => `frds cannot listen on port ${port}: ${why}. Choose another port.`,
  "settings.pluginsPro": "frds Pro features (need a licence key)",
  "settings.pluginsBuiltIn": "Built in and installed",
  "settings.pluginShipped": "shipped",
  "settings.pluginInstalled": "installed",
  "settings.pluginFailed": (error: string) => `Failed to start: ${error}`,
  "settings.pluginEnabled": "Enabled",
  "settings.saved": "Saved",
  "settings.pluginPreview": "Preview",
  "settings.pluginNeedsLicence": "Needs a frds Pro licence key: click to enter one",
  "settings.enterLicence": "Enter a licence key…",
  "settings.remove": "Remove",
  "settings.choosePluginFolder": "Choose a plugin folder (it has a manifest.json)",
  "settings.installPlugin": "Install plugin from folder…",
  "settings.pluginFolderHint": "Plugins are copied here",

  "settings.about": "About",
  "settings.thirdParty":
    "Built with open-source software: Tauri (MIT or Apache 2.0), DuckDB (MIT), SQLite (public domain), tree-sitter and its grammars (MIT), Apache Arrow (Apache 2.0), calamine (MIT), pdf.js (Apache 2.0), docx-preview (Apache 2.0), JSZip (MIT), highlight.js (BSD 3-Clause), marked (MIT), DOMPurify (Apache 2.0), smol-toml (BSD 3-Clause), KaTeX (MIT), Mermaid (MIT), React (MIT), Glide Data Grid (MIT), React Flow (MIT) and Material Icon Theme icons (MIT).",

  // Path variables
  "settings.pathVarPick": (name: string) => `What folder does ${name} stand for?`,
  "settings.pathVarsUnresolved": "Paths frds could not work out",
  "settings.pathVarsUnresolvedHint":
    "Scripts build these paths from macros or variables set elsewhere. Tell frds what each stands for; frds reads scripts but does not run them.",
  /** `link` draws its text as a link to the setting. */
  "settings.pathVarsUseComputer": (link: (text: string) => ReactNode): ReactNode => (
    <>
      Paths chosen by user name or environment variables can be worked out from this computer instead:{" "}
      {link("turn that on in Settings")}.
    </>
  ),
  /** `example` is one of the links, drawn as a link to the script. */
  "settings.pathVarUses": (n: number, example: ReactNode): ReactNode => (
    <>
      in {n} link{n === 1 ? "" : "s"}, e.g. {example}
    </>
  ),
  "settings.pathVarWhere": (script: string, line: number) => `${script}, line ${line}`,
  "settings.pathVarAgree": (n: number) => `${n} link${n === 1 ? "" : "s"} point to files that exist under this folder`,
  "settings.pathVarUse": (folder: string) => `Use ${folder}`,
  "settings.pathVarChoose": "Choose folder…",
  "settings.pathVarsSet": "Set for this project",
  "settings.pathVarsNone": "None yet.",
  "settings.pathVarChange": "Change…",
  "settings.pathVarName": "Name, e.g. root",
  "settings.pathVarFolder": "Folder it stands for",
  "settings.pathVarAdd": "Add",
};
