// English messages: app. See docs/translating.md.

import { formatNumber } from "../locale";

const s = (n: number) => (n === 1 ? "" : "s");

export const app = {
  // Notices
  "app.saveSettingsFailed": (error: string) => `Could not save settings: ${error}`,
  "app.openProjectFailed": (error: string) => `Could not open the project: ${error}`,
  "app.chooseNewProjectFolder": "Choose a folder for the new project",
  "app.addFolderTo": (project: string) => `Add a folder to ${project}`,
  "app.folderAlreadyInProject": (folder: string, project: string) => `${folder} is already part of ${project}.`,
  "app.folderRemoved": (folder: string, project: string) => `Removed ${folder} from ${project}. Nothing on disk was changed.`,
  "app.undo": "Undo",
  "app.datasetChanged": (name: string, scripts: number, outputs: number) =>
    `${name} changed. ${formatNumber(scripts)} script${s(scripts)} and ${formatNumber(outputs)} other file${s(outputs)} depend on it.`,
  "app.showLineage": "Show lineage",
  "app.pathCopied": "Path copied.",
  "app.rescanning": "Looking for changes in every folder…",
  "app.bulk.found": (folder: string, files: number, ext: string) =>
    `${folder} holds ${files.toLocaleString("en")} .${ext} files: they are listed by name, and their contents are not read, so indexing stays quick.`,
  "app.bulk.index": "Index their contents",
  "app.bulk.indexing": (folder: string) => `Reading the files in ${folder}, on every core…`,
  "app.starting": "Starting…",
  "app.dismiss": "Dismiss",

  // Toolbar
  "app.back": "Back (Alt+Left)",
  "app.forward": "Forward (Alt+Right)",
  "app.searchProject": "Search the project (Ctrl+Shift+F)",
  "app.lineageHint": "How data flows through the scripts, around the open file (Ctrl+Shift+L)",
  "app.queryHint": "SQL over the project files (Ctrl+Shift+Q)",
  "app.timelineHint": "The scripts, datasets and outputs by when they last changed",
  "app.changesHint": "What changed in the project since it was marked, as when an AI agent connected",
  "app.railProject": "Project",
  "app.railTools": "Tools",
  "app.search": "Search",
  "app.lineage": "Lineage",
  "app.query": "Query",
  "app.backToStart": "Back to the start (Esc)",
  "app.settings": "Settings",
  "app.viewSettings": "Settings for this tab",
  "app.focus": "Focus",
  "app.focusKey": "Focus: this tab alone in the window (F11)",
  "app.focusLeave": "Exit focus",
  "app.explorer": "Files",
  "app.explorerHint": "Show or hide the sidebar (Ctrl+B)",
  "app.viewSettingsNone": "This tab has no settings",
  "app.settingsAll": "Open in Settings",
  "app.close": "Close",

  // An open project with no tabs
  "app.start.search": "Find files, variables and words in code, notes and papers.",
  "app.start.lineage": "See which scripts read and write which data, from raw files to the paper.",
  "app.start.query": "Run SQL over the project files, joins included, to read and summarise them.",
  "app.start.timeline": "See when each script, dataset and output last changed, and what changed together.",
  "app.start.changes": "See what changed since the project was marked, as when an AI agent connected: scripts, data and outputs.",
  "app.empty.intro": "Open a file from the side bar, or start with one of these.",
  "app.empty.hint": (files: number) =>
    `${formatNumber(files)} files indexed. Single-click previews a file, double-click keeps it open, and files or tabs dragged to the right edge open side by side.`,

  // Welcome
  "app.welcome.tagline": "Browse a research project's datasets, code and papers, and see how they connect.",
  "app.welcome.projects": "Recent projects",
  "app.welcome.start": "Start",
  /** When a project was last opened, on the welcome screen. */
  "app.welcome.noFolders": "No folders",
  "app.welcome.forgetHint": "Remove this project from the list",
  "app.welcome.forget": "Remove from the list",
  "app.welcome.removed": (name: string) => `${name} removed from the list`,
  "app.welcome.undo": "Undo",
  "app.welcome.newProject": "New project from a folder…",

  // About
  "app.about.edition": "Lite",
  "app.about.editionPro": "Pro",
  "app.about.purpose": "frds is a desktop app for finding your way around research projects: browse datasets, code and papers, search across them, and see which scripts read and write which files.",
  "app.about.licence": "frds Lite is free and open source under the MIT licence, and is provided as is, without warranty.",
  "app.about.close": "Close",

  // Status bar
  "app.status.paused": "Indexing paused",
  "app.status.indexingFolder": (folder: string) => `Indexing ${folder}`,
  "app.status.progress": (done: number, total: number) => `${formatNumber(done)} of ${formatNumber(total)} changed files`,
  "app.status.queued": (n: number) => `${formatNumber(n)} more folder${s(n)} waiting`,
  "app.status.details": (texts: number, links: number) => `${formatNumber(texts)} text files · ${formatNumber(links)} links between files`,
  "app.status.unavailable": (folders: string[]) => `Not available: ${folders.join(", ")}`,
  "app.loose.note": (name: string) => `${name} is open on its own, outside any project.`,
  "app.loose.makeProject": "Open its folder as a project",
  "app.loose.projects": "Projects",
  "app.loose.empty": "The file is closed. Projects, above, goes back to your projects.",
  "app.status.summary": (files: number, datasets: number, variables: number, scripts: number) =>
    `${formatNumber(files)} file${s(files)} · ${formatNumber(datasets)} dataset${s(datasets)} · ${formatNumber(variables)} variable${s(variables)} · ${formatNumber(scripts)} script${s(scripts)}`,
  "app.status.papers": (n: number) => `${formatNumber(n)} paper${s(n)}`,
  "app.status.cloud": (n: number) => `☁ ${formatNumber(n)} only in the cloud`,
  "app.status.indexing": "Indexing…",
  "app.status.pause": "Pause",
  "app.status.resume": "Resume",
  "app.status.update": (version: string) => `frds ${version} is out`,
  "app.close.title": "Keep frds running?",
  "app.close.text": "It is still working. In the tray, it carries on quietly.",
  "app.close.remember": "Remember my choice",
  "app.close.quit": "Quit frds",
  "app.close.keep": "Keep running in the tray",
  "app.update.see": "See what's new",
  "app.update.later": "Later",
  "app.update.skip": "Skip this version",
  "app.status.updateHint": "Open the download page in your browser. frds downloads and installs nothing itself.",

  // Keyboard shortcuts
  "app.shortcuts.title": "Keyboard shortcuts",
  "app.shortcuts.mac": "On macOS, use ⌘ for Ctrl, and ⌘[ and ⌘] to go back and forward.",
  "app.shortcuts.search": "Search the project",
  "app.shortcuts.goToFile": "Go to a file",
  "app.shortcuts.backForward": "Back and forward (also the mouse's side buttons)",
  "app.shortcuts.nextTab": "Next and previous tab",
  "app.shortcuts.closeTab": "Close the tab",
  "app.shortcuts.reopenTab": "Reopen the last closed tab",
  "app.shortcuts.sidebar": "Show or hide the side bar",
  "app.shortcuts.focus": "Focus: the tab alone in the window, or back",
  "app.shortcuts.copyPath": "Copy the path of the open file",
  "app.shortcuts.rescan": "Rescan the project",
  "app.shortcuts.definitionKeys": "F12 or Ctrl+click",
  "app.shortcuts.definition": "Go to where the selected name is defined, in a script",
  "app.shortcuts.zoom": "Zoom the file in front in, out and back (or Ctrl with the wheel over it); elsewhere, larger, smaller and normal text",
  "app.zoomReset": "Back to 100%",
  "app.shortcuts.treeKeys": "Arrow keys, Enter",
  "app.shortcuts.tree": "Move through the file tree and open files",
  "app.shortcuts.middleClickKeys": "Middle click on a tab",
  "app.shortcuts.middleClick": "Close it",
  "app.shortcuts.doubleClickKeys": "Double click on a tab",
  "app.shortcuts.doubleClick": "Keep a preview tab open",

  // Tabs
  "app.tab.search": (query: string) => `Search: ${query}`,
  "app.tab.close": "Close",
  "app.tab.closeHint": "Close (Ctrl+W)",
  "app.tab.closeOthers": "Close others",
  "app.tab.closeRight": "Close to the right",
  "app.tab.keepOpen": "Keep open",
  "app.tab.splitRight": "Split right",
  "app.tab.copyPath": "Copy path",
  "app.tab.revealFinder": "Reveal in Finder",
  "app.tab.revealExplorer": "Reveal in File Explorer",
  "app.tab.revealFolder": "Open Containing Folder",

  // File icons
  "app.cloudOnly": "Only in the cloud: opening it downloads it",

  // Jobs and disk space
  "app.jobs.diskHint": (free: string, total: string) => `${free} free of ${total}`,
  // What frds uses of the computer, in the status bar.
  "app.usage.cpu": "CPU",
  "app.usage.memory": "Mem",
  "app.usage.read": "Disk Read",
  "app.usage.write": "Write",
  "app.usage.free": "Free",
  "app.usage.hint": "What frds uses, its web view included: processor (share of the whole computer), memory, and disk reads and writes. Choose what shows here in Settings ▸ Appearance.",
  "app.jobs.running": (n: number) => `${formatNumber(n)} job${s(n)} running`,
  "app.jobs.elapsed": (h: number, m: number, sec: number) => (h ? `${h}h ${m}m` : m ? `${m}m ${sec}s` : `${sec}s`),
  "app.jobs.detail": (elapsed: string, memory: string, pid: number) => `running ${elapsed} · ${memory} memory · pid ${pid}`,
};
