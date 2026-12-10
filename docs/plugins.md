# Writing frds plugins

Viewers and language support in frds are plugins, and so are the features of frds Pro beyond frds Lite, such as Data check (`pro/plugins/anomalies`). A plugin is a folder:

```
my-plugin/
  manifest.json
  index.js        an ES module
  ...             anything else it needs: workers, fonts, styles
```

## manifest.json

```json
{
  "id": "example.markdown",
  "name": "Markdown viewer",
  "version": "1.2.0",
  "description": "Renders Markdown files.",
  "main": "index.js",
  "minAppVersion": "3.0.0",
  "contributes": { "viewers": ["md", "markdown"] },
  "assets": [["node_modules/marked/LICENSE.md", "LICENSE-marked.md"]]
}
```

`id` may contain letters, digits, `.`, `-` and `_`. `version` and `minAppVersion` are [semantic versions](https://semver.org); a plugin that needs a newer frds is listed but not loaded. `contributes` lists what the plugin adds (`viewers` by file extension, `highlighters` by language, `blocks` by the language of the code blocks it draws, `datasetPanels` by panel id), for Settings to show before the plugin is loaded. `assets` is used only when building the shipped plugins: files copied next to the module, as `[from, to]` pairs, or `[from, to, ".ext"]` to copy only a folder's files with that extension.

## Where plugins live

- **Shipped with frds**, in the app's `plugins` resource folder. Read-only.
- **Installed by the user**, in the `plugins` folder of frds's data folder (Settings › Plugins › Install from folder copies one there).

When both have a plugin with the same `id`, the higher version is used, and a user copy wins a tie. A fix to a shipped plugin is delivered by giving the user a folder with a higher version: no reinstall, only a restart of frds.

Plugins run with the same rights as frds's own interface. Install only plugins you trust.

## The module

`index.js` exports `activate(api)`. The types are in [`src/plugins/types.ts`](../src/plugins/types.ts).

```js
export function activate(api) {
  api.registerViewer({
    id: "markdown",
    title: "Markdown",
    extensions: ["md", "markdown"],
    async mount(element, file, ctx) {
      const text = await ctx.readText();
      element.textContent = text;
      return { dispose() { element.replaceChildren(); } };
    },
  });
}
```

### Viewers

`registerViewer({ id, title, extensions, priority, mount })`. When a file is opened, the viewer with the highest `priority` for its extension is used. `mount(element, file, ctx)` draws into `element` and returns `{ dispose, setFocusLine?, setFind?, zoom? }`. If it throws, frds shows its plain view instead.

`zoom(step)` (added in 3.0.4) is called with 1, -1 or 0 when the user zooms the viewer in, out, or back to how the file opened: View ▸ Zoom In, Zoom Out and Actual Size (Ctrl+=, Ctrl+- and Ctrl+0, ⌘ on a Mac) while its tab is in front, or Ctrl (⌘) with the wheel or a pinch over it. A viewer without it is scaled by frds instead: what is inside the box it draws into, with the scrolling box itself left as it is.

`ctx` gives the viewer:

| | |
|---|---|
| `readBytes()`, `readText()` | the file's contents |
| `assetUrl(path)` | a URL for a file inside the plugin's folder; use it with `fetch` or `import` |
| `theme()`, `onThemeChange(fn)` | `"light"` or `"dark"` |
| `highlight(text, language)`, `languageOf(path)` | syntax colouring from whichever highlighter plugin handles the language |
| `openFile(path, line?)` | open another file in frds (a PDF's line is a page) |
| `focusLine`, `marks` | a line to show, and the lines where a script reads or writes files |
| `renderBlock(element, language, source)` | draw a fenced code block with the plugin that draws its language (see Block renderers); `null` if none does |
| `readNearby(relative)` | the text of a file beside the viewed one or in a folder under it (`code/study.do`), read as the viewed file is; `null` when it is not there. No absolute path and no `..` (added in 3.0.1; treat a missing `readNearby` as unable to read other files) |

Web workers must be started from the app's own origin. Fetch the worker script with `assetUrl` and start it from a `Blob` URL.

### Highlighters

`registerHighlighter({ id, languages, extensions, highlight })`. `extensions` maps file extensions to language names (`{ "py": "python" }`); `highlight(text, language)` returns one array of `{ text, kind }` tokens per line, where `kind` is `comment`, `string`, `number`, `keyword` or `plain`.

### Block renderers

`registerBlockRenderer({ id, languages, render })` draws fenced code blocks of those languages, such as ` ```mermaid `, in place of their code, in any viewer that asks (the shipped Markdown and notebook viewers do). `render(element, source, ctx)` draws into `element`; `ctx.assetUrl` points into the drawing plugin's own folder. If it throws or rejects, the viewer shows the code instead. A viewer asks with `ctx.renderBlock(element, language, source)`, which returns `null` when no plugin draws that language (added in 3.0.0; treat a missing `renderBlock` as returning `null`).

A large library is best loaded the first time it is needed, from `assetUrl`, so that it does not slow down frds's start.

### Dataset panels

Plugin ids starting with `frds.pro.` are reserved for frds Pro: such a plugin loads only with an frds Pro licence key, wherever it is installed from.

`registerDatasetPanel({ id, title, titles, mount })` adds a tab beside the schema in the dataset view, for work on the data itself, such as looking for unusual values (added in 3.0.0; treat a missing `registerDatasetPanel` as no support). `titles` gives the tab's name in other languages, by language code (`{ "zh-CN": "数据检查" }`). `mount(element, ctx)` draws into `element` and returns `{ dispose }`. List the panels under `contributes.datasetPanels` in the manifest. A panel's `ctx.openFile(path, line, find)` opens another file, as a page's does; for frds Pro plugins, `ctx.pro.invoke(command, args)` calls frds Pro's other commands (both added in 3.0.0).

`registerDatasetPage({ id, title, titles, mount })` adds a page about one dataset, in a tab of its own, for more than fits beside the schema (added in 3.0.0; treat a missing `registerDatasetPage` as no support). A panel opens it with `ctx.openPage(id)`; the tab is named with the page's title and the dataset's file name, and is kept between sessions like any other (it says so if the plugin is not loaded when it comes back). The page gets the same context as a panel; its `showCell` brings the dataset's own tab forward and marks the cell there. Both a panel and a page can call `ctx.filterRows(condition)` to show only the rows a condition picks out in the dataset's tab, as if typed into its filter (DuckDB SQL, such as `"prc" < 0`; treat a missing `filterRows` as no support). List the pages under `contributes.datasetPages` in the manifest.

`registerFilePage({ id, title, titles, command, commands, extensions, tabTitle, mount })` adds a page about one file, offered as `command` (such as "Compare with…"; `commands` by language) in the menu of every file whose extension is in `extensions`: in the side bar, a folder's list and the file's tab (added in 3.0.0; treat a missing `registerFilePage` as no support). It opens in a tab of its own, kept between sessions; `tabTitle(file, arg, locale)`, if given, names the tab from the page's state before the page is drawn (as for tabs brought back after a restart). `mount(element, ctx)` gets `ctx.file`; `ctx.arg`, the page's own state as a string (null at first), and `ctx.setArg(arg)` to keep new state with the tab; `ctx.setTitle(title)` to name the tab; `ctx.pickFile(extensions)` to ask for a file; `ctx.openFile`, `ctx.highlight`, `ctx.languageOf`, `ctx.assetUrl`, `ctx.theme`, `ctx.onThemeChange` and `ctx.locale` as a viewer has them; and, for frds Pro plugins, `ctx.pro.invoke(command, args)` for frds Pro's commands and `ctx.pro.on(event, listener)` to hear frds Pro's events (such as `literature-changed`), which returns a function that stops listening. List the pages under `contributes.filePages` in the manifest.

`registerPage({ id, title, titles, glyph, hint, hints, tabTitle, mount })` adds a page of the plugin's own, not about one file, with a button on the toolbar (added in 3.0.0; treat a missing `registerPage` as no support). It has one tab, kept between sessions. Its `ctx` is a file page's without `file`; both also have `ctx.folders`, the project's folders, `ctx.openFileAt(path, { rev, revPath, short, time, summary })` to open a text or code file as it was at a Git commit, read only, `ctx.listDir(path)`, a folder's files and folders (`{ name, path, dir, ext, size, modified, cloud }`), and `ctx.fileTree(element, { selected, dim, onPick })`, the side bar's own tree of the project's folders drawn into an element to pick a file from (`dim(path)` greys out files that cannot be picked; `onPick(path, open)` hears of a click, or of a double click with `open`; it returns `{ update, dispose }`). List the pages under `contributes.pages` in the manifest. A page's and a file page's `ctx.openFile(path, line, find)` can also give a phrase to find and mark in the file opened (added in 3.0.0); a PDF opens at page `line`.

A page's `ctx.viewFile(element, path, { line, find })` draws a file into an element with frds's own viewer for it (a PDF with the PDF viewer, at page `line` with `find` marked) and returns `{ show(line, find), dispose }`, or null when no viewer takes the file (added in 3.0.0).

`registerFolderRole({ id, title, titles, glyph })` offers a role a folder of a project can be given, as **Use as {title} folder** in a folder's menu in the side bar and folder lists (added in 3.0.0; treat a missing `registerFolderRole` as no support). Such folders, and more faintly the folders inside them, are marked with `glyph`. The roles are kept with the project; frds Pro's Literature offers `literature`. List them under `contributes.folderRoles` in the manifest.

`registerPaperInfo({ id, mount })` adds a line under a paper's title, authors and journal in its tab (added in 3.0.0; treat a missing `registerPaperInfo` as no support). `mount(element, ctx)` gets `ctx.path`; `ctx.showInPaper(page, phrase)` to show a page of the paper with a phrase found; `ctx.openPage(page, arg)` to open one of the plugin's own pages with its state; `ctx.theme`, `ctx.onThemeChange`, `ctx.locale`; and, for frds Pro plugins, `ctx.pro.invoke`. List them under `contributes.paperInfo` in the manifest.

`api.pro` gives frds Pro plugins frds Pro's commands and events from the start (`api.pro.invoke`, `api.pro.on`), not only in a view: Blueprint uses it to answer agents. `api.assetUrl(relative)` is a URL for a file shipped in the plugin's folder, as views have it, for a Web Worker started when needed (see `workers` in the manifest). Both were added in 3.0.1; treat a missing one as no support.

`ctx` gives the panel:

| | |
|---|---|
| `dataset` | the open file: `path`, `name`, `format`, `rowCount` (a guess while a large file is `counting`), `large`, and `columns` with each one's `name`, DuckDB type (`dtype`) and `label` |
| `scanColumns(names, { chunk })` | the same columns for every row, read through once from the first row to the last, about `chunk` rows at a time (100,000 by default): `next()` gives the next chunk, or null at the end, and `close()` stops early. frds reads no more than one chunk ahead, so memory stays near two chunks however large the file (added in 3.0.0; treat a missing `scanColumns` as no support) |
| `readColumns(names, { offset, limit })` | the values of some columns, for rows `offset..offset+limit` (all by default): `numbers` as `Float64Array`s, with dates as days since 1970-01-01, times as seconds since then, true and false as 1 and 0, and NaN for a missing value; `texts` as arrays of strings and nulls. At most 50 million values come at a time. A large Stata, SPSS, SAS or Feather file that is not loaded is read from its start, so a far offset takes longer |
| `pro` | frds Pro's Data check engine, which reads the dataset itself on all processors: `estimate(off)`, `check(request, whole, on)`, `recheck`, `stop` and `close` (see `ProEngine` in `src/plugins/types.ts`). Only `frds.pro.` plugins get it, and only with a licence key; otherwise it is missing |
| `showCell(row, column?)` | scroll the grid to a row, counted from 0 in the file, and mark a cell of it; a filter or sort in place is cleared first |
| `assetUrl`, `theme()`, `onThemeChange`, `locale` | as for viewers |

Heavy work belongs in a web worker (see Viewers): read the columns in the panel, then hand their buffers to the worker with `postMessage(data, [buffer, ...])`, which moves them without copying.

### The language frds shows

`ctx.locale` is the language of frds's interface, such as `en` or `zh-CN` (added in 3.0.0; treat a missing value as `en`). A viewer with words of its own, such as button labels, should show them in that language when it has them, and in English otherwise.

### Highlighting what a search found

`ctx.find` holds the words of the search that opened the file (lower case, possibly empty; treat a missing value as empty, since it was added in 3.0.0). A viewer that can show them should, and can return `setFind(words)` on its handle to be told when they change.

## The shipped plugins

| id | What it does |
| --- | --- |
| `frds.pdf` | PDF pages with zoom, page navigation and find (pdf.js) |
| `frds.docx` | Word documents (.docx) laid out in pages, with headers, footers, footnotes, tables and pictures, zoom, find and tracked changes at will; nothing runs and nothing is fetched (docx-preview) |
| `frds.highlight` | Colours Stata, SAS, Python, R, SQL, Julia, MATLAB, LaTeX, shell and PowerShell, with highlight.js |
| `frds.markdown` | Shows Markdown, Quarto and R Markdown formatted, with maths typeset (KaTeX); code chunks are shown, not run |
| `frds.notebook` | Jupyter notebooks: cells, saved text, tables and images; nothing is run |
| `frds.html` | HTML rendered in a shadow root, without scripts, forms, frames or remote content (DOMPurify) |
| `frds.mermaid` | Mermaid diagrams: ` ```mermaid ` blocks in the other viewers, and `.mmd` files; Mermaid is loaded when the first diagram is shown |
| `frds.image` | PNG, JPEG, GIF, WebP, BMP and SVG (as images, so SVG scripts do not run) |

Viewers style themselves with the app's CSS variables (`--bg`, `--fg`, `--muted`, `--border`, `--accent` and so on), so they follow the light and dark themes.

## Building the shipped plugins

The plugins shipped with frds are in `plugins/` and are built with `npm run build:plugins`, which bundles each `index.ts` with its dependencies into one module and copies the files listed under `assets` in its manifest. `tauri dev` and `tauri build` run it first.
