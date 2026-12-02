# Writing frds plugins

Viewers and language support in frds are plugins, and features beyond frds Lite (such as those planned for frds Pro) are meant to be plugins too. A plugin is a folder:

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

`id` may contain letters, digits, `.`, `-` and `_`. `version` and `minAppVersion` are [semantic versions](https://semver.org); a plugin that needs a newer frds is listed but not loaded. `contributes` lists what the plugin adds (`viewers` by file extension, `highlighters` by language, `blocks` by the language of the code blocks it draws), for Settings to show before the plugin is loaded. `assets` is used only when building the shipped plugins: files copied next to the module, as `[from, to]` pairs, or `[from, to, ".ext"]` to copy only a folder's files with that extension.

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

`registerViewer({ id, title, extensions, priority, mount })`. When a file is opened, the viewer with the highest `priority` for its extension is used. `mount(element, file, ctx)` draws into `element` and returns `{ dispose, setFocusLine?, setFind? }`. If it throws, frds shows its plain view instead.

`ctx` gives the viewer:

| | |
|---|---|
| `readBytes()`, `readText()` | the file's contents |
| `assetUrl(path)` | a URL for a file inside the plugin's folder; use it with `fetch` or `import` |
| `theme()`, `onThemeChange(fn)` | `"light"` or `"dark"` |
| `highlight(text, language)`, `languageOf(path)` | syntax colouring from whichever highlighter plugin handles the language |
| `openFile(path, line?)` | open another file in frds |
| `focusLine`, `marks` | a line to show, and the lines where a script reads or writes files |
| `renderBlock(element, language, source)` | draw a fenced code block with the plugin that draws its language (see Block renderers); `null` if none does |

Web workers must be started from the app's own origin. Fetch the worker script with `assetUrl` and start it from a `Blob` URL.

### Highlighters

`registerHighlighter({ id, languages, extensions, highlight })`. `extensions` maps file extensions to language names (`{ "py": "python" }`); `highlight(text, language)` returns one array of `{ text, kind }` tokens per line, where `kind` is `comment`, `string`, `number`, `keyword` or `plain`.

### Block renderers

`registerBlockRenderer({ id, languages, render })` draws fenced code blocks of those languages, such as ` ```mermaid `, in place of their code, in any viewer that asks (the shipped Markdown and notebook viewers do). `render(element, source, ctx)` draws into `element`; `ctx.assetUrl` points into the drawing plugin's own folder. If it throws or rejects, the viewer shows the code instead. A viewer asks with `ctx.renderBlock(element, language, source)`, which returns `null` when no plugin draws that language (added in 3.0.0; treat a missing `renderBlock` as returning `null`).

A large library is best loaded the first time it is needed, from `assetUrl`, so that it does not slow down frds's start.

### The language frds shows

`ctx.locale` is the language of frds's interface, such as `en` or `zh-CN` (added in 3.0.0; treat a missing value as `en`). A viewer with words of its own, such as button labels, should show them in that language when it has them, and in English otherwise.

### Highlighting what a search found

`ctx.find` holds the words of the search that opened the file (lower case, possibly empty; treat a missing value as empty, since it was added in 3.0.0). A viewer that can show them should, and can return `setFind(words)` on its handle to be told when they change.

## The shipped plugins

| id | What it does |
| --- | --- |
| `frds.pdf` | PDF pages with zoom, page navigation and find (pdf.js) |
| `frds.highlight` | Colours Stata, SAS, Python, R, SQL, Julia, MATLAB, LaTeX, shell and PowerShell, with highlight.js |
| `frds.markdown` | Shows Markdown, Quarto and R Markdown formatted, with maths typeset (KaTeX); code chunks are shown, not run |
| `frds.notebook` | Jupyter notebooks: cells, saved text, tables and images; nothing is run |
| `frds.html` | HTML rendered in a shadow root, without scripts, forms, frames or remote content (DOMPurify) |
| `frds.mermaid` | Mermaid diagrams: ` ```mermaid ` blocks in the other viewers, and `.mmd` files; Mermaid is loaded when the first diagram is shown |
| `frds.image` | PNG, JPEG, GIF, WebP, BMP and SVG (as images, so SVG scripts do not run) |

Viewers style themselves with the app's CSS variables (`--bg`, `--fg`, `--muted`, `--border`, `--accent` and so on), so they follow the light and dark themes.

## Building the shipped plugins

The plugins shipped with frds are in `plugins/` and are built with `npm run build:plugins`, which bundles each `index.ts` with its dependencies into one module and copies the files listed under `assets` in its manifest. `tauri dev` and `tauri build` run it first.
