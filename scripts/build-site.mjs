// Builds the frds.io website.
//
//     node scripts/build-site.mjs [output-folder]
//
// Pages in website/ are HTML with a short header of settings:
//
//     ---
//     title: Download frds
//     description: One sentence for search engines and link previews.
//     nav: download          (the menu entry to mark as current)
//     layout: doc            (optional: a guide page, with the guide's menu)
//     bodyClass: subpage     (optional)
//     head: <link ...>       (optional: extra tags for <head>)
//     ---
//
// They are wrapped in website/_layout.html, and guide pages also in
// _doc.html with the guide's menu, a breadcrumb, the page's contents and the
// previous and next pages (the order is GUIDE below). `{{shot:name|alt}}`
// becomes a screenshot from img/<name>-<light|dark>-<1280|2560>.webp that
// follows the site's theme and opens larger when clicked; several screenshots of
// one feature are a carousel, a line each, named on its tab:
//
//     {{shots
//     name|Tab name|alt
//     name|Tab name|alt
//     }}
//
// `{{crop:name|alt}}`
// is a close-up from img/<name>-<theme>-2x.webp, and `{{version}}` is the
// app's version from package.json. `{{#released}}…{{/released}}` is kept only
// once a release is out (RELEASED_VERSION below), `{{^released}}…{{/released}}`
// only before; before, links to release downloads also become "Coming soon".
// Files starting with `_` are not published.
//
// Then CNAME is added, and for every page of the old site
// (website/legacy-paths.txt) that the new site does not have, a small page
// sends the visitor to the same path in the frds Python package's
// documentation.

import { copyFileSync, existsSync, mkdirSync, readdirSync, readFileSync, rmSync, statSync, writeFileSync } from "node:fs";
import { dirname, extname, join, relative, resolve, sep } from "node:path";
import { fileURLToPath } from "node:url";
import { OPS } from "../pro/plugins/blueprint/engine/ops.mjs";
import { FUNCTIONS } from "../pro/plugins/blueprint/engine/expr.mjs";

// Where the documentation of the frds Python package lives now.
const PYTHON_DOCS = "https://frds.readthedocs.io/en/latest/";

const root = resolve(dirname(fileURLToPath(import.meta.url)), "..");
const site = join(root, "website");
// node scripts/build-site.mjs [folder] [--serve [port]]
const args = process.argv.slice(2);
const flag = (name) => {
  const i = args.indexOf(name);
  return i < 0 ? null : args[i + 1] && !args[i + 1].startsWith("--") ? args[i + 1] : "";
};
const out = resolve(args.find((a, i) => !a.startsWith("--") && args[i - 1] !== "--serve") || join(root, "dist-site"));

// The latest release published on GitHub, such as "3.0.0"; null before the
// first. The download page links to its files, and latest.json names it,
// which is what frds asks to tell of a newer version. It is set here by hand
// once the release is public, and is not package.json's version: main moves
// on to the next version long before that one is out.
const RELEASED_VERSION = "3.2.1";
// A line on what is new in it, which frds shows beside the number: plain words, 140 characters at most.
const RELEASED_NOTE = "Fixes: a closed PDF frees its memory, files with [ or * in their names open, and Lineage reads more of Stata, SAS, R and Python.";
const RELEASED = RELEASED_VERSION !== null;
// The version the pages name: the latest release, or before the first, the one being made.
const VERSION = RELEASED_VERSION ?? JSON.parse(readFileSync(join(root, "package.json"), "utf8")).version;

// Keeps or drops the released and not-yet-released parts of a page, and
// before a release turns links to its files into "Coming soon".
function releaseState(html) {
  html = html
    .replace(/\{\{#released\}\}([\s\S]*?)\{\{\/released\}\}/g, (_, inner) => (RELEASED ? inner : ""))
    .replace(/\{\{\^released\}\}([\s\S]*?)\{\{\/released\}\}/g, (_, inner) => (RELEASED ? "" : inner));
  if (RELEASED) return html;
  return html.replace(
    /<a ([^>]*)href="https:\/\/github\.com\/mgao6767\/frds\/releases\/download\/[^"]*"([^>]*)>([\s\S]*?)<\/a>/g,
    (_, before, after, inner) => (/class="[^"]*\bbutton\b/.test(before + after) ? `<span class="soon">Coming soon</span>` : `<span>${inner}</span>`),
  );
}

// Files in website/ that are used to build the site but not published.
const NOT_PUBLISHED = new Set(["legacy-paths.txt"]);

const layout = readFileSync(join(site, "_layout.html"), "utf8");
const docLayout = readFileSync(join(site, "_doc.html"), "utf8");

function escapeHtml(s) {
  return s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");
}

/** A page's settings and body. */
function parse(text) {
  const m = /^---\r?\n([\s\S]*?)\r?\n---\r?\n/.exec(text);
  if (!m) return null;
  const meta = {};
  for (const line of m[1].split(/\r?\n/)) {
    const i = line.indexOf(":");
    if (i > 0) meta[line.slice(0, i).trim()] = line.slice(i + 1).trim();
  }
  return { meta, body: text.slice(m[0].length) };
}

/** The guide's pages, in reading order. */
const GUIDE = [
  ["index", "Overview"],
  ["getting-started", "Getting started"],
  ["search", "Search"],
  ["datasets", "Datasets and queries"],
  ["lineage", "Lineage and go to definition"],
  ["languages", "Languages"],
  ["plugins", "Plugins"],
];

/** Pages for one task each, as people search for it: [file, the link's words]. Each lists the others under it. */
const TASKS = [
  ["stata-viewer", "Open Stata .dta files"],
  ["sas-viewer", "Open SAS .sas7bdat files"],
  ["spss-viewer", "Open SPSS .sav files"],
  ["parquet-viewer", "Open Parquet files"],
  ["large-csv-viewer", "Open large CSV files"],
  ["stata-sql", "Query Stata files with SQL"],
  ["stata-dependency-graph", "Map a Stata project's do-files"],
  ["research-data-lineage", "Data lineage for research"],
  ["replication-package", "Prepare a replication package"],
  ["ai-agents-research", "Check what an AI agent changed"],
];

/** The task pages other than this one, as links. */
function related(here) {
  return `<ul class="task-links">${TASKS.filter(([f]) => f !== here)
    .map(([f, words]) => `<li><a href="/${f}">${escapeHtml(words)}</a></li>`)
    .join("")}</ul>`;
}

/** What search engines read about frds as an app, for pages about it. */
const APP_LD = {
  "@context": "https://schema.org",
  "@type": "SoftwareApplication",
  name: "frds",
  alternateName: "Financial Research Data Services",
  applicationCategory: "DeveloperApplication",
  applicationSubCategory: "Research data tool",
  operatingSystem: "Windows, macOS, Linux",
  url: "https://frds.io/",
  downloadUrl: "https://frds.io/download",
  softwareVersion: VERSION,
  offers: { "@type": "Offer", price: "0", priceCurrency: "USD" },
  author: { "@type": "Person", name: "Mingze Gao", url: "https://mingze-gao.com" },
};

/** A page's questions and answers (<section class="faq">, each a <details> with its <summary>), for search engines. */
function faqLd(body) {
  const faq = /<section[^>]*class="[^"]*\bfaq\b[^"]*"[^>]*>([\s\S]*?)<\/section>/.exec(body);
  if (!faq) return null;
  const text = (html) => html.replace(/<[^>]+>/g, "").replace(/\s+/g, " ").trim();
  const items = [...faq[1].matchAll(/<summary[^>]*>([\s\S]*?)<\/summary>([\s\S]*?)<\/details>/g)].map(([, q, a]) => ({
    "@type": "Question",
    name: text(q),
    acceptedAnswer: { "@type": "Answer", text: text(a) },
  }));
  return items.length ? { "@context": "https://schema.org", "@type": "FAQPage", mainEntity: items } : null;
}

const ld = (o) => `<script type="application/ld+json">${JSON.stringify(o).replace(/</g, "\\u003c")}</script>`;

/** The pages search engines are told of, by their address. */
const indexed = [];

let zooms = 0;

/** A screenshot in the site's theme (light or dark), sized for the screen, that
 * opens larger when clicked. */
function screenshot(rootPath, name, alt, zoom = false) {
  const src = (theme, w) => `${rootPath}img/${name}-${theme}-${w}.webp`;
  const set = (theme) => `${src(theme, 1280)} 1280w, ${src(theme, 2560)} 2560w`;
  // One a tour zooms into is taken at its full size, so it stays sharp close up.
  const sizes = zoom ? "2560px" : "(min-width: 1240px) 1180px, 94vw";
  const a = escapeHtml(alt);
  const id = `zoom-${name}-${++zooms}`;
  const loading = 'loading="lazy" decoding="async"';
  // One image per theme; the stylesheet hides the other, so it never loads.
  const picture = (attrs, sz) => ["dark", "light"].map((theme) =>
    `<img class="for-${theme}" src="${src(theme, 1280)}" srcset="${set(theme)}" sizes="${sz}" width="1280" height="800" alt="${a}" ${attrs}>`).join("\n");
  return `<div class="shot">
<button class="shot-open" type="button" popovertarget="${id}" aria-label="Enlarge: ${a}">${picture(loading, sizes)}</button>
<span class="shot-hint" aria-hidden="true">Click to enlarge</span>
<div id="${id}" class="zoom-view" popover>
<button class="zoom-close" type="button" popovertarget="${id}" popovertargetaction="hide">Close</button>
${picture('loading="lazy" decoding="async"', "96vw")}
</div>
</div>`;
}

let carousels = 0;

/** Screenshots of one feature, one at a time: a tab for each above them, and a
 * swipe or a scroll sideways between them. The site's script keeps the tabs in
 * step with the slide in view. */
function screenshots(rootPath, lines) {
  const n = ++carousels;
  const slides = lines
    .split(/\r?\n/)
    .map((l) => l.trim())
    .filter(Boolean)
    .map((l) => {
      const [name, label, ...alt] = l.split("|");
      return { name, label, alt: alt.join("|") };
    });
  const tabs = slides
    .map((s, i) => `<button type="button" class="shots-tab" aria-controls="shots-${n}-${i}"${i ? "" : ' aria-current="true"'}>${escapeHtml(s.label)}</button>`)
    .join("");
  const track = slides
    .map((s, i) => `<div class="shots-slide" id="shots-${n}-${i}" role="group" aria-label="${escapeHtml(s.label)}, ${i + 1} of ${slides.length}">
${screenshot(rootPath, s.name, s.alt)}
</div>`)
    .join("\n");
  return `<div class="shots" data-shots>
<div class="shots-tabs">${tabs}</div>
<div class="shots-track">
${track}
</div>
</div>`;
}

/** A close-up from a screenshot, at twice its size, in the visitor's theme. */
function crop(rootPath, name, alt) {
  const src = (theme) => `${rootPath}img/${name}-${theme}-2x.webp`;
  return ["dark", "light"].map((theme) =>
    `<img class="for-${theme}" src="${src(theme)}" width="319" height="540" alt="${escapeHtml(alt)}" loading="lazy" decoding="async">`).join("\n");
}

/** Fill in `{{name}}` and `{{current:entry}}` placeholders. */
function fill(template, values, current) {
  return template
    .replace(/\{\{current:([\w-]+)\}\}/g, (_, entry) => (entry === current ? ' aria-current="page"' : ""))
    .replace(/\{\{(\w+)\}\}/g, (_, key) => values[key] ?? "");
}

const slug = (text) =>
  text
    .replace(/<[^>]+>/g, "")
    .toLowerCase()
    .replace(/&[a-z]+;/g, "")
    .replace(/[^a-z0-9]+/g, "-")
    .replace(/^-|-$/g, "");

/** A guide page: its menu, breadcrumb, contents and previous and next pages. */
function guidePage(body, here) {
  const toc = [];
  // Every section is listed, one that names its own id too.
  body = body.replace(/<h2(?: id="([^"]*)")?>([\s\S]*?)<\/h2>/g, (_, own, text) => {
    const id = own || slug(text);
    toc.push(`<li><a href="#${id}">${text.replace(/<[^>]+>/g, "")}</a></li>`);
    return `<h2 id="${id}">${text}</h2>`;
  });
  const i = GUIDE.findIndex(([page]) => page === here);
  const nav = GUIDE.map(
    ([page, title]) => `      <li><a href="${page}.html"${page === here ? ' aria-current="page"' : ""}>${title}</a></li>`,
  ).join("\n");
  const prev = GUIDE[i - 1];
  const next = GUIDE[i + 1];
  const pager =
    (prev ? `<a class="prev" href="${prev[0]}.html"><small>Previous</small>${prev[1]}</a>` : "") +
    (next ? `<a class="next" href="${next[0]}.html"><small>Next</small>${next[1]}</a>` : "");
  return fill(docLayout, {
    content: body,
    guideNav: nav,
    crumb: here === "index" ? "" : `<span>${GUIDE[i]?.[1] ?? ""}</span>`,
    pager,
    toc: toc.length > 1 ? `<h2>On this page</h2><ul>${toc.join("")}</ul>` : "",
  });
}

// Blueprint's reference, written from the engine's own table of operations and
// functions (pro/plugins/blueprint/engine), so the guide says what frds accepts.
const codeSpans = (text) => escapeHtml(text).replace(/`([^`]+)`/g, "<code>$1</code>");
const tomlValue = (v) =>
  Array.isArray(v) ? `[${v.map(tomlValue).join(", ")}]` : v && typeof v === "object" ? `{ ${Object.entries(v).map(([k, x]) => `${k} = ${tomlValue(x)}`).join(", ")} }` : JSON.stringify(v);
function blueprintOperations() {
  return Object.entries(OPS)
    .map(([name, op]) => {
      const params = Object.entries(op.params ?? {}).map(([p, d]) => `<dt><code>${escapeHtml(p)}</code></dt><dd>${codeSpans(d)}</dd>`).join("");
      const example = ["[[step]]", ...Object.entries(op.example ?? {}).map(([k, v]) => `${k} = ${tomlValue(v)}`)].join("\n");
      return `<h3 id="op-${name}"><code>${name}</code></h3>\n<p>${codeSpans(op.doc)}</p>\n<dl class="params">${params}</dl>\n<pre class="code" tabindex="0"><code>${escapeHtml(example)}</code></pre>`;
    })
    .join("\n");
}
function blueprintFunctions() {
  const kinds = [
    ["row", "Row-wise, from the row's own values"],
    ["row or group", "Row-wise with two arguments, a group function with one"],
    ["group", "Group functions, over the rows of each group of derive's <code>by</code> (or all rows)"],
    ["panel", "Panel functions, n periods away in the data's entity and time, not n rows"],
    ["ordered", "Ordered functions, over the rows of each group in derive's <code>order</code>"],
  ];
  const args = (a) => (a.length === 1 ? `${a[0]} argument${a[0] === 1 ? "" : "s"}` : a[1] === 99 ? `${a[0]} or more arguments` : `${a[0]} or ${a[1]} arguments`);
  return `<dl class="params">${kinds
    .map(([k, label]) => `<dt>${label}</dt><dd>${Object.entries(FUNCTIONS).filter(([, f]) => f.kind === k).map(([n, f]) => `<code>${n}</code> <small>(${args(f.args)})</small>`).join(", ")}</dd>`)
    .join("")}</dl>`;
}

function render(file, rel) {
  const page = parse(readFileSync(file, "utf8"));
  if (!page) return null;
  // Links are absolute from the site's root, so they work however the server
  // spells the page's address (with or without .html or a trailing slash).
  const rootPath = "/";
  const pageDir = "/" + rel.split(/[\\/]/).slice(0, -1).map((p) => p + "/").join("");
  const { meta } = page;
  let body = page.body
    .replace(/\{\{shots\r?\n([\s\S]*?)\}\}/g, (_, lines) => screenshots(rootPath, lines))
    .replace(/\{\{shot:([\w-]+)\|([^|}]*)(\|zoom)?\}\}/g, (_, name, alt, zoom) => screenshot(rootPath, name, alt, !!zoom))
    .replace(/\{\{crop:([\w-]+)\|([^|}]*)\}\}/g, (_, name, alt) => crop(rootPath, name, alt))
    .replace(/\{\{version\}\}/g, VERSION)
    .replace(/\{\{blueprint:operations\}\}/g, () => blueprintOperations())
    .replace(/\{\{blueprint:functions\}\}/g, () => blueprintFunctions())
    .replace(/\{\{related\}\}/g, () => related(rel.replace(/\.html$/, "")));
  body = releaseState(body);
  if (meta.layout === "doc") body = guidePage(body, rel.split(/[\\/]/).pop().replace(/\.html$/, ""));
  const title = meta.layout === "doc" && !/frds/.test(meta.title) ? `${meta.title} · frds guide` : meta.title;
  // The page's address without ".html": how it is linked, and what search engines are told.
  const url = `https://frds.io${clean("/" + rel.split(/[\\/]/).join("/"))}`;
  const faq = faqLd(body);
  if (meta.noindex !== "true") indexed.push(url);
  return absolute(fill(
    layout,
    {
      title: escapeHtml(title ?? "frds"),
      description: escapeHtml(meta.description ?? ""),
      root: rootPath,
      head: [
        `<link rel="canonical" href="${url}">`,
        `<meta property="og:url" content="${url}">`,
        meta.noindex === "true" ? '<meta name="robots" content="noindex">' : "",
        meta.app === "true" ? ld(APP_LD) : "",
        faq ? ld(faq) : "",
        meta.head ?? "",
      ].filter(Boolean).join("\n"),
      url,
      bodyClass: escapeHtml([meta.bodyClass, meta.layout === "doc" ? "docs" : ""].filter(Boolean).join(" ")),
      content: body,
    },
    meta.layout === "doc" ? "docs" : meta.nav,
  ), pageDir);
}

/** A page's address as it is linked: without ".html", and a folder's index as the folder (/pro, /docs/, /). */
function clean(path) {
  return path.replace(/(^|\/)index\.html(?=$|#)/, "$1").replace(/\.html(?=$|#)/, "");
}

/** Make the page's relative links absolute from the site's root, and its links to pages without ".html". */
function absolute(html, pageDir) {
  const fix = (url) => {
    if (/^(?:[a-z]+:|\/|#|$)/i.test(url)) return url;
    const u = new URL(url, "https://frds.io" + pageDir);
    return u.pathname + u.hash;
  };
  return html
    .replace(/\b(href|src)="([^"]*)"/g, (_, attr, url) => `${attr}="${attr === "href" ? clean(fix(url)) : fix(url)}"`)
    .replace(/\b(srcset|imagesrcset)="([^"]*)"/g, (_, attr, set) =>
      `${attr}="${set.split(",").map((part) => part.trim().replace(/^\S+/, fix)).join(", ")}"`);
}

function build(from, to, top = true) {
  mkdirSync(to, { recursive: true });
  for (const entry of readdirSync(from, { withFileTypes: true })) {
    if (entry.name.startsWith("_") || (top && NOT_PUBLISHED.has(entry.name))) continue;
    const src = join(from, entry.name);
    const dst = join(to, entry.name);
    if (entry.isDirectory()) build(src, dst, false);
    else if (entry.name.endsWith(".html")) {
      const html = render(src, relative(site, src));
      if (html) writeFileSync(dst, html);
      else copyFileSync(src, dst);
    } else copyFileSync(src, dst);
  }
}

/** Bundle the home page's lineage graph (website/_flow) into js/hero-flow.js. */
async function bundleFlow() {
  const { build: vite } = await import("vite");
  const { default: react } = await import("@vitejs/plugin-react");
  await vite({
    configFile: false,
    root,
    logLevel: "warn",
    publicDir: false,
    plugins: [react()],
    build: {
      outDir: join(out, "js"),
      emptyOutDir: false,
      copyPublicDir: false,
      rollupOptions: {
        input: join(site, "_flow", "hero-flow.tsx"),
        output: { entryFileNames: "hero-flow.js", inlineDynamicImports: true },
      },
    },
  });
}

// The old site and the new documentation use the same paths.
function target(path) {
  return PYTHON_DOCS + path;
}

function redirectPage(url) {
  const u = escapeHtml(url);
  return `<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Moved to Read the Docs</title>
<meta name="robots" content="noindex">
<link rel="canonical" href="${u}">
<meta http-equiv="refresh" content="0; url=${u}">
</head>
<body>
<p>The documentation of the frds Python package has moved to <a href="${u}">${u}</a>.</p>
</body>
</html>
`;
}

if (out === site || out.startsWith(site + sep) || out.startsWith(site + "/")) {
  console.error("The output folder must be outside website/.");
  process.exit(1);
}

// Empty the output folder, but keep `.git`: the output is often a checkout
// of the gh-pages branch.
mkdirSync(out, { recursive: true });
for (const entry of readdirSync(out)) {
  if (entry !== ".git") rmSync(join(out, entry), { recursive: true, force: true });
}
build(site, out);
await bundleFlow();
writeFileSync(join(out, "CNAME"), "frds.io\n");
// For search engines: every page made from website/ that is not marked noindex, and where that list is.
writeFileSync(
  join(out, "sitemap.xml"),
  `<?xml version="1.0" encoding="UTF-8"?>\n<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n${indexed
    .sort()
    .map((u) => `  <url><loc>${u}</loc></url>`)
    .join("\n")}\n</urlset>\n`,
);
writeFileSync(join(out, "robots.txt"), "User-agent: *\nAllow: /\n\nSitemap: https://frds.io/sitemap.xml\n");
// A plain summary of the site for language models (llmstxt.org): what frds is, and the pages worth reading.
writeFileSync(join(out, "llms.txt"), `# frds

> frds (Financial Research Data Services) is a free desktop app for Windows, macOS and Linux that opens every dataset, script and draft in an empirical research project, maps how they connect from raw data to the paper, and shows what is out of date, broken or changed, by the researcher or by an AI agent. It runs on the researcher's computer; no data leaves it.

What frds does:

- Opens Stata (.dta), SAS (.sas7bdat, .xpt), SPSS (.sav), Parquet, CSV, Excel and other data files without the program that made them, and scrolls, filters and sorts millions of rows. A 16 GB CSV opens in a fraction of a second.
- Runs SQL (DuckDB) over the project's files, joining Stata, SAS, CSV and Parquet files with no import step.
- Reads Stata, R, Python, SAS and Julia scripts without running them and draws the lineage: which script reads and writes which file, and which tables and figures are older than the code or data behind them.
- Searches names, variables, code, comments, notes, PDFs and Word documents from one box.
- Drafts the README of a replication package for a journal's data editor.
- Answers AI coding agents (Claude Code, Codex, Cursor, any MCP client) about the project over a local MCP server, and shows what an agent changed afterwards.

frds Lite is free. frds Pro is a subscription that adds data checks, comparing two datasets, database connections (WRDS, PostgreSQL) and a literature library.

## Start here

- [Home](https://frds.io/): what frds is, with screenshots
- [Download](https://frds.io/download): installers for Windows, macOS and Linux
- [Guide](https://frds.io/docs/): how to use frds
- [Pricing](https://frds.io/pricing): frds Lite and frds Pro

## What people use it for

- [Open Stata .dta files without Stata](https://frds.io/stata-viewer)
- [Open SAS .sas7bdat files without SAS](https://frds.io/sas-viewer)
- [Open SPSS .sav files without SPSS](https://frds.io/spss-viewer)
- [Open Parquet files on the desktop](https://frds.io/parquet-viewer)
- [Open CSV files too large for Excel](https://frds.io/large-csv-viewer)
- [Query Stata .dta files with SQL](https://frds.io/stata-sql)
- [Stata do-file dependency graph](https://frds.io/stata-dependency-graph)
- [Data lineage for empirical research projects](https://frds.io/research-data-lineage)
- [Prepare a replication package](https://frds.io/replication-package)
- [Use Claude Code or Codex on a research project, safely](https://frds.io/ai-agents-research)

## Guide

- [Getting started](https://frds.io/docs/getting-started)
- [Datasets and queries](https://frds.io/docs/datasets)
- [Search](https://frds.io/docs/search)
- [Lineage](https://frds.io/docs/lineage)
- [frds for AI agents (MCP)](https://frds.io/docs/agents)
- [Plugins](https://frds.io/docs/plugins)

## Optional

- [frds Pro](https://frds.io/pro)
- [The frds Python package](https://frds.io/python): a separate, older library of measures for financial research
- [Source on GitHub](https://github.com/mgao6767/frds)
- [Privacy](https://frds.io/privacy)
`);
// What frds asks, at most once a day, to tell of a newer version (src-tauri/src/update.rs): only the number.
if (RELEASED) writeFileSync(join(out, "latest.json"), JSON.stringify(RELEASED_NOTE ? { version: RELEASED_VERSION, note: RELEASED_NOTE } : { version: RELEASED_VERSION }) + "\n");
if (!existsSync(join(out, ".nojekyll"))) writeFileSync(join(out, ".nojekyll"), "");

const legacy = readFileSync(join(site, "legacy-paths.txt"), "utf8")
  .split(/\r?\n/)
  .map((line) => line.trim().replace(/^\/+/, ""))
  .filter((line) => line && !line.startsWith("#"));

let redirects = 0;
for (const path of legacy) {
  if (path.split("/").includes("..")) continue;
  const file = join(out, ...path.split("/"));
  if (existsSync(file)) continue;
  mkdirSync(dirname(file), { recursive: true });
  writeFileSync(file, redirectPage(target(path)));
  redirects++;
}

console.log(`Built ${out}`);
console.log(`${legacy.length} old pages listed, ${redirects} redirect pages written.`);

// A preview at http://localhost:<port>/, served the way GitHub Pages does.
if (flag("--serve") !== null) {
  const { createServer } = await import("node:http");
  const port = Number(flag("--serve")) || 4321;
  const types = { ".html": "text/html; charset=utf-8", ".css": "text/css", ".js": "text/javascript", ".png": "image/png", ".webp": "image/webp", ".woff2": "font/woff2", ".txt": "text/plain" };
  createServer((req, res) => {
    const path = decodeURIComponent(new URL(req.url, "http://localhost").pathname);
    let file = join(out, ...path.split("/").filter((p) => p && p !== ".."));
    if (existsSync(file) && statSync(file).isDirectory()) {
      if (!path.endsWith("/")) return res.writeHead(301, { Location: path + "/" }).end();
      file = join(file, "index.html");
    }
    if (!existsSync(file) && existsSync(file + ".html")) file += ".html";
    if (!existsSync(file)) return res.writeHead(404).end("Not found");
    res.writeHead(200, { "Content-Type": types[extname(file)] ?? "application/octet-stream" }).end(readFileSync(file));
  }).listen(port, () => console.log(`Preview at http://localhost:${port}/`));
}
