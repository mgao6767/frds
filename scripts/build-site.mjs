// Builds the frds.io website.
//
//     node scripts/build-site.mjs [output-folder]
//
// Copies website/ to the output folder (default dist-site/), adds CNAME, and
// for every page of the old site (website/legacy-paths.txt) that the new site
// does not have, writes a small page that sends the visitor to the same path
// in the documentation of the frds Python package.

import { copyFileSync, existsSync, mkdirSync, readdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

// Where the documentation of the frds Python package lives now.
const PYTHON_DOCS = "https://frds.readthedocs.io/en/latest/";

const root = resolve(dirname(fileURLToPath(import.meta.url)), "..");
const site = join(root, "website");
const out = resolve(process.argv[2] || join(root, "dist-site"));

// Files in website/ that are used to build the site but not published.
const NOT_PUBLISHED = new Set(["legacy-paths.txt"]);

function copyDir(from, to, top = true) {
  mkdirSync(to, { recursive: true });
  for (const entry of readdirSync(from, { withFileTypes: true })) {
    if (top && NOT_PUBLISHED.has(entry.name)) continue;
    const src = join(from, entry.name);
    const dst = join(to, entry.name);
    if (entry.isDirectory()) copyDir(src, dst, false);
    else copyFileSync(src, dst);
  }
}

function escapeHtml(s) {
  return s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");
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

if (out === site || out.startsWith(site + "\\") || out.startsWith(site + "/")) {
  console.error("The output folder must be outside website/.");
  process.exit(1);
}

// Empty the output folder, but keep `.git`: the output is often a checkout
// of the gh-pages branch.
mkdirSync(out, { recursive: true });
for (const entry of readdirSync(out)) {
  if (entry !== ".git") rmSync(join(out, entry), { recursive: true, force: true });
}
copyDir(site, out);
writeFileSync(join(out, "CNAME"), "frds.io\n");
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
