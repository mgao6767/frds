// Adds today's download counts of frds's releases to the CSV files in a folder.
// GitHub keeps only a running total for each file, so the trend is kept here.
//
//   node scripts/download-counts.mjs <folder>
//
// totals.csv: a row a day, the installers downloaded so far by system.
// files.csv: a row for a file on the days its count changed.
// Run daily by .github/workflows/downloads.yml. A second run on a day replaces that day's rows.

import { existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";

const REPO = "mgao6767/frds";
const SYSTEMS = { windows: /(-setup\.exe|\.msi)$/, macos: /\.dmg$/, linux: /\.(AppImage|deb|rpm)$/ };

const folder = process.argv[2];
if (!folder) {
  console.error("usage: node scripts/download-counts.mjs <folder>");
  process.exit(2);
}

async function releases() {
  const token = process.env.GITHUB_TOKEN;
  const all = [];
  for (let page = 1; ; page++) {
    const r = await fetch(`https://api.github.com/repos/${REPO}/releases?per_page=100&page=${page}`, {
      headers: { accept: "application/vnd.github+json", ...(token ? { authorization: `Bearer ${token}` } : {}) },
    });
    if (!r.ok) throw new Error(`GitHub answered ${r.status}`);
    const some = await r.json();
    all.push(...some.filter((x) => !x.draft));
    if (some.length < 100) return all;
  }
}

/** The rows kept in a file, without its heading or today's. */
function kept(file, today) {
  if (!existsSync(file)) return [];
  return readFileSync(file, "utf8").split(/\r?\n/).slice(1).filter((l) => l && !l.startsWith(`${today},`));
}

const today = new Date().toISOString().slice(0, 10);
const files = (await releases()).flatMap((r) => r.assets.map((a) => ({ version: r.tag_name, name: a.name, count: a.download_count })));
if (!files.length) throw new Error("GitHub listed no files: nothing is written");
mkdirSync(folder, { recursive: true });

const totalsFile = join(folder, "totals.csv");
const sums = Object.values(SYSTEMS).map((of) => files.filter((f) => of.test(f.name)).reduce((n, f) => n + f.count, 0));
const total = sums.reduce((a, b) => a + b, 0);
writeFileSync(totalsFile, [`date,${Object.keys(SYSTEMS).join(",")},total`, ...kept(totalsFile, today), [today, ...sums, total].join(",")].join("\n") + "\n");

const filesFile = join(folder, "files.csv");
const before = kept(filesFile, today);
const last = new Map();
for (const row of before) {
  const [, version, name, count] = row.split(",");
  last.set(`${version},${name}`, Number(count));
}
const changed = files.filter((f) => last.get(`${f.version},${f.name}`) !== f.count).map((f) => [today, f.version, f.name, f.count].join(","));
writeFileSync(filesFile, ["date,version,file,downloads", ...before, ...changed].join("\n") + "\n");

console.log(`${today}: ${total} installers downloaded so far, ${changed.length} files changed`);
