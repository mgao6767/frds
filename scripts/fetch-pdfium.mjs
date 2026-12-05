// Fetch PDFium, the PDF engine frds Pro's Literature reads papers with, into
// src-tauri/pdfium/ (git-ignored), which the app bundles as a resource.
//
//   node scripts/fetch-pdfium.mjs            this computer's platform
//   node scripts/fetch-pdfium.mjs mac-arm64  another one
//
// Builds come from https://github.com/bblanchon/pdfium-binaries (BSD-3 and
// Apache 2.0), pinned to one release and checked against their SHA-256.
// Nothing is fetched when the right library is already there.

import { createHash } from "node:crypto";
import { execFileSync } from "node:child_process";
import { existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync, copyFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";

const RELEASE = "chromium/8193";
const ASSETS = {
  "win-x64": ["7af887b8d1644395b5b2f536c67e58c8901e6cd5d3ae78b6d1aa94e6cb92017f", "bin/pdfium.dll", "pdfium.dll"],
  "win-arm64": ["dc7a249524db527c22bf31158e9ff02374396ed2da6783d85dae7073e92d198e", "bin/pdfium.dll", "pdfium.dll"],
  "mac-x64": ["01d8ffa1fb48a26ce0a397a10f2e2190be2dafeac66342521e57c9752a4e7cf0", "lib/libpdfium.dylib", "libpdfium.dylib"],
  "mac-arm64": ["c300f2e27aa33b08d68ca0170491a0d99197eea932f63b817d57745d0ab22ca0", "lib/libpdfium.dylib", "libpdfium.dylib"],
  "linux-x64": ["36c4e0662cd8189e43a67632dc39ed895ff80d68d51213058f17cc2d186845d3", "lib/libpdfium.so", "libpdfium.so"],
  "linux-arm64": ["b1277515589da87eff56325f56cbd2cf1c7e5a0cf9ab5ef82af46f3690d36792", "lib/libpdfium.so", "libpdfium.so"],
};

const os = { win32: "win", darwin: "mac", linux: "linux" }[process.platform];
const platform = process.argv[2] ?? `${os}-${process.arch === "arm64" ? "arm64" : "x64"}`;
const asset = ASSETS[platform];
if (!asset) {
  console.error(`no PDFium build for ${platform}; one of: ${Object.keys(ASSETS).join(", ")}`);
  process.exit(1);
}
const [sha, inside, name] = asset;
const out = resolve(import.meta.dirname, "..", "src-tauri", "pdfium");
const stamp = join(out, "RELEASE");
if (existsSync(join(out, name)) && existsSync(stamp) && readFileSync(stamp, "utf8").trim() === `${RELEASE} ${platform}`) {
  console.log(`PDFium ${RELEASE} for ${platform} is in place`);
  process.exit(0);
}

const url = `https://github.com/bblanchon/pdfium-binaries/releases/download/${encodeURIComponent(RELEASE)}/pdfium-${platform}.tgz`;
const res = await fetch(url);
if (!res.ok) throw new Error(`${url}: ${res.status}`);
const bytes = Buffer.from(await res.arrayBuffer());
const got = createHash("sha256").update(bytes).digest("hex");
if (got !== sha) throw new Error(`PDFium ${platform}: SHA-256 ${got}, expected ${sha}`);

const work = mkdtempSync(join(tmpdir(), "frds-pdfium-"));
try {
  const tgz = join(work, "pdfium.tgz");
  writeFileSync(tgz, bytes);
  // Relative paths from inside the folder: GNU tar reads "C:\..." as a remote host.
  execFileSync("tar", ["xzf", "pdfium.tgz", inside], { cwd: work });
  rmSync(out, { recursive: true, force: true });
  mkdirSync(out, { recursive: true });
  copyFileSync(join(work, inside), join(out, name));
  writeFileSync(stamp, `${RELEASE} ${platform}\n`);
  console.log(`PDFium ${RELEASE} for ${platform} → src-tauri/pdfium/${name}`);
} finally {
  rmSync(work, { recursive: true, force: true });
}
