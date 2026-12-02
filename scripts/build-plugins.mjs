// Build the plugins shipped with frds.
//
// Each folder in plugins/ has a manifest.json and an index.ts. The module is
// bundled with its dependencies into one ES module, and the files listed in
// the manifest's "assets" are copied next to it: [from, to], or
// [from, to, ".ext"] to copy only a folder's files with that extension. The result goes to
// src-tauri/plugins/<id>/, which the app bundles as a resource.

import { build } from "vite";
import { cpSync, existsSync, mkdirSync, readdirSync, readFileSync, rmSync, statSync, writeFileSync } from "node:fs";
import { join, resolve } from "node:path";

const root = resolve(import.meta.dirname, "..");
const sources = join(root, "plugins");
const out = join(root, "src-tauri", "plugins");

rmSync(out, { recursive: true, force: true });
mkdirSync(out, { recursive: true });

for (const name of readdirSync(sources)) {
  const dir = join(sources, name);
  const manifestPath = join(dir, "manifest.json");
  if (!existsSync(manifestPath)) continue;
  const manifest = JSON.parse(readFileSync(manifestPath, "utf8"));
  const dest = join(out, manifest.id);

  await build({
    configFile: false,
    logLevel: "warn",
    root: dir,
    build: {
      outDir: dest,
      emptyOutDir: true,
      minify: true,
      target: "es2022",
      lib: { entry: join(dir, "index.ts"), formats: ["es"], fileName: () => "index.js" },
      rollupOptions: { output: { inlineDynamicImports: true } },
    },
  });

  for (const [from, to, ext] of manifest.assets ?? []) {
    const src = join(root, from);
    // Folders are always entered (on Windows Node names them with a long-path prefix).
    const only = ext ? (p) => statSync(p).isDirectory() || p.endsWith(ext) : undefined;
    cpSync(src, join(dest, to), { recursive: true, filter: only });
  }
  const { assets: _assets, ...shipped } = manifest;
  writeFileSync(join(dest, "manifest.json"), JSON.stringify(shipped, null, 2) + "\n");
  console.log(`built plugin ${manifest.id} ${manifest.version}`);
}
