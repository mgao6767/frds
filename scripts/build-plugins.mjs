// Build the plugins shipped with frds.
//
// Each folder in plugins/ (and in pro/plugins/, the frds Pro plugins, which
// load only with a licence) has a manifest.json and an index.ts (or
// src/index.ts). The module is bundled with its dependencies into one ES
// module; each file listed in the manifest's "workers" is bundled into a
// classic script of the same name, for a Web Worker; and the files listed in
// the manifest's "assets" are copied next to it: [from, to], or
// [from, to, ".ext"] to copy only a folder's files with that extension. The result goes to
// src-tauri/plugins/<id>/, which the app bundles as a resource.

import { build } from "vite";
import { cpSync, existsSync, mkdirSync, readdirSync, readFileSync, rmSync, statSync, writeFileSync } from "node:fs";
import { basename, join, resolve } from "node:path";

const root = resolve(import.meta.dirname, "..");
const sources = join(root, "plugins");
const out = join(root, "src-tauri", "plugins");
// Plugins held back for now: their source stays, and they are not built into frds.
// Blueprint: see OFFERED in src-tauri/src/blueprint.rs, which goes with this.
const held = new Set(["frds.pro.blueprint"]);

rmSync(out, { recursive: true, force: true });
mkdirSync(out, { recursive: true });

const folders = [sources, join(root, "pro", "plugins")]
  .filter((s) => existsSync(s))
  .flatMap((s) => readdirSync(s).map((name) => join(s, name)));

for (const dir of folders) {
  const manifestPath = join(dir, "manifest.json");
  if (!existsSync(manifestPath)) continue;
  const manifest = JSON.parse(readFileSync(manifestPath, "utf8"));
  if (held.has(manifest.id)) {
    console.log(`held back, not built: ${manifest.id}`);
    continue;
  }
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
      lib: { entry: existsSync(join(dir, "index.ts")) ? join(dir, "index.ts") : join(dir, "src", "index.ts"), formats: ["es"], fileName: () => "index.js" },
      rollupOptions: { output: { inlineDynamicImports: true } },
    },
  });

  for (const worker of manifest.workers ?? []) {
    await build({
      configFile: false,
      logLevel: "warn",
      root: dir,
      build: {
        outDir: dest,
        emptyOutDir: false,
        minify: true,
        target: "es2022",
        lib: { entry: join(dir, worker), formats: ["iife"], name: "worker", fileName: () => basename(worker).replace(/\.ts$/, ".js") },
      },
    });
  }

  for (const [from, to, ext] of manifest.assets ?? []) {
    const src = join(root, from);
    // Folders are always entered (on Windows Node names them with a long-path prefix).
    const only = ext ? (p) => statSync(p).isDirectory() || p.endsWith(ext) : undefined;
    cpSync(src, join(dest, to), { recursive: true, filter: only });
  }
  const { assets: _assets, workers: _workers, ...shipped } = manifest;
  writeFileSync(join(dest, "manifest.json"), JSON.stringify(shipped, null, 2) + "\n");
  console.log(`built plugin ${manifest.id} ${manifest.version}`);
}
