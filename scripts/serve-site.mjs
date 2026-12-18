// Serve the built website (dist-site) on this computer as the host serves it: an address without a suffix
// (/pro, /docs/agents) answers with its page (pro.html, docs/agents.html), a folder with its index.html.
//
//     node scripts/build-site.mjs && node scripts/serve-site.mjs [port]
//
// Listens on 127.0.0.1 only. Nothing is cached, so a rebuilt page shows on the next load.
import { createServer } from "node:http";
import { readFile, stat } from "node:fs/promises";
import { extname, join, normalize, resolve, sep } from "node:path";
import { fileURLToPath } from "node:url";

const root = resolve(fileURLToPath(new URL("../dist-site", import.meta.url)));
const port = Number(process.argv[2]) || 8765;
const TYPES = {
  ".html": "text/html; charset=utf-8", ".css": "text/css; charset=utf-8", ".js": "text/javascript; charset=utf-8",
  ".mjs": "text/javascript; charset=utf-8", ".json": "application/json", ".svg": "image/svg+xml", ".png": "image/png",
  ".webp": "image/webp", ".jpg": "image/jpeg", ".ico": "image/x-icon", ".woff2": "font/woff2", ".xml": "application/xml",
  ".txt": "text/plain; charset=utf-8", ".webmanifest": "application/manifest+json",
};
const isFile = async (p) => (await stat(p).catch(() => null))?.isFile() ?? false;

createServer(async (req, res) => {
  const path = normalize(decodeURIComponent(new URL(req.url, "http://x").pathname)).replace(/^[\\/]+/, "");
  const at = join(root, path);
  // Never outside the site's folder.
  if (at !== root && !at.startsWith(root + sep)) return res.writeHead(403).end();
  let file = null;
  for (const p of [at, `${at}.html`, join(at, "index.html")]) {
    if (await isFile(p)) { file = p; break; }
  }
  if (!file) {
    const missing = join(root, "404.html");
    res.writeHead(404, { "Content-Type": TYPES[".html"] });
    return res.end((await isFile(missing)) ? await readFile(missing) : "Not found");
  }
  res.writeHead(200, { "Content-Type": TYPES[extname(file).toLowerCase()] ?? "application/octet-stream", "Cache-Control": "no-store" });
  res.end(await readFile(file));
}).listen(port, "127.0.0.1", () => console.log(`frds.io preview: http://127.0.0.1:${port}/`));
