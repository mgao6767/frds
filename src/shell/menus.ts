// What right-clicking a file, folder or tab offers.

import { invoke } from "@tauri-apps/api/core";
import { baseName, errorMessage, extOf, Kind, kindOf } from "../api";
import type { MenuItem } from "./ContextMenu";
import type { ProjectContext } from "./project";

// Types frds hands to the system's program for them (mirrors files::OPENS
// in Rust). Anything else might run code when opened.
const OPENS = new Set(
  "csv tsv tab txt dat parquet feather arrow json dta sav por sas7bdat xpt xlsx xls ods pdf docx doc pptx ppt odt rtf md tex bib log png jpg jpeg gif bmp tif tiff webp eps".split(
    " ",
  ),
);

const QUERYABLE = new Set(["csv", "tsv", "parquet", "pq", "json", "jsonl", "ndjson"]);

async function copy(ctx: ProjectContext, text: string, what: string) {
  try {
    await navigator.clipboard.writeText(text);
    ctx.notify(`${what} copied.`);
  } catch (e) {
    ctx.notify(errorMessage(e));
  }
}

function system(ctx: ProjectContext, path: string, isDir: boolean): MenuItem[] {
  const ext = extOf(path);
  const refused = !isDir && !OPENS.has(ext);
  return [
    {
      label: navigator.userAgent.includes("Mac") ? "Reveal in Finder" : "Reveal in File Explorer",
      onClick: () => invoke("reveal_in_folder", { path }).catch((e) => ctx.notify(errorMessage(e))),
    },
    ...(isDir
      ? []
      : [
          {
            label: "Open in default app",
            disabled: refused,
            hint: refused ? "frds only opens data, documents and images in other programs, since other files could run code" : undefined,
            onClick: () => invoke("open_with_default", { path }).catch((e) => ctx.notify(errorMessage(e))),
          },
        ]),
  ];
}

function copies(ctx: ProjectContext, path: string): MenuItem[] {
  return [
    { label: "Copy path", onClick: () => copy(ctx, path, "Path") },
    { label: "Copy relative path", onClick: () => copy(ctx, ctx.show(path), "Relative path") },
    { label: "Copy name", onClick: () => copy(ctx, baseName(path), "Name") },
  ];
}

/** A file or folder in the tree, the folder list or search results. */
export function fileMenu(ctx: ProjectContext, path: string, kind: Kind = kindOf(path)): MenuItem[] {
  if (kind === "dir") {
    return [
      { label: "Open as list", onClick: () => ctx.openFolder(path) },
      { label: "Search in this folder", onClick: () => ctx.openSearch(`in:"${path.replace(/\\/g, "/")}/" `) },
      "separator",
      ...system(ctx, path, true),
      "separator",
      ...copies(ctx, path),
    ];
  }
  const name = baseName(path);
  return [
    { label: "Open", onClick: () => ctx.openFile(path) },
    { label: "Open to the side", onClick: () => ctx.openFile(path, { side: true }) },
    "separator",
    ...(kind === "data" || kind === "code" || kind === "paper"
      ? [{ label: "Show in lineage", onClick: () => ctx.openPage("lineage", path) } as MenuItem]
      : []),
    // The Query tab reads CSV, Parquet and JSON by name; other formats open in their own tab.
    ...(kind === "data" && QUERYABLE.has(extOf(path))
      ? [
          {
            label: "Query this file",
            onClick: () => ctx.openPage("query", `SELECT *\nFROM '${path.replace(/'/g, "''")}'\nLIMIT 1000;`),
          } as MenuItem,
        ]
      : []),
    ...(kind === "data"
      ? [{ label: "Find scripts that read it", onClick: () => ctx.openSearch(`reads:"${name}"`) } as MenuItem]
      : []),
    ...(kind === "code" ? [{ label: "Find what it writes", onClick: () => ctx.openSearch(`writes:"${name}"`) } as MenuItem] : []),
    "separator",
    ...system(ctx, path, false),
    "separator",
    ...copies(ctx, path),
  ];
}
