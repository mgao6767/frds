// What right-clicking a file, folder or tab offers.

import { invoke } from "@tauri-apps/api/core";
import { baseName, errorMessage, extOf, FileRole, Kind, kindOf, setFileRole } from "../api";
import { t } from "../i18n";
import { filePagesFor, localCommand, localTitle, openFilePage } from "../plugins/host";
import { offeredRoles, roleOf, setFolderRole } from "./roles";
import type { MenuItem } from "./ContextMenu";
import { ALONE, type ProjectContext } from "./project";
import { roleLabel, ROLES } from "./fileRoles";

// Types frds hands to the system's program for them (mirrors files::OPENS
// in Rust). Anything else might run code when opened.
const OPENS = new Set(
  "csv tsv tab txt dat parquet feather arrow json dta sav por sas7bdat xpt xlsx xls ods pdf docx doc pptx ppt odt rtf md tex bib log png jpg jpeg gif bmp tif tiff webp eps".split(
    " ",
  ),
);

// What a query can read: what DuckDB reads, and the formats frds loads for it.
const QUERYABLE = new Set(
  "csv tsv parquet pq json jsonl ndjson dta sav zsav sas7bdat xpt xport xlsx xlsm xls xlsb ods feather arrow ipc rds rdata rda".split(" "),
);

async function copy(ctx: ProjectContext, text: string, done: string) {
  try {
    await navigator.clipboard.writeText(text);
    ctx.notify(done);
  } catch (e) {
    ctx.notify(errorMessage(e));
  }
}

function system(ctx: ProjectContext, path: string, isDir: boolean): MenuItem[] {
  const ext = extOf(path);
  const refused = !isDir && !OPENS.has(ext);
  return [
    {
      label: navigator.userAgent.includes("Mac") ? t("files.menu.revealFinder") : navigator.userAgent.includes("Windows") ? t("files.menu.revealExplorer") : t("files.menu.revealFolder"),
      onClick: () => invoke("reveal_in_folder", { path }).catch((e) => ctx.notify(errorMessage(e))),
    },
    ...(isDir
      ? []
      : [
          {
            label: t("files.menu.openDefault"),
            disabled: refused,
            hint: refused ? t("files.menu.openDefaultRefused") : undefined,
            onClick: () => invoke("open_with_default", { path }).catch((e) => ctx.notify(errorMessage(e))),
          },
        ]),
  ];
}

function copies(ctx: ProjectContext, path: string): MenuItem[] {
  return [
    { label: t("files.menu.copyPath"), onClick: () => copy(ctx, path, t("files.menu.pathCopied")) },
    { label: t("files.menu.copyRelativePath"), onClick: () => copy(ctx, ctx.show(path), t("files.menu.relativePathCopied")) },
    { label: t("files.menu.copyName"), onClick: () => copy(ctx, baseName(path), t("files.menu.nameCopied")) },
  ];
}

/** A file or folder in the tree, the folder list or search results. */
export function fileMenu(ctx: ProjectContext, path: string, kind: Kind = kindOf(path)): MenuItem[] {
  if (kind === "dir") {
    return [
      { label: t("files.menu.openAsList"), onClick: () => ctx.openFolder(path) },
      { label: t("files.menu.searchFolder"), onClick: () => ctx.openSearch(`in:"${path.replace(/\\/g, "/")}/" `) },
      // Roles plugins offer, such as a literature folder.
      ...offeredRoles().map((r): MenuItem => {
        const on = roleOf(path) === r.id;
        const name = localTitle(r).toLowerCase();
        return { label: on ? t("files.menu.stopRole", name) : t("files.menu.useRole", name), onClick: () => void setFolderRole(path, on ? null : r.id) };
      }),
      "separator",
      ...system(ctx, path, true),
      "separator",
      ...copies(ctx, path),
    ];
  }
  const name = baseName(path);
  return [
    { label: t("files.menu.open"), onClick: () => ctx.openFile(path) },
    { label: t("files.menu.openSide"), onClick: () => ctx.openFile(path, { side: true }) },
    "separator",
    ...(kind === "data" || kind === "code" || kind === "paper"
      ? [{ label: t("files.menu.showLineage"), onClick: () => ctx.openPage("lineage", path) } as MenuItem]
      : []),
    // The Query tab reads CSV, Parquet and JSON by name; other formats open in their own tab.
    ...(kind === "data" && QUERYABLE.has(extOf(path))
      ? [
          {
            label: t("files.menu.query"),
            onClick: () => ctx.openPage("query", `SELECT *\nFROM '${path.replace(/'/g, "''")}'\nLIMIT 1000;`),
          } as MenuItem,
        ]
      : []),
    ...(kind === "data"
      ? [{ label: t("files.menu.findReaders"), onClick: () => ctx.openSearch(`reads:"${name}"`) } as MenuItem]
      : []),
    ...(kind === "data" && ctx.project.id !== ALONE ? [{ label: t("match.menu"), onClick: () => ctx.openPage("match", path) } as MenuItem] : []),
    ...(kind === "code" ? [{ label: t("files.menu.findWrites"), onClick: () => ctx.openSearch(`writes:"${name}"`) } as MenuItem] : []),
    // Pages plugins add for a file, such as Compare with….
    ...filePagesFor(path).map((f) => ({ label: localCommand(f.page), onClick: () => openFilePage(path, f.plugin, f.page.id) }) as MenuItem),
    ...(ctx.project.id === ALONE ? [] : [roleMenu(ctx, path)]),
    "separator",
    ...system(ctx, path, false),
    "separator",
    ...copies(ctx, path),
  ];
}

/** Role ▸: what the file is for, in place of what frds works out, or back to that. */
function roleMenu(ctx: ProjectContext, path: string): MenuItem {
  const set = (role: FileRole | null) => () => void setFileRole(path, role).catch((e) => ctx.notify(errorMessage(e)));
  return {
    label: t("files.menu.role"),
    items: [...ROLES.map((r): MenuItem => ({ label: roleLabel(r), onClick: set(r) })), "separator", { label: t("files.menu.roleAutomatic"), onClick: set(null) }],
  };
}
