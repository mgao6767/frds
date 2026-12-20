// File and folder icons, from Material Icon Theme (MIT licence, see
// assets/icons/LICENSE-material-icon-theme.txt).

import { t } from "./i18n";

const urls = import.meta.glob("./assets/icons/*.svg", { eager: true, query: "?url", import: "default" }) as Record<string, string>;
const icon = (name: string) => urls[`./assets/icons/${name}.svg`] ?? urls["./assets/icons/file.svg"];

const BY_EXT: Record<string, string> = {
  csv: "table", tsv: "table", tab: "table", xlsx: "table", xlsm: "table", xls: "table", xlsb: "table", ods: "table",
  dta: "table", sav: "table", zsav: "table",
  // R's own data, in R's blue: not a spreadsheet, nor an R script.
  rds: "rdata", rdata: "rdata", rda: "rdata",
  parquet: "database", pq: "database", feather: "database", arrow: "database", arrows: "database", ipc: "database", sql: "database",
  sqlite: "database", db: "database", duckdb: "database",
  sas7bdat: "sas", xpt: "sas", xport: "sas", sas: "sas",
  py: "python", r: "r", rmd: "r", qmd: "markdown", jl: "julia", ipynb: "jupyter", m: "matlab",
  do: "console", ado: "console", sh: "console", bash: "console", ps1: "powershell",
  tex: "tex", bib: "bibliography", pdf: "pdf", md: "markdown", json: "json", jsonl: "json", ndjson: "json",
  txt: "document", log: "log", smcl: "log", html: "html", htm: "html", xml: "xml", yaml: "yaml", yml: "yaml",
  toml: "toml", ini: "settings", cfg: "settings", zip: "zip", gz: "zip", "7z": "zip", tar: "zip",
  doc: "word", docx: "word", ppt: "powerpoint", pptx: "powerpoint",
  png: "image", jpg: "image", jpeg: "image", gif: "image", bmp: "image", webp: "image", tif: "image", tiff: "image",
  svg: "svg", eps: "image", mp4: "video", mov: "video", mp3: "audio", wav: "audio",
};

const FOLDERS: [RegExp, string][] = [
  [/^(raw|data|clean|cleaned|derived|input|inputs|intermediate|processed|db|database)$/i, "folder-database"],
  [/^(code|src|source|scripts|programs|dofiles|do|analysis|notebooks)$/i, "folder-src"],
  [/^(paper|papers|docs|doc|notes|drafts|writing|manuscript|literature)$/i, "folder-docs"],
  [/^(figures|figs|fig|images|img|plots|graphs|charts)$/i, "folder-images"],
  [/^(out|output|outputs|results|tables|dist|build|exports?)$/i, "folder-dist"],
  [/^(tests?|checks)$/i, "folder-test"],
  [/^(config|settings|conf)$/i, "folder-config"],
  [/^(archive|old|backup|deprecated)$/i, "folder-archive"],
  [/^(tmp|temp|scratch)$/i, "folder-temp"],
  [/^\.git$/i, "folder-git"],
];

export function iconFor(name: string, isDir: boolean, open = false): string {
  if (isDir) {
    const match = FOLDERS.find(([re]) => re.test(name));
    const base = match ? match[1] : "folder";
    return icon(open ? `${base}-open` : base);
  }
  if (/^readme(\.|$)/i.test(name)) return icon("readme");
  const dot = name.lastIndexOf(".");
  const ext = dot > 0 ? name.slice(dot + 1).toLowerCase() : "";
  return icon(BY_EXT[ext] ?? "file");
}

export function FileIcon({ name, dir = false, open = false, cloud = false }: { name: string; dir?: boolean; open?: boolean; cloud?: boolean }) {
  return (
    <span className="file-icon">
      <img src={iconFor(name, dir, open)} alt="" draggable={false} />
      {cloud && (
        <span className="cloud-badge" title={t("app.cloudOnly")}>
          ☁
        </span>
      )}
    </span>
  );
}
