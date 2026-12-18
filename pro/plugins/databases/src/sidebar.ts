// The Sidebar: the connection (which one, whether it is connected, Connect and Disconnect), a filter
// over the list of tables kept on this computer, and that list as a tree: schemas the user may read,
// their tables, each table's columns. The list is read from the kept copy, so it can be browsed
// without connecting; the server is reached only on Connect or Refresh, never at mount or restore.
// The filter narrows the same tree: the schemas with something found, open, the tables found in them
// (by name first), and under each the columns found in it.

import type { PageContext } from "../../../../src/plugins/types.ts";
import { BROWSER_STYLES } from "./browserStyles.ts";
import { browserWords } from "./browserWords.ts";
import { esc, message, quoted, roughly, type Session } from "./session.ts";
import type { Column, Found, Hit, Listed, Schema, Summary, Table } from "./types.ts";

export interface SidebarOptions {
  ctx: PageContext;
  session: Session;
  /** The table picked, marked in the tree. */
  selected: { schema?: string; table?: string };
  /** A table picked (a click). */
  onPick(schema: string, table: string): void;
  /** A table's rows asked for (a double click, or its Preview). */
  onPreview(schema: string, table: string): void;
  /** A name to put in the query (a column, or a table's qualified name). */
  onInsert(text: string): void;
}

export interface SidebarHandle {
  /** Another table picked from outside (a restored tab). */
  select(selected: { schema?: string; table?: string }): void;
  /** Table and column names, for the editor to offer. */
  names(): string[];
  dispose(): void;
}

/** Tables drawn at once in a schema; more on asking. */
const PAGE = 300;
/** The most a search gives of each, when all are asked for (as Rust caps it). */
const MOST_FOUND = 2000;

/** What a row of the tree stands for; a schema or table says whether it was drawn open. */
type Entry =
  | { kind: "schema"; key: string; schema: string; open: boolean }
  | { kind: "table"; key: string; schema: string; table: string; readable: boolean; open: boolean }
  | { kind: "column"; key: string; schema: string; table: string; column: string }
  | { kind: "more"; key: string; schema: string }
  | { kind: "toggle"; key: string }
  | { kind: "all"; key: string; limit: number };

/** A table the filter found, by its name or by columns of it (those found kept with it). */
interface FoundTable {
  schema: string;
  table: string;
  readable: boolean;
  comment: string | null;
  named: boolean;
  columns: Hit[];
}

const schemaKey = (schema: string) => JSON.stringify(["s", schema]);
const tableKey = (schema: string, table: string) => JSON.stringify(["t", schema, table]);
const columnKey = (schema: string, table: string, column: string) => JSON.stringify(["c", schema, table, column]);

export function mountSidebar(element: HTMLElement, o: SidebarOptions): SidebarHandle {
  const { ctx, session } = o;
  const w = browserWords(ctx.locale);
  const pro = ctx.pro!;

  const root = document.createElement("div");
  root.className = "dbs-sidebar";
  root.innerHTML = `<style>${BROWSER_STYLES}</style>
    <div class="dbs-sb-head">
      <div class="dbs-sb-line">
        <select class="dbs-sb-server" aria-label="${esc(w.connection)}" title="${esc(w.connection)}"></select>
        <button class="dbs-sb-icon dbs-sb-do-refresh" title="${esc(w.refresh)}" aria-label="${esc(w.refresh)}"><i class="dbs-sb-ico dbs-sb-refresh"></i></button>
        <button class="dbs-sb-icon dbs-sb-do-settings" title="${esc(w.connections)}" aria-label="${esc(w.connections)}"><i class="ico ico-gear"></i></button>
      </div>
      <div class="dbs-sb-status">
        <span class="dbs-sb-dot"></span>
        <span class="dbs-sb-says"><span class="dbs-sb-state" aria-live="polite"></span><span class="dbs-sb-age"></span></span>
        <button class="dbs-sb-connect">${esc(w.connect)}</button>
        <button class="dbs-sb-disconnect">${esc(w.disconnect)}</button>
        <button class="link dbs-sb-stop">${esc(w.stop)}</button>
      </div>
      <div class="dbs-sb-hint">${esc(w.approve)}</div>
      <div class="dbs-sb-nopass">${esc(w.noPassword)} <button class="link dbs-sb-add-password">${esc(w.addPassword)}</button></div>
      <div class="dbs-sb-error" role="alert"></div>
    </div>
    <div class="dbs-sb-filter"><input type="search" spellcheck="false" placeholder="${esc(w.filter)}" aria-label="${esc(w.filter)}" title="${esc(w.filterTip)}"></div>
    <div class="dbs-sb-tree" role="tree" aria-label="${esc(w.tree)}"></div>`;
  element.appendChild(root);
  const $ = <T extends HTMLElement>(s: string) => root.querySelector(s) as T;
  const select = $<HTMLSelectElement>(".dbs-sb-server");
  const filter = $<HTMLInputElement>(".dbs-sb-filter input");
  const tree = $<HTMLDivElement>(".dbs-sb-tree");

  let live = true;
  let servers: Listed[] = [];
  /** The server's schemas, from the list kept here; null before they are read (or when never listed). */
  let schemas: Schema[] | null = null;
  let schemasLoad: Promise<void> | null = null;
  const tablesBy = new Map<string, Table[]>();
  const columnsBy = new Map<string, Column[]>();
  /** Tables and columns being read from the list kept here, by schema or table. */
  const loading = new Map<string, Promise<void>>();
  const openSchemas = new Set<string>();
  const openTables = new Set<string>();
  /** Tables drawn in each open schema, when more than PAGE. */
  const shownBy = new Map<string, number>();
  let showLocked = false;
  let selected: { schema?: string; table?: string } = { ...o.selected };
  let cursor: string | null = null;
  let entries: Entry[] = [];
  let found: Found | null = null;
  let foundLimit: number | undefined;
  /** Schemas and tables of the filtered tree opened or closed by hand, against how they are drawn at first. */
  const flipped = new Set<string>();
  /** A table picked in the filtered tree: shown in its place in the whole tree when the filter is cleared. */
  let pickedInFilter = false;
  let searchSeq = 0;
  let searchTimer = 0;
  /** Changes when the server does, so a late answer for the last one is let go. */
  let gen = 0;
  /** Changes when the list is read again, so late tables and columns of the last one are let go. */
  let listGen = 0;
  /** The last error this part said; shown while it is the session's. */
  let mine: string | null = null;
  /** Stop asked for: what comes back stopped is no error. */
  let stopping = false;

  const current = (): Listed | null => servers.find((s) => s.server.id === session.server) ?? null;
  const listed = () => current()?.summary.readAt != null;

  const setError = (m: string | null) => {
    mine = m;
    session.set({ error: m });
  };

  // ---- The connection's part: drawn from the session, whoever changed it.

  const drawHead = () => {
    const c = current();
    const state = session.state;
    const busy = session.busy;
    const mineBusy = busy === "connecting" || busy === "reading";
    if (session.server && select.value !== session.server) select.value = session.server;
    select.disabled = !!busy;
    const dot = $(".dbs-sb-dot");
    dot.className = `dbs-sb-dot ${state}`;
    $(".dbs-sb-state").textContent =
      busy === "reading"
        ? w.listing
        : state === "connecting"
          ? listed()
            ? w.connecting
            : w.connectingAndListing
          : state === "connected"
            ? w.connected
            : w.notConnected;
    const connectButton = $<HTMLButtonElement>(".dbs-sb-connect");
    connectButton.hidden = state !== "disconnected" || mineBusy;
    connectButton.disabled = !c || !!busy;
    $(".dbs-sb-disconnect").hidden = state !== "connected" || mineBusy;
    const stopButton = $<HTMLButtonElement>(".dbs-sb-stop");
    if (stopButton.hidden !== !mineBusy) stopButton.disabled = false;
    stopButton.hidden = !mineBusy;
    // Always there, so the switcher and Connections never move: usable once connected.
    const refresh = $<HTMLButtonElement>(".dbs-sb-do-refresh");
    refresh.disabled = state !== "connected" || !!busy;
    refresh.title = state === "connected" ? w.refresh : w.refreshOff;
    const age = $(".dbs-sb-age");
    const s = c?.summary;
    // When the tables were listed is said on hovering, with how many, so the state stays on one line beside
    // its button; a list never made is said in the line, as the tree is then empty.
    const when = !c || mineBusy || state === "connecting" ? "" : s?.readAt != null ? w.listedAgo(Math.max(0, Date.now() / 1000 - s.readAt)) : w.notListed;
    age.textContent = s?.readAt != null ? "" : when;
    $(".dbs-sb-says").title = s?.readAt != null ? `${when.replace(/^\s*·\s*/, "")}\n${w.summary(s.schemas, s.tables, s.columns)}` : "";
    $(".dbs-sb-hint").hidden = state !== "connecting";
    $(".dbs-sb-nopass").hidden = !c || c.signed || state !== "disconnected" || !!busy;
    const error = $(".dbs-sb-error");
    const shown = session.error != null && session.error === mine ? mine : null;
    error.hidden = !shown;
    error.textContent = shown ?? "";
    filter.disabled = !listed();
  };

  const setSummary = (s: Summary) => {
    const c = current();
    if (c) c.summary = s;
    drawHead();
  };

  const connect = async () => {
    const id = session.server;
    if (!id || session.busy) return;
    const g = gen;
    const never = !listed();
    stopping = false;
    mine = null;
    session.set({ state: "connecting", busy: "connecting", error: null });
    // The session is settled though this Sidebar has gone (drawn again for a changed connection):
    // the tab's next Sidebar draws from it.
    try {
      const s = await pro.invoke<Summary>("pro_db_connect", { token: session.token, id });
      if (g !== gen) return;
      if (live) setSummary(s);
      session.set({ state: "connected", busy: null });
      if (live && never) await loadSchemas();
    } catch (e) {
      if (g !== gen) return;
      // Stopped or failed part way: whatever connection was made goes too, so the state says true.
      void pro.invoke("pro_db_disconnect", { token: session.token }).catch(() => {});
      mine = stopping ? null : message(e);
      session.set({ state: "disconnected", busy: null, error: mine });
    }
  };

  const refresh = async () => {
    const id = session.server;
    if (!id || session.busy) return;
    const g = gen;
    stopping = false;
    mine = null;
    session.set({ busy: "reading", error: null });
    try {
      const s = await pro.invoke<Summary>("pro_db_refresh", { token: session.token, id });
      if (g !== gen) return;
      if (live) setSummary(s);
      session.set({ state: "connected", busy: null });
      if (live) await loadSchemas();
    } catch (e) {
      if (g !== gen) return;
      mine = stopping ? null : message(e);
      session.set({ busy: null, error: mine });
    }
  };

  const disconnect = async () => {
    stopping = true;
    await pro.invoke("pro_db_disconnect", { token: session.token }).catch(() => {});
    if (!live) return;
    session.set(session.error != null && session.error === mine ? { state: "disconnected", error: null } : { state: "disconnected" });
    mine = null;
  };

  const stop = () => {
    stopping = true;
    // Held until the server answers: a sign-in waiting on a phone ends only when it does.
    $<HTMLButtonElement>(".dbs-sb-stop").disabled = true;
    session.stop();
  };

  // Another connection: the last one's connection closed, its tree gone, this one's read from the
  // list kept here (never from the server).
  const switchTo = (id: string) => {
    if (session.state !== "disconnected") void pro.invoke("pro_db_disconnect", { token: session.token }).catch(() => {});
    gen++;
    clearList();
    openSchemas.clear();
    openTables.clear();
    selected = {};
    cursor = null;
    filter.value = "";
    found = null;
    flipped.clear();
    pickedInFilter = false;
    mine = null;
    session.set({ server: id, state: "disconnected", busy: null, error: null });
    if (listed()) void loadSchemas();
    else drawTree();
  };

  // ---- The list: schemas, then each open schema's tables, then each open table's columns, read
  // from the list kept here as they are opened.

  const clearList = () => {
    listGen++;
    schemas = null;
    schemasLoad = null;
    tablesBy.clear();
    columnsBy.clear();
    loading.clear();
    shownBy.clear();
  };

  const loadSchemas = (): Promise<void> => {
    const id = session.server;
    if (!id) return Promise.resolve();
    clearList();
    const lg = listGen;
    drawTree();
    schemasLoad = (async () => {
      try {
        const list = await pro.invoke<Schema[]>("pro_db_schemas", { id });
        if (!live || lg !== listGen) return;
        schemas = list;
        // The filter's results, from the list now kept.
        if (filter.value.trim()) void search();
      } catch (e) {
        if (!live || lg !== listGen) return;
        schemas = [];
        setError(message(e));
      }
      drawTree();
    })();
    return schemasLoad;
  };

  const loadTables = (schema: string): Promise<void> => {
    const id = session.server;
    const k = JSON.stringify(["T", schema]);
    if (!id || tablesBy.has(schema)) return Promise.resolve();
    const going = loading.get(k);
    if (going) return going;
    const lg = listGen;
    const p = pro
      .invoke<Table[]>("pro_db_tables", { id, schema })
      .then((t) => {
        if (!live || lg !== listGen) return;
        tablesBy.set(schema, t);
      })
      .catch((e) => {
        if (!live || lg !== listGen) return;
        tablesBy.set(schema, []);
        setError(message(e));
      })
      .finally(() => {
        if (!live || lg !== listGen) return;
        loading.delete(k);
        drawTree();
      });
    loading.set(k, p);
    return p;
  };

  const loadColumns = (schema: string, table: string): Promise<void> => {
    const id = session.server;
    const k = tableKey(schema, table);
    if (!id || columnsBy.has(k)) return Promise.resolve();
    const going = loading.get(k);
    if (going) return going;
    const lg = listGen;
    const p = pro
      .invoke<[Table | null, Column[]]>("pro_db_columns", { id, schema, table })
      .then(([, cols]) => {
        if (!live || lg !== listGen) return;
        columnsBy.set(k, cols);
      })
      .catch((e) => {
        if (!live || lg !== listGen) return;
        columnsBy.set(k, []);
        setError(message(e));
      })
      .finally(() => {
        if (!live || lg !== listGen) return;
        loading.delete(k);
        drawTree();
      });
    loading.set(k, p);
    return p;
  };

  // ---- Drawing the tree. Every row: a caret's slot, a 16px icon's slot, the name (so every name
  // starts on one edge for its depth), a muted count or type, then a last slot on the right edge.

  const row = (e: Entry | null, depth: number, cls: string, inner: string, attrs = "") => {
    const i = e ? entries.push(e) - 1 : -1;
    const role = e ? ` role="treeitem" tabindex="-1" data-i="${i}"` : "";
    return `<div class="dbs-sb-row ${cls}"${role} style="--depth:${depth}"${attrs}>${inner}</div>`;
  };
  const note = (text: string) => `<div class="dbs-sb-note">${esc(text)}</div>`;
  /** A caret, or (null) its room. */
  const caret = (open: boolean | null) => `<span class="dbs-sb-caret" aria-hidden="true">${open == null ? "" : open ? "▾" : "▸"}</span>`;
  /** The icon before a name: what it is, or a lock when it may not be read. */
  const kind = (what: "schema" | "table" | "view" | "column" | "lock" | null, title = "") => {
    const i =
      what === "schema"
        ? `<i class="ico ico-database"></i>`
        : what === "lock"
          ? `<i class="dbs-sb-ico dbs-sb-lock"></i>`
          : what
            ? `<i class="dbs-sb-ico dbs-sb-${what}-ico"></i>`
            : "";
    return `<span class="dbs-sb-kind"${title ? ` title="${esc(title)}"` : ""} aria-hidden="true">${i}</span>`;
  };
  const name = (html: string, cls = "") => `<span class="dbs-sb-name${cls ? ` ${cls}` : ""}">${html}</span>`;
  const empty = `<span class="dbs-sb-slot"></span>`;
  const previewButton = `<span class="dbs-sb-slot"><button class="dbs-sb-icon dbs-sb-preview" tabindex="-1" title="${esc(w.preview)}" aria-label="${esc(w.preview)}"><i class="dbs-sb-ico dbs-sb-eye"></i></button></span>`;
  /** A line said in the tree, on the label edge, that does nothing. */
  const said = (depth: number, text: string) => row(null, depth, "dbs-sb-said", `${caret(null)}${kind(null)}${name(esc(text))}`);

  /** The filter's words, as the search matches them (any case). */
  const filterWords = () => filter.value.trim().toLowerCase().split(/\s+/).filter(Boolean);
  /** A name with what the filter matched in it marked. */
  const marked = (text: string, words: string[]): string => {
    const low = text.toLowerCase();
    if (!words.length || low.length !== text.length) return esc(text);
    const on: boolean[] = new Array(text.length).fill(false);
    for (const word of words) {
      for (let i = low.indexOf(word); i >= 0; i = low.indexOf(word, i + 1)) on.fill(true, i, i + word.length);
    }
    let out = "";
    for (let i = 0; i < text.length; ) {
      let j = i;
      while (j < text.length && on[j] === on[i]) j++;
      const part = esc(text.slice(i, j));
      out += on[i] ? `<span class="dbs-sb-hl">${part}</span>` : part;
      i = j;
    }
    return out;
  };

  /** What a table's row says on hovering: its description, its size, what a click does. */
  const tableTitle = (comment: string | null, readable: boolean, t: Table | undefined) =>
    [
      comment,
      t?.kind === "view" ? w.view : t?.rows != null ? w.aboutRows(roughly(t.rows)) : null,
      readable ? w.tableTip : w.lockedTable,
    ]
      .filter(Boolean)
      .join("\n");
  const knownTable = (schema: string, table: string) => tablesBy.get(schema)?.find((t) => t.name === table);

  const filtering = () => !!filter.value.trim();

  const treeHtml = (): string => {
    if (!current()) return "";
    if (!listed()) return note(session.state === "connected" ? w.connectedNeverListed : w.neverListed);
    if (!schemas) return note(w.loading);
    if (filtering()) return foundHtml();
    if (!schemas.length) return note(w.noTables);
    let html = "";
    const shown = showLocked ? schemas : schemas.filter((s) => s.readable > 0);
    if (!shown.length) html += note(w.nothingReadable);
    for (const s of shown) {
      const open = openSchemas.has(s.name);
      const locked = s.readable === 0;
      html += row(
        { kind: "schema", key: schemaKey(s.name), schema: s.name, open },
        0,
        `dbs-sb-schema${locked ? " dbs-sb-locked" : ""}`,
        `${caret(open)}${locked ? kind("lock", w.lockedSchema) : kind("schema")}${name(esc(s.name))}<span class="dbs-sb-count" title="${esc(locked ? w.lockedSchema : w.readableOf(s.readable, s.tables))}">${(showLocked ? s.tables : s.readable).toLocaleString()}</span>${empty}`,
        ` aria-expanded="${open}"`,
      );
      if (!open) continue;
      const tables = tablesBy.get(s.name);
      if (!tables) {
        void loadTables(s.name);
        html += said(1, w.loading);
        continue;
      }
      const visible = showLocked ? tables : tables.filter((t) => t.readable);
      const limit = shownBy.get(s.name) ?? PAGE;
      for (const t of visible.slice(0, limit)) html += tableHtml(t);
      if (visible.length > limit) {
        html += row(
          { kind: "more", key: JSON.stringify(["m", s.name]), schema: s.name },
          1,
          "dbs-sb-action",
          `${caret(null)}${kind(null)}${name(esc(w.more(Math.min(PAGE, visible.length - limit))))}`,
        );
      }
    }
    const lockedSchemas = schemas.filter((s) => s.readable === 0).length;
    const lockedTables = schemas.filter((s) => s.readable > 0).reduce((n, s) => n + s.tables - s.readable, 0);
    if (lockedSchemas || lockedTables) {
      const label = lockedSchemas
        ? (showLocked ? w.hideLockedSchemas : w.showLockedSchemas)(lockedSchemas)
        : (showLocked ? w.hideLockedTables : w.showLockedTables)(lockedTables);
      html += row(
        { kind: "toggle", key: "toggle" },
        0,
        "dbs-sb-action dbs-sb-toggle",
        `${caret(null)}${kind("lock")}${name(esc(label))}`,
        lockedSchemas && lockedTables ? ` title="${esc(w.lockedTablesToo)}"` : "",
      );
    }
    return html;
  };

  /** A table's row and, when open, its columns (those given, or all of them read from the list). */
  const tableRow = (
    schema: string,
    table: string,
    readable: boolean,
    comment: string | null,
    open: boolean,
    words: string[],
    given?: Hit[],
  ): string => {
    const k = tableKey(schema, table);
    const t = knownTable(schema, table);
    const on = selected.schema === schema && selected.table === table;
    let html = row(
      { kind: "table", key: k, schema, table, readable, open },
      1,
      `dbs-sb-table${readable ? "" : " dbs-sb-locked"}${on ? " selected" : ""}`,
      `${caret(open)}${readable ? kind(t?.kind === "view" ? "view" : "table") : kind("lock", w.lockedTable)}${name(marked(table, words))}${readable ? previewButton : empty}`,
      ` aria-expanded="${open}"${on ? ` aria-selected="true"` : ""} title="${esc(tableTitle(comment, readable, t))}"`,
    );
    if (!open) return html;
    let cols: { name: string; dtype: string | null; comment: string | null }[];
    if (given?.length) cols = given.map((h) => ({ name: h.column ?? "", dtype: h.dtype, comment: h.comment }));
    else {
      const all = columnsBy.get(k);
      if (!all) {
        void loadColumns(schema, table);
        return html + said(2, w.loading);
      }
      cols = all;
    }
    for (const c of cols) {
      html += row(
        { kind: "column", key: columnKey(schema, table, c.name), schema, table, column: c.name },
        2,
        "dbs-sb-column",
        `${caret(null)}${kind("column")}${name(marked(c.name, words))}<span class="dbs-sb-type">${esc(c.dtype ?? "")}</span>${empty}`,
        ` title="${esc(c.comment ? `${c.comment}\n${w.insertColumn}` : w.insertColumn)}"`,
      );
    }
    return html;
  };

  const tableHtml = (t: Table): string => tableRow(t.schema, t.name, t.readable, t.comment, openTables.has(tableKey(t.schema, t.name)), []);

  /** The filtered tree: what was found, by schema, tables found by name before those found by a column. */
  const foundHtml = (): string => {
    if (!found) return note(w.loading);
    if (!found.tablesTotal && !found.columnsTotal) return note(w.noMatch);
    const words = filterWords();
    const bySchema = new Map<string, Map<string, FoundTable>>();
    const at = (h: Hit, named: boolean): FoundTable => {
      let ts = bySchema.get(h.schema);
      if (!ts) bySchema.set(h.schema, (ts = new Map()));
      let t = ts.get(h.table);
      if (!t) ts.set(h.table, (t = { schema: h.schema, table: h.table, readable: h.readable, comment: named ? h.comment : null, named, columns: [] }));
      return t;
    };
    for (const h of found.tables) at(h, true);
    for (const h of found.columns) at(h, false).columns.push(h);

    let html = `<div class="dbs-sb-group" role="presentation">${esc(w.matched(found.tablesTotal, found.columnsTotal))}</div>`;
    for (const [schema, tables] of bySchema) {
      const sk = schemaKey(schema);
      const open = !flipped.has(sk);
      const locked = schemas?.find((s) => s.name === schema)?.readable === 0;
      html += row(
        { kind: "schema", key: sk, schema, open },
        0,
        `dbs-sb-schema${locked ? " dbs-sb-locked" : ""}`,
        `${caret(open)}${locked ? kind("lock", w.lockedSchema) : kind("schema")}${name(marked(schema, words))}${empty}`,
        ` aria-expanded="${open}"`,
      );
      if (!open) continue;
      for (const t of tables.values()) {
        const k = tableKey(t.schema, t.table);
        // Open at first when columns of it were found; a table found by its name alone, closed.
        const tableOpen = (t.columns.length > 0) !== flipped.has(k);
        html += tableRow(t.schema, t.table, t.readable, t.comment ?? knownTable(t.schema, t.table)?.comment ?? null, tableOpen, words, t.columns);
      }
    }
    const more = found.tablesTotal - found.tables.length + (found.columnsTotal - found.columns.length);
    if (more > 0) {
      const most = Math.max(found.tablesTotal, found.columnsTotal);
      if (foundLimit === undefined && most <= MOST_FOUND) {
        html += row(
          { kind: "all", key: JSON.stringify(["a", found.tablesTotal, found.columnsTotal]), limit: most },
          0,
          "dbs-sb-action",
          `${caret(null)}${kind(null)}${name(esc(w.showAll(found.tablesTotal + found.columnsTotal)))}`,
        );
      } else html += said(0, w.refine(more));
    }
    return html;
  };

  const rowOf = (key: string | null): HTMLElement | null => {
    if (key == null) return null;
    const i = entries.findIndex((e) => e.key === key);
    return i < 0 ? null : tree.querySelector<HTMLElement>(`[data-i="${i}"]`);
  };

  /** Draw the tree again, keeping where it was scrolled to and which row has the keyboard. */
  const drawTree = () => {
    const hadFocus = tree.contains(document.activeElement);
    const top = tree.scrollTop;
    entries = [];
    tree.innerHTML = treeHtml();
    tree.scrollTop = top;
    let at = rowOf(cursor);
    if (!at) {
      at = tree.querySelector<HTMLElement>("[data-i]");
      cursor = at ? entries[Number(at.dataset.i)].key : null;
    }
    if (at) {
      at.tabIndex = 0;
      if (hadFocus) at.focus({ preventScroll: true });
    }
  };

  const focusRow = (el: HTMLElement | null) => {
    if (!el) return;
    tree.querySelectorAll<HTMLElement>('[data-i][tabindex="0"]').forEach((r) => (r.tabIndex = -1));
    el.tabIndex = 0;
    cursor = entries[Number(el.dataset.i)].key;
    el.focus();
    el.scrollIntoView({ block: "nearest" });
  };

  /** Show a table in the tree (its schema opened, shown though the user may not read it) and mark it. */
  const reveal = async (schema: string, table: string, column?: string) => {
    const g = gen;
    selected = { schema, table };
    pickedInFilter = false;
    if (filter.value) {
      filter.value = "";
      searchSeq++;
      found = null;
      foundLimit = undefined;
      flipped.clear();
    }
    if (!schemas) await schemasLoad;
    if (!live || g !== gen || !schemas) return;
    openSchemas.add(schema);
    if (schemas.find((s) => s.name === schema)?.readable === 0) showLocked = true;
    await loadTables(schema);
    if (!live || g !== gen) return;
    const tables = tablesBy.get(schema) ?? [];
    const t = tables.find((x) => x.name === table);
    if (t && !t.readable) showLocked = true;
    const visible = showLocked ? tables : tables.filter((x) => x.readable);
    const at = visible.findIndex((x) => x.name === table);
    if (at >= (shownBy.get(schema) ?? PAGE)) shownBy.set(schema, Math.ceil((at + 1) / PAGE) * PAGE);
    if (column) {
      openTables.add(tableKey(schema, table));
      await loadColumns(schema, table);
      if (!live || g !== gen) return;
    }
    cursor = column ? columnKey(schema, table, column) : tableKey(schema, table);
    drawTree();
    rowOf(cursor)?.scrollIntoView({ block: "center" });
  };

  // ---- What a click or a key does.

  /** A schema or table opened or closed: in the filtered tree against how it was drawn at first. */
  const setOpen = (e: Entry & { kind: "schema" | "table" }, open: boolean) => {
    if (filtering()) {
      if (flipped.has(e.key)) flipped.delete(e.key);
      else flipped.add(e.key);
    } else {
      const set = e.kind === "schema" ? openSchemas : openTables;
      const k = e.kind === "schema" ? e.schema : e.key;
      if (open) set.add(k);
      else set.delete(k);
    }
  };

  /** A table picked: marked, its columns shown. */
  const pick = (e: Entry & { kind: "table" }) => {
    selected = { schema: e.schema, table: e.table };
    if (!e.open) setOpen(e, true);
    if (filtering()) pickedInFilter = true;
    o.onPick(e.schema, e.table);
    drawTree();
  };

  const act = (e: Entry, how: { caret?: boolean; preview?: boolean; double?: boolean; enter?: boolean }) => {
    cursor = e.key;
    switch (e.kind) {
      case "schema":
        setOpen(e, !e.open);
        drawTree();
        break;
      case "table":
        if (how.caret) {
          setOpen(e, !e.open);
          drawTree();
        } else if (how.double) {
          // Only the table the first click picked: the rows may have moved under the pointer between.
          if (e.readable && selected.schema === e.schema && selected.table === e.table) o.onPreview(e.schema, e.table);
        } else if ((how.preview || how.enter) && e.readable) {
          pick(e);
          o.onPreview(e.schema, e.table);
        } else pick(e);
        break;
      case "column":
        o.onInsert(quoted(e.column));
        break;
      case "more":
        shownBy.set(e.schema, (shownBy.get(e.schema) ?? PAGE) + PAGE);
        drawTree();
        break;
      case "toggle":
        showLocked = !showLocked;
        drawTree();
        break;
      case "all":
        foundLimit = Math.min(e.limit, MOST_FOUND);
        void search();
        break;
    }
  };

  tree.onclick = (ev) => {
    const target = ev.target as HTMLElement;
    const el = target.closest<HTMLElement>("[data-i]");
    if (!el) return;
    const e = entries[Number(el.dataset.i)];
    if (!e) return;
    const preview = !!target.closest(".dbs-sb-preview");
    // A second click of a double click previews a table, once; anything else it leaves alone.
    if (ev.detail > 2) return;
    const double = ev.detail === 2;
    if (double && (e.kind !== "table" || preview)) return;
    act(e, { caret: !!target.closest(".dbs-sb-caret"), preview, double });
  };

  tree.addEventListener("focusin", (ev) => {
    const el = (ev.target as HTMLElement).closest<HTMLElement>("[data-i]");
    if (el && entries[Number(el.dataset.i)]) {
      tree.querySelectorAll<HTMLElement>('[data-i][tabindex="0"]').forEach((r) => r !== el && (r.tabIndex = -1));
      el.tabIndex = 0;
      cursor = entries[Number(el.dataset.i)].key;
    }
  });

  tree.onkeydown = (ev) => {
    const el = (ev.target as HTMLElement).closest<HTMLElement>("[data-i]");
    if (!el) return;
    const e = entries[Number(el.dataset.i)];
    if (!e) return;
    const rows = [...tree.querySelectorAll<HTMLElement>("[data-i]")];
    const at = rows.indexOf(el);
    const parent = (): HTMLElement | null => {
      if (e.kind === "table") return rowOf(schemaKey(e.schema));
      if (e.kind === "column") return rowOf(tableKey(e.schema, e.table));
      return null;
    };
    const expanded = e.kind === "schema" || e.kind === "table" ? e.open : false;
    let handled = true;
    switch (ev.key) {
      case "ArrowDown":
        focusRow(rows[at + 1] ?? null);
        break;
      case "ArrowUp":
        if (at === 0) filter.focus();
        else focusRow(rows[at - 1] ?? null);
        break;
      case "Home":
        focusRow(rows[0] ?? null);
        break;
      case "End":
        focusRow(rows[rows.length - 1] ?? null);
        break;
      case "ArrowRight":
        if ((e.kind === "schema" || e.kind === "table") && !expanded) act(e, { caret: true });
        else if (expanded) focusRow(rows[at + 1] ?? null);
        break;
      case "ArrowLeft":
        if ((e.kind === "schema" || e.kind === "table") && expanded) act(e, { caret: true });
        else focusRow(parent());
        break;
      case "Enter":
        act(e, { enter: true });
        break;
      case " ":
        act(e, {});
        break;
      default:
        handled = false;
    }
    if (handled) ev.preventDefault();
  };

  // ---- The filter: tables and columns found in the list kept here, drawn as a tree.

  const search = async () => {
    const id = session.server;
    const words = filter.value.trim();
    const n = ++searchSeq;
    if (!id || !words) {
      found = null;
      drawTree();
      return;
    }
    try {
      const f = await pro.invoke<Found>("pro_db_search", foundLimit ? { id, words, limit: foundLimit } : { id, words });
      if (!live || n !== searchSeq) return;
      found = f;
    } catch (e) {
      if (!live || n !== searchSeq) return;
      found = { tables: [], columns: [], tablesTotal: 0, columnsTotal: 0 };
      setError(message(e));
    }
    drawTree();
  };

  filter.oninput = () => {
    window.clearTimeout(searchTimer);
    foundLimit = undefined;
    flipped.clear();
    if (!filter.value.trim()) {
      searchSeq++;
      found = null;
      // A table picked while filtering, shown where it is in the whole tree.
      if (pickedInFilter && selected.schema && selected.table) void reveal(selected.schema, selected.table);
      else drawTree();
      return;
    }
    searchTimer = window.setTimeout(() => void search(), 150);
  };
  filter.onkeydown = (ev) => {
    if (ev.key === "ArrowDown") {
      ev.preventDefault();
      focusRow(tree.querySelector<HTMLElement>("[data-i]"));
    } else if (ev.key === "Escape" && filter.value) {
      ev.preventDefault();
      filter.value = "";
      filter.dispatchEvent(new Event("input"));
    }
  };

  // ---- The connection's buttons.

  select.onchange = () => switchTo(select.value);
  $<HTMLButtonElement>(".dbs-sb-connect").onclick = () => void connect();
  $<HTMLButtonElement>(".dbs-sb-disconnect").onclick = () => void disconnect();
  $<HTMLButtonElement>(".dbs-sb-stop").onclick = stop;
  $<HTMLButtonElement>(".dbs-sb-do-refresh").onclick = () => void refresh();
  $<HTMLButtonElement>(".dbs-sb-do-settings").onclick = () => ctx.openSettings?.();
  $<HTMLButtonElement>(".dbs-sb-add-password").onclick = () => ctx.openSettings?.();
  $<HTMLButtonElement>(".dbs-sb-do-settings").hidden = !ctx.openSettings;
  $<HTMLButtonElement>(".dbs-sb-add-password").hidden = !ctx.openSettings;

  // The Query part may connect, run or fail: the state is drawn from the session, whoever set it.
  let lastState = session.state;
  const stopSession = session.on(() => {
    if (!live) return;
    drawHead();
    if (session.state !== lastState && !listed()) {
      // Connected or not changes what the empty list says; and the list may have been read meanwhile
      // (by the Sidebar this one replaced).
      drawTree();
      if (session.state === "connected") void relist();
    }
    lastState = session.state;
  });
  const relist = async () => {
    const g = gen;
    const fresh = await pro.invoke<Listed[]>("pro_db_servers", {}).catch(() => null);
    if (!live || g !== gen || !fresh || listed()) return;
    const now = fresh.find((s) => s.server.id === session.server);
    const c = current();
    if (now && c && now.summary.readAt != null) {
      setSummary(now.summary);
      void loadSchemas();
    }
  };
  // The list's age, kept true while the tab is open.
  const ticker = window.setInterval(() => live && drawHead(), 60_000);

  // At mount: the connections and the list kept here; the server is not reached.
  void (async () => {
    try {
      servers = await pro.invoke<Listed[]>("pro_db_servers", {});
    } catch (e) {
      if (live) setError(message(e));
    }
    if (!live) return;
    select.innerHTML = servers.map((s) => `<option value="${esc(s.server.id)}">${esc(s.server.name)}</option>`).join("");
    drawHead();
    if (!listed()) return drawTree();
    void loadSchemas();
    if (selected.schema && selected.table) void reveal(selected.schema, selected.table);
    else if (selected.schema) {
      openSchemas.add(selected.schema);
      drawTree();
    }
  })();
  drawHead();
  drawTree();

  return {
    select(s) {
      if (!live) return;
      if (s.schema && s.table) void reveal(s.schema, s.table);
      else {
        selected = { ...s };
        drawTree();
      }
    },
    names() {
      const out = new Set<string>();
      for (const s of schemas ?? []) out.add(s.name);
      for (const ts of tablesBy.values()) for (const t of ts) out.add(t.name);
      for (const cs of columnsBy.values()) for (const c of cs) out.add(c.name);
      return [...out];
    },
    dispose() {
      live = false;
      window.clearTimeout(searchTimer);
      window.clearInterval(ticker);
      stopSession();
      root.remove();
    },
  };
}
