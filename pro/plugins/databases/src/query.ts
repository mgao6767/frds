// The query part: frds's SQL editor, Run and Stop with what is happening, and the rows the last
// query gave in frds's own data viewer, taking the rest of the height. Queries run on the server
// read only; their rows are kept by frds as a result, forgotten when another replaces them or the
// part goes. A preview of a table runs beside the editor, leaving the query in it alone.

import type { DataViewHandle, PageContext, SqlEditorHandle } from "../../../../src/plugins/types.ts";
import { QUERY_STYLES } from "./queryStyles.ts";
import { queryWords } from "./queryWords.ts";
import { esc, message, quoted, type Session } from "./session.ts";
import type { Column, Ran } from "./types.ts";

export interface QueryOptions {
  ctx: PageContext;
  session: Session;
  /** The query the tab kept. */
  sql: string;
  /** The query changed: kept with the tab. */
  onSql(sql: string): void;
  /** The table picked, to name a saved file after; null when none. */
  tableName(): string | null;
  /** Names the editor offers as they are typed (tables, columns). */
  names(): string[];
}

export interface QueryHandle {
  /** Put a query in the editor; run it at once when `run`. */
  setSql(sql: string, run?: boolean): void;
  /** Show a table's first 100 rows, leaving the query in the editor as it is. */
  preview(schema: string, table: string): void;
  /** Put text in the editor where the caret is. */
  insert(text: string): void;
  /** Take the part away; it resolves once frds has let go of the rows shown. */
  dispose(): Promise<void>;
}

/** Rows asked for at a time after the first, without frds's data viewer. */
const MORE = 500;
/** Rows a preview shows. */
const PREVIEW = 100;
const NUMERIC = /^(int|integer|smallint|bigint|int[248]|numeric|decimal|real|double|float|float[48]|money|serial|bigserial|oid)\b/i; // i18n-ignore: type names
const NULL = "null"; // i18n-ignore: how SQL says a value is missing

/** A message in the rows' place: a heading, the server's words, what to do, and a way to do it. */
interface Note {
  fail?: boolean;
  title?: string;
  said?: string;
  hint?: string;
  action?: { label: string; run(): void };
}

/** What a run was: a query typed, or a table's preview. */
interface Asked {
  sql: string;
  /** schema.table for a preview; null for the query typed. */
  preview: { schema: string; table: string } | null;
}

export function mountQuery(element: HTMLElement, o: QueryOptions): QueryHandle {
  const { ctx, session } = o;
  const w = queryWords(ctx.locale);
  const pro = ctx.pro!;

  const root = document.createElement("div");
  root.className = "dbs-query";
  root.innerHTML = `<style>${QUERY_STYLES}</style>
    <div class="dbs-q-editor"></div>
    <div class="dbs-q-bar">
      <button class="primary dbs-q-run">${esc(w.run)}</button>
      <button class="dbs-q-stop" title="${esc(w.stopTip)}" hidden>${esc(w.stop)}</button>
      <span class="dbs-q-ro" title="${esc(w.readOnlyTip)}">${esc(w.readOnly)}</span>
      <span class="dbs-q-status" role="status" aria-live="polite"></span>
      <span class="dbs-q-actions" hidden>
        <button class="dbs-q-open">${esc(w.openData)}</button>
        <span class="dbs-q-menu-host">
          <button class="dbs-q-save-as" aria-haspopup="menu" aria-expanded="false">${esc(w.saveAs)}</button>
          <span class="dbs-q-menu" role="menu" hidden>
            <button class="dbs-q-save" role="menuitem">${esc(w.saveParquet)}</button>
            <button class="dbs-q-save" role="menuitem" data-csv="1">${esc(w.saveCsv)}</button>
          </span>
        </span>
      </span>
    </div>
    <div class="dbs-q-note" hidden></div>
    <div class="dbs-q-rows"></div>`;
  element.appendChild(root);
  const $ = <T extends HTMLElement>(s: string) => root.querySelector(s) as T;
  const runButton = $<HTMLButtonElement>(".dbs-q-run");
  const stopButton = $<HTMLButtonElement>(".dbs-q-stop");
  const status = $<HTMLSpanElement>(".dbs-q-status");
  const actions = $<HTMLSpanElement>(".dbs-q-actions");
  const saveAs = $<HTMLButtonElement>(".dbs-q-save-as");
  const menu = $<HTMLSpanElement>(".dbs-q-menu");
  const noteBox = $<HTMLDivElement>(".dbs-q-note");
  const rowsBox = $<HTMLDivElement>(".dbs-q-rows");

  let live = true;
  let sql = o.sql;
  /** The run in flight, counted so that a late answer is told apart. */
  let runs = 0;
  let running = false;
  let stopping = false;
  let bytes = 0;
  let poll = 0;
  let result: Ran | null = null;
  /** What the rows shown are: a preview of a table or the query typed. */
  let shownFor: Asked | null = null;
  /** The rows in frds's data viewer, when it offers one. */
  let view: DataViewHandle | null = null;
  /** Rows drawn in the plain table, without the viewer. */
  let shown = 0;
  /** How long the last query took, in seconds. */
  let took: number | null = null;

  // The editor: frds's own when it offers it, a plain box otherwise.
  const editorHost = $<HTMLDivElement>(".dbs-q-editor");
  let editor: SqlEditorHandle | null = null;
  let plain: HTMLTextAreaElement | null = null;
  const changed = (next: string) => {
    sql = next;
    o.onSql(next);
    drawBar();
  };
  if (ctx.sqlEditor) {
    editor = ctx.sqlEditor(editorHost, {
      value: sql,
      onChange: changed,
      onRun: () => void runTyped(),
      placeholder: w.placeholder,
      names: () => o.names(),
      files: false,
    });
  } else {
    plain = document.createElement("textarea");
    plain.className = "dbs-q-plain";
    plain.placeholder = w.placeholder;
    plain.spellcheck = false;
    plain.wrap = "off";
    plain.value = sql;
    plain.setAttribute("aria-label", w.sqlLabel);
    plain.oninput = () => changed(plain!.value);
    plain.onkeydown = (e) => {
      if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) {
        e.preventDefault();
        void runTyped();
      }
    };
    editorHost.appendChild(plain);
  }

  /** The rows shown let go: the viewer first, then frds's copy of them (unless opened as a dataset). */
  const release = (): Promise<void> => {
    const r = result;
    const v = view;
    result = null;
    shownFor = null;
    view = null;
    shown = 0;
    const gone = v ? v.dispose() : Promise.resolve();
    if (r) void gone.then(() => pro.invoke("pro_db_forget", { result: r.id }).catch(() => {}));
    return gone;
  };

  const elapsed = (s: number) =>
    s < 1 ? w.milliseconds(Math.max(1, Math.round(s * 1000))) : s < 60 ? w.seconds(s < 10 ? s.toFixed(1) : String(Math.round(s))) : w.minutes(Math.floor(s / 60), Math.round(s % 60));
  const label = (a: Asked) => (a.preview ? w.previewOf(`${a.preview.schema}.${a.preview.table}`) : w.result);

  /** Run and Stop, and what is happening: drawn from this part's state and the tab's. */
  function drawBar() {
    if (!live) return;
    const canRun = !!session.server && !session.busy && !running && sql.trim().length > 0;
    runButton.disabled = !canRun;
    runButton.title = !session.server ? w.noServer : sql.trim() ? w.runTip : w.noSql;
    stopButton.hidden = !running;
    stopButton.disabled = stopping;
    let text = "";
    if (running) text = session.busy === "connecting" && bytes === 0 ? w.connecting : bytes > 0 ? w.received((bytes / 1e6).toFixed(1)) : w.running;
    else if (result && shownFor) {
      // Without frds's viewer, nothing else names what the rows are.
      const parts = [w.rows(result.rows)];
      if (!view) parts.unshift(label(shownFor));
      if (took !== null) parts.push(elapsed(took));
      text = parts.join(" · ");
    }
    status.textContent = text;
    status.title = text;
    status.classList.toggle("dbs-q-live", running);
    actions.hidden = !result || running;
    if (actions.hidden) closeMenu();
  }

  function note(n: Note | null) {
    noteBox.hidden = !n;
    noteBox.className = n?.fail ? "dbs-q-note dbs-q-fail" : "dbs-q-note";
    noteBox.replaceChildren();
    if (!n) return;
    const add = (tag: string, cls: string, text: string) => {
      const el = document.createElement(tag);
      if (cls) el.className = cls;
      el.textContent = text;
      noteBox.appendChild(el);
      return el;
    };
    if (n.title) add("strong", "", n.title);
    if (n.said) add("div", "dbs-q-said", n.said);
    if (n.hint) add("div", "dbs-q-muted", n.hint);
    if (n.action) {
      const { run: act } = n.action;
      (add("button", "", n.action.label) as HTMLButtonElement).onclick = () => act();
    }
  }

  // Without frds's viewer: a plain table, numbered, its header kept in sight, a cell picked to copy.
  const cell = (v: string | null, numeric: boolean) =>
    v === null
      ? `<td class="dbs-q-null">${NULL}</td>`
      : `<td${numeric ? ` class="dbs-q-num"` : ""}${v.length > 30 ? ` title="${esc(v)}"` : ""}>${esc(v)}</td>`;
  const numericColumns = (cols: Column[]) => cols.map((c) => NUMERIC.test(c.dtype));
  const rowHtml = (rows: (string | null)[][], numeric: boolean[], from: number) =>
    rows.map((row, i) => `<tr><th class="dbs-q-rn" scope="row">${(from + i + 1).toLocaleString()}</th>${row.map((v, j) => cell(v, numeric[j])).join("")}</tr>`).join("");

  /** The rows of the last query, or what to do before there are any. */
  function drawRows() {
    const r = result;
    rowsBox.classList.remove("dbs-q-has-view");
    if (!r) {
      rowsBox.innerHTML = noteBox.hidden ? `<div class="dbs-q-empty">${esc(w.empty)}</div>` : "";
      return;
    }
    if (!r.columns.length || !r.rows) {
      rowsBox.innerHTML = `<div class="dbs-q-empty">${esc(w.noRows)}</div>`;
      return;
    }
    if (ctx.dataView) {
      // frds's own viewer, in an element of its own: the page never writes into what it draws.
      rowsBox.replaceChildren();
      rowsBox.classList.add("dbs-q-has-view");
      const host = document.createElement("div");
      host.className = "dbs-q-view";
      rowsBox.appendChild(host);
      view = ctx.dataView(host, r.path, { name: shownFor ? label(shownFor) : w.result });
      return;
    }
    const numeric = numericColumns(r.columns);
    rowsBox.innerHTML = `<table class="dbs-q-table"><thead><tr><th class="dbs-q-rn" aria-label="${esc(w.rowNumber)}"></th>${r.columns
      .map((c) => `<th title="${esc(c.comment ?? "")}">${esc(c.name)}<span class="dbs-q-type">${esc(c.dtype)}</span></th>`)
      .join("")}</tr></thead><tbody>${rowHtml(r.first, numeric, 0)}</tbody></table>
      <div class="dbs-q-more"><span class="dbs-q-muted dbs-q-shown"></span><button class="dbs-q-show">${esc(w.showMore)}</button></div>`;
    const moreBar = rowsBox.querySelector<HTMLDivElement>(".dbs-q-more")!;
    const more = rowsBox.querySelector<HTMLButtonElement>(".dbs-q-show")!;
    const count = () => {
      moreBar.hidden = shown >= r.rows;
      rowsBox.querySelector(".dbs-q-shown")!.textContent = w.shownOf(shown, r.rows);
    };
    count();
    more.onclick = async () => {
      more.disabled = true;
      try {
        const rows = await pro.invoke<(string | null)[][]>("pro_db_rows", { result: r.id, from: shown, to: shown + MORE });
        if (!live || result !== r) return;
        rowsBox.querySelector("tbody")!.insertAdjacentHTML("beforeend", rowHtml(rows, numeric, shown));
        shown = rows.length ? shown + rows.length : r.rows;
        count();
      } catch (e) {
        if (live && result === r) note({ fail: true, title: w.actionFailed, said: message(e) });
      } finally {
        more.disabled = false;
      }
    };
  }
  rowsBox.tabIndex = -1;
  rowsBox.addEventListener("click", (e) => {
    const td = (e.target as HTMLElement).closest("table.dbs-q-table td");
    if (view || !td || !rowsBox.contains(td)) return;
    rowsBox.querySelector(".dbs-q-picked")?.classList.remove("dbs-q-picked");
    td.classList.add("dbs-q-picked");
    rowsBox.focus({ preventScroll: true });
  });
  rowsBox.addEventListener("keydown", (e) => {
    const td = view ? null : rowsBox.querySelector<HTMLTableCellElement>("table.dbs-q-table td.dbs-q-picked");
    if (!td || !(e.ctrlKey || e.metaKey) || e.key.toLowerCase() !== "c" || window.getSelection()?.toString()) return;
    e.preventDefault();
    void navigator.clipboard.writeText(td.classList.contains("dbs-q-null") ? "" : (td.textContent ?? "")).catch(() => {});
  });

  /** Run a query on the tab's connection, connecting first when it is not. */
  async function run(asked: Asked) {
    const server = session.server;
    if (!live || !server || session.busy || running || !asked.sql.trim()) return;
    const mine = ++runs;
    const wasConnected = session.state === "connected";
    running = true;
    stopping = false;
    bytes = 0;
    closeMenu();
    note(null);
    if (wasConnected) session.set({ busy: "running", error: null });
    else {
      session.set({ state: "connecting", busy: "connecting", error: null });
      note({ hint: w.approve });
    }
    drawBar();
    // While it runs, how much has come so far; rows coming means the connection is made.
    poll = window.setInterval(async () => {
      const got = await pro.invoke<number>("pro_db_progress", { token: session.token }).catch(() => 0);
      if (!live || mine !== runs || !running) return;
      bytes = got;
      if (bytes > 0 && session.busy === "connecting") {
        note(null);
        session.set({ state: "connected", busy: "running" });
      }
      drawBar();
    }, 500);
    const started = performance.now();
    let ran: Ran | null = null;
    let failure: unknown = null;
    try {
      ran = await pro.invoke<Ran>("pro_db_run", { token: session.token, id: server, sql: asked.sql });
    } catch (e) {
      failure = e;
    }
    window.clearInterval(poll);
    running = false;
    // The tab's connection is told what happened, even when this part has gone.
    if (ran) session.set({ state: "connected", busy: null, error: null });
    else session.set({ state: wasConnected ? "connected" : "disconnected", busy: null });
    if (!live || mine !== runs) {
      if (ran) void pro.invoke("pro_db_forget", { result: ran.id }).catch(() => {});
      return;
    }
    if (ran) {
      void release();
      result = ran;
      shownFor = asked;
      shown = ran.first.length;
      took = (performance.now() - started) / 1000;
      note(null);
      drawRows();
    } else {
      // A failed run leaves the rows of the last one as they were.
      if (stopping) note({ title: w.stopped });
      else
        note({
          fail: true,
          title: w.failed,
          said: message(failure),
          hint: wasConnected ? w.failedHint : `${w.failedHint} ${w.connectHint}`,
          action: !wasConnected && ctx.openSettings ? { label: w.editConnection, run: () => ctx.openSettings?.() } : undefined,
        });
      if (!result) drawRows();
    }
    stopping = false;
    drawBar();
  }
  const runTyped = () => run({ sql, preview: null });

  runButton.onclick = () => void runTyped();
  stopButton.onclick = () => {
    stopping = true;
    session.stop();
    drawBar();
  };
  // Opened, the rows are kept while frds runs, whatever this page does with them.
  $<HTMLButtonElement>(".dbs-q-open").onclick = async () => {
    const r = result;
    if (!r) return;
    try {
      const path = await pro.invoke<string>("pro_db_open", { result: r.id });
      if (result === r) view?.keepOpen();
      ctx.openFile(path);
    } catch (e) {
      if (live) note({ fail: true, title: w.actionFailed, said: message(e) });
    }
  };

  // Save as…: a small menu of the two formats, closed by a click elsewhere or Escape.
  function closeMenu() {
    if (menu.hidden) return;
    menu.hidden = true;
    saveAs.setAttribute("aria-expanded", "false");
  }
  saveAs.onclick = () => {
    if (!menu.hidden) return closeMenu();
    menu.hidden = false;
    saveAs.setAttribute("aria-expanded", "true");
    menu.querySelector<HTMLButtonElement>(".dbs-q-save")?.focus();
  };
  const outside = (e: MouseEvent) => {
    if (!menu.hidden && !(e.target as HTMLElement).closest?.(".dbs-q-menu-host")) closeMenu();
  };
  const escape = (e: KeyboardEvent) => {
    if (e.key === "Escape" && !menu.hidden) {
      e.stopPropagation();
      closeMenu();
      saveAs.focus();
    }
  };
  document.addEventListener("mousedown", outside, true);
  root.addEventListener("keydown", escape);
  root.querySelectorAll<HTMLButtonElement>(".dbs-q-save").forEach(
    (b) =>
      (b.onclick = async () => {
        closeMenu();
        const r = result;
        if (!r) return;
        try {
          const name = (shownFor?.preview?.table ?? o.tableName() ?? "query").replace(/[^\w.-]+/g, "_");
          const where = await pro.invoke<string | null>("pro_db_export", { result: r.id, name, csv: !!b.dataset.csv });
          if (where && live && result === r) note({ hint: w.saved(where) });
        } catch (e) {
          if (live) note({ fail: true, title: w.actionFailed, said: message(e) });
        }
      }),
  );

  const stopWatching = session.on(drawBar);
  drawBar();
  drawRows();

  return {
    setSql(next: string, andRun?: boolean) {
      sql = next;
      if (editor) editor.setValue(next);
      else if (plain) plain.value = next;
      o.onSql(next);
      drawBar();
      if (andRun) void runTyped();
    },
    preview(schema: string, table: string) {
      void run({ sql: `SELECT *\nFROM ${quoted(schema)}.${quoted(table)}\nLIMIT ${PREVIEW}`, preview: { schema, table } });
    },
    insert(text: string) {
      if (editor) return editor.insert(text);
      if (!plain) return;
      plain.focus();
      plain.setRangeText(text, plain.selectionStart, plain.selectionEnd, "end");
      changed(plain.value);
    },
    dispose() {
      live = false;
      window.clearInterval(poll);
      stopWatching();
      document.removeEventListener("mousedown", outside, true);
      // A query still running would come back to no one: it is stopped.
      if (running) session.stop();
      const gone = release();
      editor?.dispose();
      editor = null;
      root.remove();
      return gone;
    },
  };
}
