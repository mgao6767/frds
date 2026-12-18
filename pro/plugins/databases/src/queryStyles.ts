// The query part's styles: frds's SQL editor, a row of actions, and the rows taking the rest of the height,
// in frds's data viewer (its own styles) or, without it, a plain table as Compare draws them.

export const QUERY_STYLES = `
.dbs-query { --dbs-q-line: var(--border, rgba(127,127,127,0.3)); --dbs-q-mono: var(--mono, ui-monospace, Consolas, monospace);
  display: flex; flex-direction: column; flex: 1; min-height: 0; min-width: 0; font-size: 13px; color: var(--fg); background: var(--bg); }
.dbs-query [hidden] { display: none !important; }
.dbs-query .dbs-q-muted { color: var(--muted); }

/* The editor: frds's own, kept short and dragged taller by its corner. */
.dbs-query .dbs-q-editor { flex: none; }
.dbs-query .query-editor { padding: 8px 12px 0; border-bottom: 0; }
.dbs-query .query-editor textarea { height: 84px; min-height: 48px; max-height: 70vh; }
.dbs-query textarea.dbs-q-plain { display: block; box-sizing: border-box; width: calc(100% - 24px); margin: 8px 12px 0; height: 84px; min-height: 48px;
  resize: vertical; font-family: var(--dbs-q-mono); font-size: 12px; line-height: 1.5; padding: 8px; color: var(--fg); background: var(--bg);
  border: 1px solid var(--dbs-q-line); border-radius: 6px; white-space: pre; tab-size: 4; }

/* Run, Stop, what is happening, and what can be done with the rows: one row, one height. */
.dbs-query .dbs-q-bar { flex: none; display: flex; flex-wrap: wrap; align-items: center; gap: 6px 8px; padding: 8px 12px; border-bottom: 1px solid var(--dbs-q-line); }
.dbs-query .dbs-q-bar button { height: 28px; box-sizing: border-box; padding: 0 12px; display: inline-flex; align-items: center; justify-content: center; white-space: nowrap; flex: none; }
.dbs-query .dbs-q-bar button.primary { padding: 0 16px; }
.dbs-query .dbs-q-status { flex: 1 1 160px; min-width: 0; color: var(--muted); font-variant-numeric: tabular-nums; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.dbs-query .dbs-q-status.dbs-q-live::before { content: ""; display: inline-block; width: 7px; height: 7px; border-radius: 50%; background: var(--accent); margin-right: 6px; vertical-align: 1px; animation: dbs-q-pulse 1.2s ease-in-out infinite; }
@keyframes dbs-q-pulse { 50% { opacity: 0.3; } }
/* Read only: a quiet mark beside Run, not a control. */
.dbs-query .dbs-q-ro { flex: none; font-size: 11.5px; line-height: 18px; padding: 0 6px; border: 1px solid var(--dbs-q-line); border-radius: 4px; color: var(--muted); white-space: nowrap; cursor: default; }
.dbs-query .dbs-q-actions { display: flex; flex-wrap: wrap; gap: 6px 8px; align-items: center; margin-left: auto; }

/* Save as…: its formats in a small menu under it, over the rows. */
.dbs-query .dbs-q-menu-host { position: relative; display: inline-flex; }
.dbs-query .dbs-q-menu { position: absolute; right: 0; top: calc(100% + 4px); z-index: 30; min-width: 100%; box-sizing: border-box; display: flex; flex-direction: column;
  padding: 4px; background: var(--bg); border: 1px solid var(--dbs-q-line); border-radius: 6px; box-shadow: 0 6px 18px rgba(0,0,0,0.16); }
.dbs-query .dbs-q-bar .dbs-q-menu button { justify-content: flex-start; border: 0; background: none; border-radius: 4px; padding: 0 10px; }
.dbs-query .dbs-q-bar .dbs-q-menu button:hover, .dbs-query .dbs-q-bar .dbs-q-menu button:focus-visible { background: var(--bg-hover); }

/* A message about the last run, where its rows would be. */
.dbs-query .dbs-q-note { flex: none; padding: 8px 12px; font-size: 12.5px; line-height: 1.5; border-bottom: 1px solid var(--dbs-q-line); background: var(--bg-alt, rgba(127,127,127,0.06)); display: grid; gap: 4px; justify-items: start; }
.dbs-query .dbs-q-note.dbs-q-fail { box-shadow: inset 3px 0 0 #d14343; }
.dbs-query .dbs-q-note strong { font-weight: 600; }
.dbs-query .dbs-q-note .dbs-q-said { font-family: var(--dbs-q-mono); font-size: 12px; white-space: pre-wrap; overflow-wrap: anywhere; max-height: 9em; overflow: auto; justify-self: stretch; }
.dbs-query .dbs-q-note button { height: 28px; box-sizing: border-box; padding: 0 12px; white-space: nowrap; margin-top: 2px; }
.dbs-query .dbs-q-path { overflow-wrap: anywhere; }

/* The rows: the rest of the height, scrolled within; frds's viewer fills it and scrolls itself. */
.dbs-query .dbs-q-rows { flex: 1; min-height: 0; overflow: auto; outline: none; }
.dbs-query .dbs-q-rows.dbs-q-has-view { overflow: hidden; display: flex; flex-direction: column; }
.dbs-query .dbs-q-view { flex: 1; min-height: 0; min-width: 0; display: flex; flex-direction: column; }
.dbs-query .dbs-q-empty { padding: 24px; color: var(--muted); text-align: center; line-height: 1.5; }
.dbs-query table.dbs-q-table { border-collapse: collapse; font-size: 12.5px; font-variant-numeric: tabular-nums; min-width: 100%; }
.dbs-query table.dbs-q-table thead th { text-align: left; font-weight: 600; padding: 4px 10px; border-bottom: 1px solid var(--dbs-q-line); position: sticky; top: 0; z-index: 1; background: var(--bg); white-space: nowrap; }
.dbs-query table.dbs-q-table thead th .dbs-q-type { font-weight: 400; color: var(--muted); margin-left: 6px; font-size: 11.5px; }
.dbs-query table.dbs-q-table td { padding: 3px 10px; border-bottom: 1px solid var(--dbs-q-line); white-space: nowrap; max-width: 28em; overflow: hidden; text-overflow: ellipsis; vertical-align: top;
  font-family: var(--dbs-q-mono); font-size: 12px; }
.dbs-query table.dbs-q-table td.dbs-q-num { text-align: right; }
.dbs-query table.dbs-q-table td.dbs-q-null { color: var(--muted); font-style: italic; }
.dbs-query table.dbs-q-table tr:hover td { background: var(--bg-hover); }
.dbs-query table.dbs-q-table .dbs-q-rn { text-align: right; font-weight: 400; color: var(--muted); padding: 3px 8px; width: 1%; position: sticky; left: 0; z-index: 1; background: var(--bg);
  border-right: 1px solid var(--dbs-q-line); font-family: var(--dbs-q-mono); font-size: 11.5px; }
.dbs-query table.dbs-q-table thead .dbs-q-rn { z-index: 2; top: 0; text-align: right; }
.dbs-query table.dbs-q-table tbody .dbs-q-rn { border-bottom: 1px solid var(--dbs-q-line); }
.dbs-query table.dbs-q-table td.dbs-q-picked { box-shadow: inset 0 0 0 2px var(--accent); }
.dbs-query .dbs-q-more { display: flex; align-items: center; gap: 10px; padding: 8px 10px 16px; }
.dbs-query .dbs-q-more button { height: 28px; box-sizing: border-box; padding: 0 12px; white-space: nowrap; }
`;
