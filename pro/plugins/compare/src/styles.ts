// The page's styles, put in its own element.

export const STYLES = `
.cmp { --cmp-del: rgba(215, 58, 73, 0.14); --cmp-del-strong: rgba(215, 58, 73, 0.32); --cmp-add: rgba(40, 167, 69, 0.14); --cmp-add-strong: rgba(40, 167, 69, 0.34);
  --cmp-move: rgba(111, 66, 193, 0.12); --cmp-move-fg: #6f42c1; --cmp-line: var(--border, rgba(127,127,127,0.3));
  display: flex; flex-direction: column; height: 100%; min-height: 0; font-size: 13px; color: var(--fg); background: var(--bg); }
:root[data-theme="dark"] .cmp, .cmp.dark { --cmp-del: rgba(248, 81, 73, 0.16); --cmp-del-strong: rgba(248, 81, 73, 0.4); --cmp-add: rgba(63, 185, 80, 0.16); --cmp-add-strong: rgba(63, 185, 80, 0.4);
  --cmp-move: rgba(163, 113, 247, 0.16); --cmp-move-fg: #b392f0; }
.cmp button { font: inherit; color: inherit; }
.cmp .cmp-muted { color: var(--muted); }

/* The picker. */
.cmp .cmp-pick { padding: 18px 20px; max-width: 760px; display: grid; gap: 12px; overflow: auto; }
.cmp .cmp-pick h2 { font-size: 15px; margin: 0; font-weight: 600; word-break: break-all; }
.cmp .cmp-pick h3 { font-size: 12px; margin: 6px 0 0; font-weight: 600; color: var(--muted); text-transform: uppercase; letter-spacing: 0.04em; }
.cmp .cmp-list { display: grid; border: 1px solid var(--cmp-line); border-radius: 8px; overflow: hidden; }
.cmp .cmp-item { display: grid; grid-template-columns: 1fr auto; gap: 2px 12px; text-align: left; padding: 8px 12px; background: none; border: 0; border-bottom: 1px solid var(--cmp-line); cursor: pointer; }
.cmp .cmp-item:last-child { border-bottom: 0; }
.cmp .cmp-item:hover { background: var(--bg-hover); }
.cmp .cmp-item .cmp-name { font-weight: 600; word-break: break-all; }
.cmp .cmp-item .cmp-where { grid-column: 1 / -1; font-size: 11.5px; color: var(--muted); word-break: break-all; }
.cmp .cmp-item .cmp-when { font-size: 11.5px; color: var(--muted); white-space: nowrap; }
.cmp .cmp-tag { font-size: 11px; color: var(--muted); border: 1px solid var(--cmp-line); border-radius: 4px; padding: 0 4px; margin-left: 6px; font-weight: 400; }
.cmp .cmp-row-tools { display: flex; gap: 8px; align-items: center; flex-wrap: wrap; }
.cmp input[type="search"] { font: inherit; color: var(--fg); background: var(--bg); border: 1px solid var(--cmp-line); border-radius: 6px; padding: 5px 8px; flex: 1; min-width: 180px; }
.cmp .cmp-button { border: 1px solid var(--cmp-line); background: var(--bg); border-radius: 6px; padding: 4px 10px; cursor: pointer; white-space: nowrap; }
.cmp .cmp-button:hover:not(:disabled) { background: var(--bg-hover); }
.cmp .cmp-button:disabled { opacity: 0.45; cursor: default; }
.cmp .cmp-button.on { background: var(--bg-selected); font-weight: 600; }

/* Two panels, a file picked on each. */
.cmp .cmp-two-page { padding: 18px 20px; display: flex; flex-direction: column; gap: 10px; min-height: 0; flex: 1; }
.cmp .cmp-two-page h2 { font-size: 15px; margin: 0; font-weight: 600; }
.cmp .cmp-two { display: grid; grid-template-columns: 1fr 1fr; gap: 14px; flex: 1; min-height: 0; }
.cmp .cmp-panel { display: flex; flex-direction: column; gap: 8px; min-height: 0; min-width: 0; }
.cmp .cmp-panel-head { display: flex; gap: 8px; align-items: baseline; min-width: 0; }
.cmp .cmp-picked { font-weight: 600; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.cmp .cmp-tree { flex: 1; min-height: 160px; overflow: auto; border: 1px solid var(--cmp-line); border-radius: 8px; background: var(--bg-alt, transparent); padding: 4px 0; }
.cmp .cmp-tree .root-title { cursor: default; display: flex; align-items: center; gap: 4px; user-select: none; }
.cmp .cmp-tree .tree-row.selected { box-shadow: inset 3px 0 0 var(--accent); }
.cmp .cmp-pad { padding: 10px 12px; }
.cmp .cmp-two-foot { flex: none; }
.cmp .cmp-go:not(:disabled) { background: var(--accent); color: var(--accent-fg, #fff); border-color: var(--accent); font-weight: 600; }
@media (max-width: 760px) { .cmp .cmp-two { grid-template-columns: 1fr; } }

/* Git: history, versions, changes since a commit. */
.cmp .cmp-commit { cursor: pointer; }
.cmp .cmp-uncommitted .cmp-name { color: var(--accent); }
.cmp code.cmp-hash { font-family: var(--mono, ui-monospace, Consolas, monospace); font-size: 0.9em; color: var(--muted); font-weight: 400; }
.cmp .cmp-link { border: 0; background: none; color: var(--accent); cursor: pointer; padding: 0 2px; }
.cmp .cmp-link:hover { text-decoration: underline; }
.cmp .cmp-version { flex: none; }
.cmp .cmp-version select, .cmp .cmp-two-page select { font: inherit; color: var(--fg); background: var(--bg); border: 1px solid var(--cmp-line); border-radius: 6px; padding: 4px 6px; max-width: 100%; min-width: 0; flex: 1; }
.cmp .cmp-two-page > .cmp-row-tools h2 { margin: 0; }
.cmp .cmp-changes { flex: 1; min-height: 0; overflow: auto; }
.cmp .cmp-change:disabled { opacity: 0.45; cursor: default; }
.cmp .cmp-kind-letter { display: inline-block; width: 1.4em; font-weight: 700; font-family: var(--mono, ui-monospace, Consolas, monospace); }
.cmp .cmp-kind-letter.git-added { color: #2e9b55; }
.cmp .cmp-kind-letter.git-modified { color: #c08a00; }
.cmp .cmp-kind-letter.git-deleted { color: #d14343; }
.cmp .cmp-kind-letter.git-renamed { color: #3b82d6; }

/* The toolbar. */
.cmp .cmp-bar { display: flex; flex-wrap: wrap; align-items: center; gap: 6px 10px; padding: 8px 12px; border-bottom: 1px solid var(--cmp-line); flex: none; }
.cmp .cmp-files { display: grid; grid-template-columns: 1fr 1fr; gap: 0; flex: none; border-bottom: 1px solid var(--cmp-line); font-size: 12px; }
.cmp .cmp-files.one { grid-template-columns: 1fr; }
.cmp .cmp-files > div { padding: 5px 12px; min-width: 0; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.cmp .cmp-files > div + div { border-left: 1px solid var(--cmp-line); }
.cmp .cmp-files b { font-weight: 600; }
.cmp .cmp-seg { display: inline-flex; border: 1px solid var(--cmp-line); border-radius: 6px; overflow: hidden; }
.cmp .cmp-seg button { border: 0; background: none; padding: 4px 10px; cursor: pointer; border-right: 1px solid var(--cmp-line); }
.cmp .cmp-seg button:last-child { border-right: 0; }
.cmp .cmp-seg button.on { background: var(--bg-selected); font-weight: 600; }
.cmp .cmp-count { font-variant-numeric: tabular-nums; color: var(--muted); }
.cmp .cmp-spacer { flex: 1; }
.cmp label.cmp-check { display: inline-flex; align-items: center; gap: 4px; cursor: pointer; white-space: nowrap; }
.cmp .cmp-note { padding: 6px 12px; font-size: 12px; background: var(--bg-alt, rgba(127,127,127,0.08)); border-bottom: 1px solid var(--cmp-line); flex: none; }
.cmp .cmp-empty { padding: 24px; color: var(--muted); }

/* The rows. */
.cmp .cmp-body { flex: 1; min-height: 0; overflow: auto; }
.cmp .cmp-grid { display: grid; grid-template-columns: auto minmax(0, 1fr) auto minmax(0, 1fr); }
.cmp .cmp-grid.one { grid-template-columns: auto auto minmax(0, 1fr); }
.cmp .cmp-grid.code { font-family: var(--mono, ui-monospace, Consolas, monospace); font-size: 12.5px; }
.cmp .cmp-num { color: var(--muted); text-align: right; padding: 0 8px; user-select: none; font-family: var(--mono, ui-monospace, Consolas, monospace); font-size: 11.5px; line-height: 1.6; }
.cmp .cmp-cell { padding: 0 10px; white-space: pre-wrap; overflow-wrap: anywhere; line-height: 1.6; min-width: 0; }
.cmp .cmp-grid:not(.code) .cmp-cell { padding-top: 4px; padding-bottom: 4px; }
.cmp .cmp-grid:not(.one) .cmp-num.r { border-left: 1px solid var(--cmp-line); }
.cmp .del { background: var(--cmp-del); }
.cmp .add { background: var(--cmp-add); }
.cmp .mov { background: var(--cmp-move); }
.cmp .gap { background: repeating-linear-gradient(135deg, transparent 0 6px, rgba(127,127,127,0.07) 6px 12px); }
.cmp span.d { background: var(--cmp-del-strong); text-decoration: line-through; text-decoration-color: rgba(127,127,127,0.7); border-radius: 2px; }
.cmp span.a { background: var(--cmp-add-strong); border-radius: 2px; }
.cmp .cmp-grid.one .cmp-cell.del { text-decoration: line-through; text-decoration-color: rgba(127,127,127,0.6); }
.cmp .cmp-sign { color: var(--muted); padding: 0 4px; user-select: none; font-family: var(--mono, ui-monospace, Consolas, monospace); line-height: 1.6; }
.cmp .fmt { text-decoration: underline dotted; text-decoration-color: var(--muted); }
.cmp .cmp-current { box-shadow: inset 3px 0 0 var(--accent); }
.cmp .cmp-fold { grid-column: 1 / -1; text-align: center; padding: 3px; background: var(--bg-alt, rgba(127,127,127,0.06)); border: 0; border-top: 1px solid var(--cmp-line); border-bottom: 1px solid var(--cmp-line); color: var(--accent); cursor: pointer; font-size: 12px; }
.cmp .cmp-fold:hover { text-decoration: underline; }
.cmp .cmp-kind { display: inline-block; font-size: 10.5px; color: var(--muted); border: 1px solid var(--cmp-line); border-radius: 4px; padding: 0 4px; margin-right: 6px; vertical-align: 1px; font-family: inherit; white-space: nowrap; }
.cmp .cmp-movelink { font-size: 10.5px; color: var(--cmp-move-fg); border: 1px solid currentColor; border-radius: 4px; padding: 0 4px; margin-left: 6px; background: none; cursor: pointer; vertical-align: 1px; }
.cmp .h1 { font-size: 1.35em; font-weight: 700; }
.cmp .h2 { font-size: 1.2em; font-weight: 700; }
.cmp .h3, .cmp .h4 { font-weight: 700; }
.cmp .comment { color: var(--muted); font-style: italic; }
.cmp b, .cmp strong, .cmp span.b { font-weight: 700; }
.cmp span.i { font-style: italic; }

/* Two datasets. */
.cmp [hidden] { display: none !important; }
.cmp input.cmp-tol { font: inherit; font-variant-numeric: tabular-nums; color: var(--fg); background: var(--bg); border: 1px solid var(--cmp-line); border-radius: 6px; padding: 3px 6px; width: 7em; }
.cmp input.cmp-tol:disabled { opacity: 0.45; }
.cmp input.cmp-tol.bad { border-color: #d14343; }
.cmp .cmp-summary { display: flex; flex-wrap: wrap; gap: 4px 18px; padding: 8px 12px; border-bottom: 1px solid var(--cmp-line); flex: none; font-size: 12.5px; }
.cmp .cmp-stat { color: var(--muted); }
.cmp code.cmp-colname { font-family: var(--mono, ui-monospace, Consolas, monospace); font-size: 0.92em; color: var(--fg); }
.cmp .cmp-keybox { display: grid; gap: 8px; padding: 8px 12px; border-bottom: 1px solid var(--cmp-line); flex: none; }
.cmp .cmp-keycols { display: flex; flex-wrap: wrap; gap: 4px 14px; max-height: 120px; overflow: auto; }
.cmp .cmp-tabrow { padding: 8px 12px 0; flex: none; }
.cmp .cmp-data { padding: 8px 12px 16px; }
.cmp table.cmp-table { border-collapse: collapse; font-size: 12.5px; font-variant-numeric: tabular-nums; }
.cmp table.cmp-table th { text-align: left; font-weight: 600; color: var(--muted); padding: 4px 10px; border-bottom: 1px solid var(--cmp-line); position: sticky; top: 0; background: var(--bg); white-space: nowrap; }
.cmp table.cmp-table td { padding: 3px 10px; border-bottom: 1px solid var(--cmp-line); white-space: nowrap; max-width: 28em; overflow: hidden; text-overflow: ellipsis; vertical-align: top; }
.cmp table.cmp-table tr:hover td { background: var(--bg-hover); }
.cmp table.cmp-rows td { font-family: var(--mono, ui-monospace, Consolas, monospace); font-size: 12px; }
.cmp .cmp-colcell .cmp-kind, .cmp th .cmp-kind { margin: 0 0 0 6px; }
.cmp .cmp-numcell { text-align: right; }
.cmp .cmp-hot { font-weight: 600; }
.cmp .cmp-missing { color: var(--muted); }
.cmp td.cmp-changed { background: var(--cmp-del); background: linear-gradient(90deg, var(--cmp-del), var(--cmp-add)); }
.cmp .cmp-fold.cmp-data-more { display: block; width: 100%; }
`;
