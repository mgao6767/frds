// The Sidebar's styles, put in its own element and kept under .dbs-sidebar: frds's side bar tree
// (tree-row) and Compare's look, with icon buttons in square boxes of one size.
//
// Two edges: the label edge, where every name in the tree starts (after a caret and a 16px icon,
// each in a slot of its own), and the right edge, where the header's buttons, the filter box and
// each row's last slot end. The head, the filter and the tree all keep a scroll bar's room on the
// right, so that edge stays put whether or not the tree scrolls.

/** One of the Sidebar's icons, drawn as frds's own are (icons.css): a stroke in the text colour. */
const icon = (body: string) =>
  `url("data:image/svg+xml,${encodeURIComponent(
    `<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='1.7' stroke-linecap='round' stroke-linejoin='round'>${body}</svg>`,
  )}")`;

// frds has no refresh, table, view, column or lock icon of its own: these are drawn as its are.
const REFRESH = icon("<path d='M19.5 12a7.5 7.5 0 1 1-2.2-5.3'/><path d='M19.5 4v5h-5'/>");
const LOCK = icon("<rect x='5' y='11' width='14' height='9' rx='1.5'/><path d='M8 11V8a4 4 0 0 1 8 0v3'/>");
const EYE = icon("<path d='M2.5 12S6 5.5 12 5.5 21.5 12 21.5 12 18 18.5 12 18.5 2.5 12 2.5 12z'/><circle cx='12' cy='12' r='2.8'/>");
const TABLE = icon("<rect x='3.5' y='4.5' width='17' height='15' rx='2'/><path d='M3.5 9.5h17M3.5 14.5h17M10 9.5v10'/>");
const VIEW = icon(
  "<rect x='3.5' y='4.5' width='17' height='15' rx='2'/><path d='M3.5 9.5h17'/><path d='M7 14.5c1.3-1.7 3-2.6 5-2.6s3.7.9 5 2.6c-1.3 1.7-3 2.6-5 2.6s-3.7-.9-5-2.6z'/>",
);
const COLUMN = icon("<rect x='7.5' y='3.5' width='9' height='17' rx='1.5'/><path d='M7.5 8.5h9'/>");

export const BROWSER_STYLES = `
.dbs-sidebar { --dbs-sb-box: 26px; --dbs-sb-line: var(--border, rgba(127,127,127,0.3)); --dbs-sb-caret: 12px; --dbs-sb-gap: 4px;
  --dbs-sb-indent: calc(var(--dbs-sb-caret) + var(--dbs-sb-gap)); display: flex; flex-direction: column;
  height: 100%; min-height: 0; min-width: 0; font-size: 13px; color: var(--fg); }
.dbs-sidebar [hidden] { display: none !important; }
.dbs-sidebar button { font: inherit; }
.dbs-sidebar button.link { color: var(--accent); background: none; border: none; }
.dbs-sidebar .dbs-sb-head, .dbs-sidebar .dbs-sb-filter, .dbs-sidebar .dbs-sb-tree { scrollbar-gutter: stable; scrollbar-width: thin; }

/* The connection: switcher, Refresh and Connections, then its state on one line. */
.dbs-sidebar .dbs-sb-head { flex: none; display: grid; gap: 4px; padding: 8px; overflow: hidden; border-bottom: 1px solid var(--dbs-sb-line); }
.dbs-sidebar .dbs-sb-line { display: flex; align-items: center; gap: 4px; min-width: 0; }
.dbs-sidebar .dbs-sb-server { flex: 1; min-width: 0; height: var(--dbs-sb-box); font: inherit; color: var(--fg); background: var(--bg);
  border: 1px solid var(--dbs-sb-line); border-radius: 6px; padding: 0 6px; }
.dbs-sidebar .dbs-sb-icon { flex: none; width: var(--dbs-sb-box); height: var(--dbs-sb-box); padding: 0; display: inline-flex;
  align-items: center; justify-content: center; background: none; border: 1px solid transparent; border-radius: 5px; color: var(--fg); cursor: pointer; }
.dbs-sidebar .dbs-sb-icon:hover:not(:disabled) { background: var(--bg-hover); }
.dbs-sidebar .dbs-sb-icon:disabled { opacity: 0.4; cursor: default; }
.dbs-sidebar .dbs-sb-icon:focus-visible { outline: 1px solid var(--accent); outline-offset: -1px; }
.dbs-sidebar .dbs-sb-ico { display: inline-block; flex: none; width: 16px; height: 16px; background-color: currentColor;
  -webkit-mask: var(--ico) center / contain no-repeat; mask: var(--ico) center / contain no-repeat; }
.dbs-sidebar .ico { vertical-align: 0; }
.dbs-sidebar .dbs-sb-refresh { --ico: ${REFRESH}; }
.dbs-sidebar .dbs-sb-lock { --ico: ${LOCK}; }
.dbs-sidebar .dbs-sb-eye { --ico: ${EYE}; }
.dbs-sidebar .dbs-sb-table-ico { --ico: ${TABLE}; }
.dbs-sidebar .dbs-sb-view-ico { --ico: ${VIEW}; }
.dbs-sidebar .dbs-sb-column-ico { --ico: ${COLUMN}; }
.dbs-sidebar .dbs-sb-status { display: flex; align-items: center; gap: 6px; min-height: var(--dbs-sb-box); min-width: 0; }
.dbs-sidebar .dbs-sb-dot { flex: none; width: 8px; height: 8px; border-radius: 50%; box-shadow: inset 0 0 0 1.5px var(--muted); }
.dbs-sidebar .dbs-sb-dot.connecting { background: var(--accent); box-shadow: none; animation: dbs-sb-pulse 1.2s ease-in-out infinite; }
.dbs-sidebar .dbs-sb-dot.connected { background: var(--badge-data, #2e9b55); box-shadow: none; }
@keyframes dbs-sb-pulse { 50% { opacity: 0.35; } }
.dbs-sidebar .dbs-sb-says { flex: 1; min-width: 0; line-height: 1.4; overflow-wrap: anywhere; }
.dbs-sidebar .dbs-sb-age { color: var(--muted); }
.dbs-sidebar .dbs-sb-age:not(:empty)::before { content: " · "; }
.dbs-sidebar .dbs-sb-status > button { flex: none; height: var(--dbs-sb-box); padding: 0 10px; white-space: nowrap; }
.dbs-sidebar .dbs-sb-status > button.link { padding: 0 4px; }
.dbs-sidebar .dbs-sb-hint, .dbs-sidebar .dbs-sb-nopass { font-size: 12px; color: var(--muted); line-height: 1.45; overflow-wrap: anywhere; }
.dbs-sidebar .dbs-sb-nopass button.link { padding: 0; font-size: 12px; }
.dbs-sidebar .dbs-sb-error { font-size: 12px; line-height: 1.45; padding: 6px 8px; border-left: 3px solid var(--error, #c0392b);
  background: var(--bg-alt, rgba(127,127,127,0.08)); border-radius: 0 4px 4px 0; overflow-wrap: anywhere; }

/* The filter. */
.dbs-sidebar .dbs-sb-filter { flex: none; padding: 8px 8px 4px; overflow: hidden; }
.dbs-sidebar .dbs-sb-filter input { width: 100%; box-sizing: border-box; height: var(--dbs-sb-box); font: inherit; color: var(--fg); background: var(--bg);
  border: 1px solid var(--dbs-sb-line); border-radius: 6px; padding: 0 8px; }
.dbs-sidebar .dbs-sb-filter input:disabled { opacity: 0.5; }

/* The tree, filtered or not: caret, icon, name, then a muted count or type, then the row's last slot. */
.dbs-sidebar .dbs-sb-tree { flex: 1; min-height: 0; overflow: auto; padding-bottom: 6px; }
.dbs-sidebar .dbs-sb-row { display: flex; align-items: center; gap: var(--dbs-sb-gap); min-height: 24px;
  padding: 0 8px 0 calc(8px + var(--depth, 0) * var(--dbs-sb-indent)); white-space: nowrap; user-select: none; cursor: default; min-width: 0; }
.dbs-sidebar .dbs-sb-row:hover { background: var(--bg-hover); }
.dbs-sidebar .dbs-sb-row.selected { background: var(--bg-selected); box-shadow: inset 3px 0 0 var(--accent); }
.dbs-sidebar .dbs-sb-row:focus { outline: none; }
.dbs-sidebar .dbs-sb-row:focus-visible { outline: 1px solid var(--accent); outline-offset: -1px; }
.dbs-sidebar .dbs-sb-caret { flex: none; width: var(--dbs-sb-caret); color: var(--muted); font-size: 10px; text-align: center; cursor: pointer; }
.dbs-sidebar .dbs-sb-caret:empty { cursor: default; }
.dbs-sidebar .dbs-sb-kind { flex: none; width: 16px; height: 16px; margin-right: 2px; display: inline-flex; align-items: center; justify-content: center; color: var(--muted); }
.dbs-sidebar .dbs-sb-name { flex: 0 1 auto; min-width: 0; overflow: hidden; text-overflow: ellipsis; }
.dbs-sidebar .dbs-sb-hl { font-weight: 600; }
.dbs-sidebar .dbs-sb-count, .dbs-sidebar .dbs-sb-type { flex: 0 1 auto; min-width: 0; margin-left: auto; padding-left: 8px; color: var(--muted);
  font-size: 12px; overflow: hidden; text-overflow: ellipsis; }
.dbs-sidebar .dbs-sb-count { flex: none; font-variant-numeric: tabular-nums; }
.dbs-sidebar .dbs-sb-type { max-width: 45%; }
.dbs-sidebar .dbs-sb-slot { flex: none; width: var(--dbs-sb-box); height: 22px; margin-left: auto; display: inline-flex; align-items: center;
  justify-content: center; color: var(--muted); }
.dbs-sidebar .dbs-sb-count + .dbs-sb-slot, .dbs-sidebar .dbs-sb-type + .dbs-sb-slot { margin-left: 0; }
.dbs-sidebar .dbs-sb-preview { width: 22px; height: 22px; border-radius: 4px; visibility: hidden; }
.dbs-sidebar .dbs-sb-row:hover .dbs-sb-preview, .dbs-sidebar .dbs-sb-row.selected .dbs-sb-preview,
.dbs-sidebar .dbs-sb-row:focus .dbs-sb-preview { visibility: visible; }
.dbs-sidebar .dbs-sb-locked .dbs-sb-name, .dbs-sidebar .dbs-sb-muted { color: var(--muted); }
.dbs-sidebar .dbs-sb-group { padding: 6px 8px 4px; font-size: 12px; color: var(--muted); line-height: 1.45; white-space: normal; overflow-wrap: anywhere; }
.dbs-sidebar .dbs-sb-note { padding: 6px 8px; color: var(--muted); line-height: 1.45; white-space: normal; overflow-wrap: anywhere; }
.dbs-sidebar .dbs-sb-action, .dbs-sidebar .dbs-sb-said { white-space: normal; padding-top: 3px; padding-bottom: 3px; }
.dbs-sidebar .dbs-sb-action .dbs-sb-name, .dbs-sidebar .dbs-sb-said .dbs-sb-name { overflow: visible; overflow-wrap: anywhere; line-height: 1.4; }
.dbs-sidebar .dbs-sb-action .dbs-sb-name { color: var(--accent); cursor: pointer; }
.dbs-sidebar .dbs-sb-action:hover { background: none; }
.dbs-sidebar .dbs-sb-action:hover .dbs-sb-name { text-decoration: underline; }
.dbs-sidebar .dbs-sb-said .dbs-sb-name { color: var(--muted); }
.dbs-sidebar .dbs-sb-toggle { margin-top: 4px; }
`;
