// The plugin's styles, put in their own element, from the app's colours so
// they follow the light and dark themes.

export const STYLES = `
.ms { --ms-line: var(--border, rgba(127,127,127,0.3)); --ms-soft: var(--bg-alt, rgba(127,127,127,0.07)); --ms-ready: #15803d; --ms-part: #a16207;
  display: flex; flex-direction: column; height: 100%; min-height: 0; font-size: 13px; color: var(--fg); background: var(--bg); }
.ms.dark, .ms-panel.dark { --ms-ready: #86efac; --ms-part: #fde047; }
.ms button { font: inherit; color: inherit; }
.ms-muted { color: var(--muted); }
.ms-empty { padding: 40px 24px; max-width: 520px; margin: 0 auto; text-align: center; display: grid; gap: 8px; line-height: 1.5; }
.ms-empty-title { font-size: 14px; font-weight: 600; }

.ms-bar { display: flex; align-items: center; gap: 12px; padding: 10px 16px; border-bottom: 1px solid var(--ms-line); flex-wrap: wrap; }
.ms-bar h2 { margin: 0; font-size: 15px; font-weight: 600; }
.ms-bar input[type="search"] { font: inherit; color: var(--fg); background: var(--bg); border: 1px solid var(--ms-line); border-radius: 6px; padding: 4px 8px; min-width: 200px; flex: 1; max-width: 340px; }
.ms-bar label { display: inline-flex; align-items: center; gap: 6px; cursor: pointer; white-space: nowrap; }
.ms-bar .ms-count { margin-left: auto; color: var(--muted); white-space: nowrap; }

.ms-body { flex: 1; min-height: 0; display: grid; grid-template-columns: 200px minmax(240px, 26%) 1fr; }
/* The groups, listed down the left as Settings lists its pages. */
.ms-groups { padding: 12px 8px; border-right: 1px solid var(--ms-line); overflow: auto; display: flex; flex-direction: column; gap: 2px; }
.ms-groups button { display: flex; justify-content: space-between; align-items: baseline; gap: 8px; text-align: left; border: 0; background: none; padding: 6px 12px; border-radius: 6px; cursor: pointer; line-height: 1.35; }
.ms-groups button:hover { background: var(--bg-hover); }
.ms-groups button.on { background: var(--bg-selected); font-weight: 600; }
.ms-groups button.none { color: var(--muted); }
.ms-groups .ms-n { font-size: 11.5px; color: var(--muted); font-weight: 400; font-variant-numeric: tabular-nums; }
.ms-list { overflow: auto; border-right: 1px solid var(--ms-line); }
.ms-area { position: sticky; top: 0; z-index: 1; padding: 6px 14px; font-size: 11.5px; text-transform: uppercase; letter-spacing: 0.05em; color: var(--muted); font-weight: 600; background: var(--bg); border-bottom: 1px solid var(--ms-line); }
.ms-card { display: grid; grid-template-columns: 1fr auto; gap: 2px 8px; width: 100%; text-align: left; padding: 8px 14px; border: 0; border-bottom: 1px solid var(--ms-line); background: none; cursor: pointer; }
.ms-card:hover { background: var(--bg-hover); }
.ms-card.selected { background: var(--bg-selected); box-shadow: inset 3px 0 0 var(--accent); }
.ms-card .ms-name { font-weight: 600; line-height: 1.35; }
.ms-card .ms-sum { grid-column: 1 / -1; font-size: 12px; color: var(--muted); line-height: 1.4; display: -webkit-box; -webkit-line-clamp: 2; -webkit-box-orient: vertical; overflow: hidden; }
.ms-dot { width: 9px; height: 9px; border-radius: 50%; align-self: center; border: 1.5px solid var(--ms-line); box-sizing: border-box; }
.ms-dot.ready { background: var(--ms-ready); border-color: var(--ms-ready); }
.ms-dot.partial { border-color: var(--ms-part); background: linear-gradient(90deg, var(--ms-part) 50%, transparent 50%); }

.ms-detail { overflow: auto; padding: 18px 24px 36px; min-width: 0; }
.ms-entry { display: grid; gap: 6px; max-width: 860px; min-width: 0; }
.ms-entry h1 { font-size: 18px; margin: 0; line-height: 1.3; font-weight: 600; }
.ms-entry h3 { font-size: 11.5px; text-transform: uppercase; letter-spacing: 0.05em; color: var(--muted); margin: 18px 0 2px; font-weight: 600; }
.ms-entry p { margin: 0; line-height: 1.5; }
.ms-meta { color: var(--muted); display: flex; gap: 8px; flex-wrap: wrap; align-items: center; font-size: 12px; }
.ms-tag { font-size: 11px; border: 1px solid var(--ms-line); border-radius: 4px; padding: 0 6px; line-height: 17px; white-space: nowrap; }
.ms-summary { color: var(--muted); }

/* A page's own text: prose, lists and maths, set from its Markdown. */
.ms-md { line-height: 1.6; min-width: 0; }
.ms-md p { margin: 0 0 8px; }
.ms-md ul, .ms-md ol { margin: 0 0 8px; padding-left: 20px; display: grid; gap: 4px; }
.ms-md code, .ms-table code { font-family: var(--mono, ui-monospace, Consolas, monospace); font-size: 12.5px; }
/* Display maths, in a band of its own that scrolls sideways when it is wider than the page. */
.ms-display { display: block; background: var(--ms-soft); border-radius: 8px; padding: 6px 16px; margin: 4px 0 10px; overflow-x: auto; overflow-y: hidden; }
.ms-display .katex-display { margin: 0.4em 0; }
.ms-md .katex, .ms-table .katex { font-size: 1.08em; }

/* Variants in the literature: one row a source. */
.ms-table { overflow-x: auto; border: 1px solid var(--ms-line); border-radius: 8px; }
.ms-table table { border-collapse: collapse; width: 100%; font-size: 12.5px; }
.ms-table th { text-align: left; font-weight: 600; color: var(--muted); background: var(--ms-soft); padding: 6px 10px; border-bottom: 1px solid var(--ms-line); white-space: nowrap; }
.ms-table td { padding: 7px 10px; border-bottom: 1px solid var(--ms-line); vertical-align: top; line-height: 1.5; }
.ms-table tr:last-child td { border-bottom: 0; }
.ms-table .ms-src-cell { white-space: nowrap; font-weight: 600; }
.ms-table .ms-src-cell .ms-muted { font-weight: 400; }
.ms-table .ms-where { color: var(--muted); font-family: var(--mono, ui-monospace, Consolas, monospace); font-size: 11.5px; overflow-wrap: anywhere; min-width: 120px; }
.ms-src { font-family: inherit; font-size: inherit; font-weight: 600; }

.ms-grid { display: grid; grid-template-columns: max-content minmax(0, max-content) max-content; gap: 3px 18px; align-items: baseline; justify-content: start; }
.ms-grid.two { grid-template-columns: max-content minmax(0, max-content); }
.ms-grid code, .ms-entry code { font-family: var(--mono, ui-monospace, Consolas, monospace); font-size: 12.5px; }
.ms-grid .ms-have { color: var(--ms-ready); }
.ms-grid .ms-lack { color: var(--ms-part); }

.ms-code { border: 1px solid var(--ms-line); border-radius: 8px; overflow: hidden; min-width: 0; }
.ms-tabs { display: flex; align-items: center; gap: 0; border-bottom: 1px solid var(--ms-line); background: var(--ms-soft); }
.ms-tab { border: 0; background: none; padding: 6px 12px; cursor: pointer; border-bottom: 2px solid transparent; margin-bottom: -1px; }
.ms-tab:hover { background: var(--bg-hover); }
.ms-tab.on { border-bottom-color: var(--accent); font-weight: 600; }
.ms-copy { margin-left: auto; margin-right: 6px; border: 1px solid var(--ms-line); background: var(--bg); border-radius: 6px; padding: 2px 10px; cursor: pointer; }
.ms-copy:hover { background: var(--bg-hover); }
.ms-code pre { margin: 0; padding: 10px 14px; overflow: auto; max-height: 460px; font-family: var(--mono, ui-monospace, Consolas, monospace); font-size: 12.5px; line-height: 1.5; tab-size: 4; user-select: text; }
.ms-code .tok-comment { color: var(--muted); font-style: italic; }
.ms-code .tok-string { color: var(--syntax-string, #0a7f4f); }
.ms-code .tok-number { color: var(--syntax-number, #b5651d); }
.ms-code .tok-keyword { color: var(--syntax-keyword, #7c3aed); }
.dark .ms-code .tok-string, .ms.dark .ms-code .tok-string { color: var(--syntax-string, #86efac); }
.dark .ms-code .tok-number, .ms.dark .ms-code .tok-number { color: var(--syntax-number, #fdba74); }
.dark .ms-code .tok-keyword, .ms.dark .ms-code .tok-keyword { color: var(--syntax-keyword, #c4b5fd); }

/* A paper, as phds.io sets one out: title, authors with surnames in bold, journal in italics, DOI. */
.ms-ref { line-height: 1.5; padding: 6px 0; display: grid; gap: 1px; }
.ms-ref + .ms-ref { border-top: 1px solid var(--ms-line); }
.ms-ref-title { font-weight: 600; font-size: 13.5px; }
.ms-ref-authors strong { font-weight: 600; }
.ms-ref-where { color: var(--muted); display: flex; flex-wrap: wrap; gap: 0 10px; align-items: baseline; }
.ms-ref-where em { color: var(--fg); }
.ms-doi { font-family: var(--mono, ui-monospace, Consolas, monospace); font-size: 12px; border: 0; background: none; padding: 0; color: var(--accent); cursor: pointer; text-decoration: underline; text-underline-offset: 2px; user-select: text; }
.ms-doi:hover { text-decoration-thickness: 2px; }
.ms-check { margin-top: 4px; padding: 8px 12px; border-radius: 6px; background: var(--ms-soft); line-height: 1.5; }
.ms-check.yes { box-shadow: inset 3px 0 0 var(--ms-ready); }

/* The tab beside a dataset. */
.ms-panel { padding: 12px 14px 24px; overflow: auto; height: 100%; box-sizing: border-box; display: grid; align-content: start; gap: 6px; font-size: 13px; color: var(--fg); --ms-line: var(--border, rgba(127,127,127,0.3)); --ms-soft: var(--bg-alt, rgba(127,127,127,0.07)); --ms-ready: #15803d; --ms-part: #a16207; }
.ms-panel button { font: inherit; color: inherit; }
.ms-panel > h3 { font-size: 11.5px; text-transform: uppercase; letter-spacing: 0.05em; color: var(--muted); margin: 14px 0 4px; font-weight: 600; }
.ms-panel .ms-id { display: flex; gap: 8px; align-items: baseline; flex-wrap: wrap; }
.ms-panel .ms-row { display: grid; grid-template-columns: 1fr auto; gap: 2px 8px; width: 100%; text-align: left; padding: 7px 8px; border: 0; border-bottom: 1px solid var(--ms-line); background: none; cursor: pointer; }
.ms-panel .ms-row:hover { background: var(--bg-hover); }
.ms-panel .ms-row.open { background: var(--bg-selected); }
.ms-panel .ms-row .ms-name { font-weight: 600; }
.ms-panel .ms-row .ms-sum { grid-column: 1 / -1; font-size: 12px; color: var(--muted); line-height: 1.4; }
.ms-panel .ms-row .ms-twist { color: var(--muted); }
.ms-panel .ms-open { padding: 4px 8px 16px; border-bottom: 1px solid var(--ms-line); min-width: 0; }
.ms-panel .ms-entry h1 { display: none; }
.ms-panel .ms-short { display: flex; justify-content: space-between; gap: 12px; padding: 3px 8px; }
@media (max-width: 900px) { .ms-body { grid-template-columns: minmax(200px, 34%) 1fr; } .ms-groups { grid-column: 1 / -1; flex-direction: row; flex-wrap: wrap; border-right: 0; border-bottom: 1px solid var(--ms-line); padding: 6px 8px; } }
`;
