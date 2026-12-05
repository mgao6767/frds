// The plugin's styles, put in their own element. Families of databases have
// their own colours, the same in the list, the grid and the paper line.

export const STYLES = `
.lit { --lit-line: var(--border, rgba(127,127,127,0.3)); --lit-soft: var(--bg-alt, rgba(127,127,127,0.06));
  display: flex; flex-direction: column; height: 100%; min-height: 0; font-size: 13px; color: var(--fg); background: var(--bg); }
.lit button { font: inherit; color: inherit; }
.lit .lit-muted { color: var(--muted); }

.lit-chip { display: inline-flex; align-items: center; height: 19px; padding: 0 7px; border-radius: 10px; font-size: 11.5px; font-weight: 600;
  white-space: nowrap; border: 1px solid transparent; background: var(--fam-bg); color: var(--fam-fg); line-height: 1; }
button.lit-chip { cursor: pointer; }
button.lit-chip:hover { filter: brightness(0.96); }
.lit-chip.ring { background: transparent; border-color: var(--fam-bg); color: var(--muted); font-weight: 500; }
.lit-chip.on { outline: 2px solid var(--fam-fg); outline-offset: 1px; }
.lit-chips { display: flex; flex-wrap: wrap; gap: 4px; }
.fam-market { --fam-bg: #dbeafe; --fam-fg: #1d4ed8; }
.fam-accounting { --fam-bg: #dcfce7; --fam-fg: #15803d; }
.fam-analysts { --fam-bg: #fef3c7; --fam-fg: #a16207; }
.fam-bonds { --fam-bg: #ede9fe; --fam-fg: #6d28d9; }
.fam-banking { --fam-bg: #e0e7ff; --fam-fg: #4338ca; }
.fam-deals { --fam-bg: #fce7f3; --fam-fg: #be185d; }
.fam-funds { --fam-bg: #ccfbf1; --fam-fg: #0f766e; }
.fam-governance { --fam-bg: #ffedd5; --fam-fg: #c2410c; }
.fam-ownership { --fam-bg: #fae8ff; --fam-fg: #a21caf; }
.fam-international { --fam-bg: #e0f2fe; --fam-fg: #0369a1; }
.fam-macro { --fam-bg: #f1f5f9; --fam-fg: #475569; }
.fam-options, .fam-patents, .fam-platform, .fam-survey, .fam-text { --fam-bg: #f5f5f4; --fam-fg: #57534e; }
.dark .fam-market, .lit.dark .fam-market { --fam-bg: rgba(59,130,246,0.22); --fam-fg: #93c5fd; }
.dark .fam-accounting { --fam-bg: rgba(34,197,94,0.2); --fam-fg: #86efac; }
.dark .fam-analysts { --fam-bg: rgba(234,179,8,0.2); --fam-fg: #fde047; }
.dark .fam-bonds { --fam-bg: rgba(139,92,246,0.22); --fam-fg: #c4b5fd; }
.dark .fam-banking { --fam-bg: rgba(99,102,241,0.22); --fam-fg: #a5b4fc; }
.dark .fam-deals { --fam-bg: rgba(236,72,153,0.2); --fam-fg: #f9a8d4; }
.dark .fam-funds { --fam-bg: rgba(20,184,166,0.2); --fam-fg: #5eead4; }
.dark .fam-governance { --fam-bg: rgba(249,115,22,0.2); --fam-fg: #fdba74; }
.dark .fam-ownership { --fam-bg: rgba(217,70,239,0.2); --fam-fg: #f0abfc; }
.dark .fam-international { --fam-bg: rgba(14,165,233,0.2); --fam-fg: #7dd3fc; }
.dark .fam-macro, .dark .fam-options, .dark .fam-patents, .dark .fam-platform, .dark .fam-survey, .dark .fam-text { --fam-bg: rgba(148,163,184,0.18); --fam-fg: #cbd5e1; }

.lit-link { border: 0; background: none; color: var(--accent); cursor: pointer; padding: 0 2px; font-size: 12px; white-space: nowrap; }
.lit-link:hover { text-decoration: underline; }
.lit-button { border: 1px solid var(--lit-line); background: var(--bg); border-radius: 6px; padding: 3px 10px; cursor: pointer; white-space: nowrap; }
.lit-button:hover:not(:disabled) { background: var(--bg-hover); }
.lit-button.on { background: var(--bg-selected); font-weight: 600; }
.lit-quote { margin: 4px 0 0; padding: 4px 0 4px 10px; border-left: 2px solid var(--lit-line); color: var(--fg); font-size: 12.5px; line-height: 1.45; }
.lit-quote-text { font-style: italic; }
.lit-empty { padding: 40px 24px; max-width: 520px; margin: 0 auto; text-align: center; display: grid; gap: 8px; line-height: 1.5; }
.lit-empty-title { font-size: 14px; font-weight: 600; }

/* The page: a bar, filters, then the list and a paper, or the grid. */
.lit .lit-bar { display: flex; align-items: center; gap: 10px; padding: 10px 16px; border-bottom: 1px solid var(--lit-line); flex-wrap: wrap; }
.lit .lit-bar h2 { margin: 0; font-size: 15px; font-weight: 600; }
.lit .lit-bar input[type="search"] { font: inherit; color: var(--fg); background: var(--bg); border: 1px solid var(--lit-line); border-radius: 6px; padding: 4px 8px; min-width: 220px; flex: 1; max-width: 360px; }
.lit .lit-seg { display: inline-flex; margin-left: auto; }
.lit .lit-seg .lit-button { border-radius: 0; }
.lit .lit-seg .lit-button:first-child { border-radius: 6px 0 0 6px; }
.lit .lit-seg .lit-button:last-child { border-radius: 0 6px 6px 0; border-left: 0; }
.lit .lit-progress { height: 2px; background: var(--lit-line); position: relative; overflow: hidden; }
.lit .lit-progress > div { position: absolute; inset: 0 auto 0 0; background: var(--accent); transition: width 0.3s; }
.lit .lit-filters { display: flex; gap: 4px; flex-wrap: wrap; padding: 8px 16px; border-bottom: 1px solid var(--lit-line); align-items: center; }
.lit .lit-years { display: inline-flex; align-items: center; gap: 4px; margin-right: 10px; }
.lit .lit-year { width: 64px; font: inherit; color: var(--fg); background: var(--bg); border: 1px solid var(--lit-line); border-radius: 6px; padding: 2px 6px; }
.lit .lit-filters .lit-count { font-size: 10.5px; opacity: 0.75; margin-left: 4px; font-weight: 500; }
.lit .lit-body { flex: 1; min-height: 0; display: grid; grid-template-columns: minmax(280px, 38%) 1fr; }
.lit .lit-body.with-pdf { grid-template-columns: minmax(240px, 22%) minmax(300px, 1fr) minmax(380px, 1.3fr); }
.lit .lit-pdf { min-height: 0; min-width: 0; border-left: 1px solid var(--lit-line); display: flex; flex-direction: column; }
.lit .lit-pdf-host { flex: 1; min-height: 0; position: relative; }
@media (max-width: 1100px) { .lit .lit-body.with-pdf { grid-template-columns: minmax(220px, 30%) 1fr; grid-template-rows: 1fr 1fr; } .lit .lit-body.with-pdf .lit-list { grid-row: 1 / 3; } .lit .lit-pdf { border-left: 0; border-top: 1px solid var(--lit-line); } }
.lit .lit-list { overflow: auto; border-right: 1px solid var(--lit-line); }
.lit .lit-card { display: grid; gap: 4px; width: 100%; text-align: left; padding: 10px 14px; border: 0; border-bottom: 1px solid var(--lit-line); background: none; cursor: pointer; }
.lit .lit-card:hover { background: var(--bg-hover); }
.lit .lit-card.selected { background: var(--bg-selected); box-shadow: inset 3px 0 0 var(--accent); }
.lit .lit-card .lit-t { font-weight: 600; line-height: 1.35; }
.lit .lit-card .lit-by, .lit .lit-card .lit-facts { font-size: 11.5px; color: var(--muted); }
.lit .lit-card.pending .lit-t { color: var(--muted); }
.lit .lit-detail { overflow: auto; padding: 16px 22px 30px; }
.lit .lit-detail h1 { font-size: 17px; margin: 0 0 4px; line-height: 1.35; font-weight: 600; }
.lit .lit-detail h3 { font-size: 11.5px; text-transform: uppercase; letter-spacing: 0.05em; color: var(--muted); margin: 22px 0 8px; font-weight: 600; }
.lit .lit-detail .lit-head-meta { color: var(--muted); display: flex; gap: 10px; flex-wrap: wrap; align-items: baseline; }
.lit .lit-note { margin-top: 12px; padding: 8px 12px; border-radius: 6px; background: var(--lit-soft); color: var(--muted); display: flex; gap: 10px; align-items: center; flex-wrap: wrap; }
.lit .lit-finding { padding: 8px 0; border-bottom: 1px dashed var(--lit-line); }
.lit .lit-finding:last-child { border-bottom: 0; }
.lit .lit-finding-head { display: flex; gap: 8px; align-items: center; }
.lit .lit-finding-head .lit-what { font-weight: 600; }
.lit .lit-finding-head .lit-wrong { margin-left: auto; font-size: 11.5px; color: var(--muted); }
.lit .lit-finding.wrong .lit-what, .lit .lit-finding.wrong .lit-quote { text-decoration: line-through; opacity: 0.55; }
.lit .lit-facts-grid { display: grid; grid-template-columns: max-content 1fr; gap: 0 14px; }
.lit .lit-facts-grid > .lit-k { color: var(--muted); padding-top: 9px; }

/* The grid: papers down, databases across. */
.lit .lit-grid-wrap { flex: 1; min-height: 0; overflow: auto; }
.lit table.lit-grid { border-collapse: separate; border-spacing: 0; font-size: 12px; }
.lit .lit-grid th, .lit .lit-grid td { border-bottom: 1px solid var(--lit-line); padding: 4px 8px; background: var(--bg); }
.lit .lit-grid thead th { position: sticky; top: 0; z-index: 2; vertical-align: bottom; cursor: pointer; }
.lit .lit-grid thead th.db { writing-mode: vertical-rl; transform: rotate(180deg); white-space: nowrap; text-align: left; padding: 8px 4px; font-weight: 600; }
.lit .lit-grid th.paper, .lit .lit-grid td.paper { position: sticky; left: 0; z-index: 1; max-width: 340px; min-width: 240px; text-align: left; }
.lit .lit-grid thead th.paper { z-index: 3; }
.lit .lit-grid td.paper { white-space: nowrap; overflow: hidden; text-overflow: ellipsis; cursor: pointer; }
.lit .lit-grid td.paper:hover { color: var(--accent); }
.lit .lit-grid td.cell { text-align: center; width: 26px; }
.lit .lit-grid tr.totals td { font-weight: 600; color: var(--muted); position: sticky; bottom: 0; }
.lit .lit-dot { display: inline-block; width: 9px; height: 9px; border-radius: 50%; background: var(--fam-fg); }
.lit .lit-dot.ring { background: transparent; border: 1.5px solid var(--fam-fg); width: 7px; height: 7px; opacity: 0.7; }
.lit .lit-grid tbody tr:hover td { background: var(--bg-hover); }

/* The model's set-up (stage 2). */
.lit .lit-model-button { margin-left: 6px; }
.lit .lit-setup { padding: 18px 22px 30px; max-width: 760px; overflow: auto; display: grid; gap: 8px; align-content: start; }
.lit .lit-setup h2 { font-size: 15px; margin: 0; font-weight: 600; flex: 1; }
.lit .lit-setup h3 { font-size: 11.5px; text-transform: uppercase; letter-spacing: 0.05em; color: var(--muted); margin: 14px 0 0; font-weight: 600; }
.lit .lit-setup p { margin: 0; line-height: 1.5; }
.lit .lit-row { display: flex; gap: 10px; align-items: center; flex-wrap: wrap; }
.lit .lit-models { display: grid; gap: 6px; }
.lit .lit-model { border: 1px solid var(--lit-line); border-radius: 8px; padding: 8px 12px; display: grid; gap: 4px; }
.lit .lit-model.on { box-shadow: inset 3px 0 0 var(--accent); }
.lit .lit-model-head { display: flex; gap: 8px; align-items: baseline; flex-wrap: wrap; }
.lit .lit-tag { font-size: 11px; border: 1px solid var(--accent); color: var(--accent); border-radius: 4px; padding: 0 5px; }
.lit .lit-file { font-size: 11.5px; color: var(--muted); }
.lit .lit-form { display: grid; grid-template-columns: max-content minmax(200px, 360px); gap: 6px 12px; align-items: center; }
.lit .lit-form > button { grid-column: 2; justify-self: start; }
.lit .lit-field { display: contents; }
.lit .lit-form input, .lit .lit-form select { font: inherit; color: var(--fg); background: var(--bg); border: 1px solid var(--lit-line); border-radius: 6px; padding: 4px 8px; }
.lit .lit-error { color: var(--danger, #c0392b); }
.lit .lit-by-model { font-size: 11px; color: var(--accent); border: 1px solid var(--accent); border-radius: 4px; padding: 0 5px; white-space: nowrap; }

/* The line under a paper's title. */
.lit-line { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; font-size: 12px; }
.lit-line .lit-line-k { color: var(--muted); font-weight: 600; }

/* The dataset tab. */
.lit-panel { padding: 12px 14px; overflow: auto; height: 100%; box-sizing: border-box; display: grid; align-content: start; gap: 6px; font-size: 13px; color: var(--fg); }
.lit-panel h3 { font-size: 11.5px; text-transform: uppercase; letter-spacing: 0.05em; color: var(--muted); margin: 14px 0 4px; font-weight: 600; }
.lit-panel .lit-id { display: flex; gap: 8px; align-items: center; flex-wrap: wrap; }
.lit-panel .lit-paper { padding: 8px 0; border-bottom: 1px solid var(--border, rgba(127,127,127,0.25)); }
.lit-panel .lit-paper .lit-t { font-weight: 600; }
.lit-panel .lit-row { display: flex; justify-content: space-between; gap: 12px; padding: 2px 0; }
.lit-panel .lit-muted { color: var(--muted); }
@media (max-width: 760px) { .lit .lit-body { grid-template-columns: 1fr; } .lit .lit-list { max-height: 40vh; border-right: 0; border-bottom: 1px solid var(--lit-line); } }
`;
