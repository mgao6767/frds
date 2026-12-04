// The styles the tab and the page share: one sheet, put in each view's own element.

export const STYLES = `
.uv { --uv-hot: #d1453b; --uv-warm: #e08a1e; --uv-mild: #c9a227; --uv-ok: #2f9e5f; --uv-card: var(--bg-alt, #f6f7f9);
  font-size: 12.5px; color: var(--fg); }
:root[data-theme="dark"] .uv, .uv.dark { --uv-hot: #f0675d; --uv-warm: #f0a54a; --uv-mild: #d8bd4e; --uv-ok: #4cc477; }
.uv button { font: inherit; color: inherit; }
.uv .uv-muted { color: var(--muted); }
.uv .uv-scope { margin-left: 6px; font-size: 11px; padding: 0 5px; border-radius: 8px; border: 1px solid var(--border, rgba(127,127,127,0.35)); color: var(--muted); white-space: nowrap; vertical-align: 1px; }
.uv .uv-ask { display: grid; gap: 8px; padding: 14px; border: 1px solid var(--border, rgba(127,127,127,0.3)); border-radius: 8px; background: var(--uv-card); }
.uv .uv-ask-title { font-weight: 600; }
.uv .uv-choices { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 4px; }
.uv .uv-choice { display: grid; gap: 2px; text-align: left; padding: 10px 12px; min-width: 200px; flex: 1; border-radius: 8px; border: 1px solid var(--border, rgba(127,127,127,0.35)); background: var(--bg, transparent); color: inherit; cursor: pointer; font: inherit; }
.uv .uv-choice:hover { border-color: var(--accent); }
.uv .uv-choice.primary { border-color: var(--accent); box-shadow: inset 0 0 0 1px var(--accent); }
.uv .uv-whole { display: flex; align-items: center; gap: 10px; flex-wrap: wrap; }
.uv .uv-whole.error { color: var(--uv-hot); }
.uv .uv-whole > button { flex: none; width: auto; }
.uv .uv-progress { flex: 1; min-width: 120px; height: 6px; border-radius: 3px; background: var(--uv-card); border: 1px solid var(--border, rgba(127,127,127,0.25)); overflow: hidden; }
.uv .uv-progress > span { display: block; height: 100%; background: var(--accent); transition: width 0.3s; }
.uv code.uv-var { font-family: var(--mono, ui-monospace, Consolas, monospace); font-size: 0.92em; padding: 0 0.3em; border-radius: 3px; background: var(--uv-card); border: 1px solid var(--border, rgba(127,127,127,0.25)); color: inherit; white-space: nowrap; text-transform: none; letter-spacing: normal; font-weight: 500; }
.uv .uv-link { background: none; border: 0; padding: 0; color: var(--accent); cursor: pointer; }
.uv .uv-link:hover { text-decoration: underline; }

/* Segmented choices. */
.uv .uv-seg { display: inline-flex; border: 1px solid var(--border); border-radius: 7px; overflow: hidden; background: var(--bg); flex-wrap: wrap; }
.uv .uv-seg button { border: 0; background: none; padding: 5px 11px; cursor: pointer; white-space: nowrap; border-right: 1px solid var(--border); }
.uv .uv-seg button:last-child { border-right: 0; }
.uv .uv-seg button:hover { background: var(--bg-hover); }
.uv .uv-seg button.on { background: var(--bg-selected); color: var(--fg); font-weight: 600; }

/* Chips. */
.uv .uv-chip { display: inline-flex; align-items: center; gap: 4px; padding: 2px 4px 2px 9px; border-radius: 999px; background: var(--bg-selected); font-weight: 600; }
.uv .uv-chip button { border: 0; background: none; cursor: pointer; padding: 0 5px; border-radius: 999px; color: var(--muted); }
.uv .uv-chip button:hover { background: var(--bg-hover); color: var(--fg); }
.uv .uv-tag { font-size: 11px; color: var(--muted); border: 1px solid var(--border); border-radius: 4px; padding: 0 4px; margin-left: 4px; font-weight: 400; }
.uv select { font: inherit; color: var(--fg); background: var(--bg); border: 1px solid var(--border); border-radius: 6px; padding: 4px 6px; max-width: 100%; }

/* Strength. */
.uv .uv-level { display: inline-block; min-width: 52px; text-align: center; padding: 1px 7px; border-radius: 999px; font-size: 11.5px; font-weight: 600; flex: none; }
.uv .uv-level.high { background: color-mix(in srgb, var(--uv-hot) 18%, transparent); color: var(--uv-hot); }
.uv .uv-level.medium { background: color-mix(in srgb, var(--uv-warm) 18%, transparent); color: var(--uv-warm); }
.uv .uv-level.low { background: var(--bg-hover); color: var(--muted); }
.uv .uv-warn { padding: 8px 12px; border-radius: 7px; background: color-mix(in srgb, var(--uv-warm) 14%, transparent); border: 1px solid color-mix(in srgb, var(--uv-warm) 45%, transparent); }
.uv .uv-legend { display: flex; gap: 12px; flex-wrap: wrap; color: var(--muted); font-size: 11.5px; margin: -2px 0 8px; }
.uv .uv-legend span { display: inline-flex; align-items: center; gap: 5px; }
.uv .uv-legend .uv-dot { margin-top: 0; }
.uv .uv-secondary { display: inline-flex; align-items: center; justify-content: center; gap: 6px; padding: 5px 12px; border-radius: 6px; border: 1px solid var(--border); background: var(--bg); color: var(--fg); cursor: pointer; font-weight: 600; }
.uv .uv-secondary:hover { border-color: var(--accent); color: var(--accent); }

/* Insights. */
.uv .uv-insights { list-style: none; margin: 0; padding: 0; display: grid; gap: 6px; }
.uv .uv-insights li { display: flex; gap: 9px; align-items: flex-start; padding: 8px 10px; border-radius: 7px; background: var(--uv-card); border: 1px solid transparent; line-height: 1.4; }
.uv .uv-dot { width: 8px; height: 8px; border-radius: 50%; margin-top: 5px; flex: none; }
.uv .uv-dot.w3 { background: var(--uv-hot); }
.uv .uv-dot.w2 { background: var(--uv-warm); }
.uv .uv-dot.w1 { background: var(--accent); }
.uv .uv-dot.ok { background: var(--uv-ok); }

/* Lists of findings. */
.uv .uv-find { list-style: none; margin: 0; padding: 0; }
.uv .uv-find li { padding: 7px 10px; border-bottom: 1px solid var(--border); cursor: pointer; display: grid; gap: 2px; }
.uv .uv-find li:hover, .uv .uv-find li:focus { background: var(--bg-hover); outline: none; }
.uv .uv-find .top { display: flex; align-items: center; gap: 8px; min-width: 0; }
.uv .uv-find .what { font-family: var(--mono, monospace); overflow: hidden; text-overflow: ellipsis; white-space: nowrap; flex: 1; min-width: 0; }
.uv .uv-find .where { color: var(--muted); white-space: nowrap; }
.uv .uv-find .why { color: var(--muted); line-height: 1.35; }

/* The tab beside the schema. */
.uv-panel { display: flex; flex-direction: column; min-height: 0; }
.uv-panel .uv-head { padding: 10px; display: grid; gap: 8px; border-bottom: 1px solid var(--border); }
.uv-panel .uv-status { color: var(--muted); line-height: 1.35; }
.uv-panel .uv-counts { display: grid; grid-template-columns: repeat(3, 1fr); gap: 6px; }
.uv-panel .uv-count { background: var(--uv-card); border-radius: 7px; padding: 6px 8px; cursor: pointer; border: 1px solid transparent; min-width: 0; text-align: left; }
.uv-panel .uv-count:hover { border-color: var(--border); }
.uv-panel .uv-count b { display: block; font-size: 17px; line-height: 1.2; }
.uv-panel .uv-count > span { color: var(--muted); font-size: 11px; display: flex; gap: 4px; align-items: center; line-height: 1.25; }
.uv-panel .uv-count .uv-dot { margin-top: 0; width: 6px; height: 6px; }
.uv-panel .uv-compare { display: grid; gap: 4px; }
.uv-panel .uv-compare select { width: 100%; }
.uv-panel .uv-section { padding: 10px 10px 4px; font-weight: 600; display: flex; justify-content: space-between; align-items: baseline; }
.uv-panel .uv-insights { padding: 0 10px; gap: 4px; }
.uv-panel .uv-insights li { padding: 6px 8px; }
.uv-panel .uv-secondary { width: 100%; }
.uv-panel .uv-legend { padding: 0 10px; }
.uv-panel .uv-pad { padding: 0 10px; }
.uv-panel .uv-issue-head { padding: 6px 8px; }

/* The page of its own. */
.uv-page { max-width: 1240px; margin: 0 auto; padding: 22px 28px 40px; display: grid; gap: 18px; }
.uv-page h1 { font-size: 20px; margin: 0; display: flex; gap: 10px; align-items: baseline; flex-wrap: wrap; }
.uv-page h1 .uv-muted { font-weight: 400; font-size: 14px; }
.uv-page h2 { font-size: 13px; margin: 0 0 8px; text-transform: uppercase; letter-spacing: 0.04em; color: var(--muted); font-weight: 600; }
.uv-page .uv-status { color: var(--muted); }
.uv-page .uv-card { background: var(--bg); border: 1px solid var(--border); border-radius: 10px; padding: 14px 16px; }
.uv-page .uv-controls { display: grid; grid-template-columns: max-content 1fr; gap: 12px 18px; align-items: center; }
.uv-page .uv-controls > .lbl { color: var(--muted); }
.uv-page .uv-controls .ctl { display: flex; gap: 8px; align-items: center; flex-wrap: wrap; min-width: 0; }
.uv-page .uv-controls .note { grid-column: 2; color: var(--muted); margin-top: -6px; }
.uv-page .uv-picks { display: grid; grid-template-columns: repeat(auto-fill, minmax(170px, 1fr)); gap: 4px 12px; grid-column: 1 / -1; padding: 10px; background: var(--uv-card); border-radius: 8px; }
.uv-page .uv-picks { grid-template-columns: repeat(auto-fill, minmax(260px, 1fr)); }
.uv-page .uv-picks-note { grid-column: 1 / -1; margin-bottom: 4px; }
.uv-page .uv-rules { grid-template-columns: repeat(auto-fill, minmax(300px, 1fr)); align-items: start; gap: 12px 20px; }
.uv-page .uv-rule-group { display: grid; gap: 3px; align-content: start; }
.uv-page .uv-rule-group-name { font-weight: 600; margin-bottom: 2px; }
.uv-page .uv-rule { display: flex; gap: 6px; align-items: baseline; flex-wrap: wrap; cursor: pointer; }
.uv-page .uv-rule.skipped { color: var(--muted); cursor: default; }
.uv-page .uv-pick { display: flex; gap: 6px; align-items: center; min-width: 0; flex-wrap: wrap; }
.uv-page .uv-pick-why { flex-basis: 100%; padding-left: 22px; margin-top: -3px; font-size: 11px; color: var(--muted); }
.uv-page .uv-pick-name { flex: 1; min-width: 0; overflow: hidden; white-space: nowrap; text-overflow: ellipsis; }
.uv-page .uv-pick select { font-size: 12px; padding: 2px 4px; }
.uv-page .uv-pick select.set { border-color: var(--accent); }
.uv-page .uv-status-line { display: flex; gap: 12px; align-items: baseline; flex-wrap: wrap; }
.uv-page .uv-stats { display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; }
.uv-page .uv-stat { text-align: left; background: var(--bg); border: 1px solid var(--border); border-radius: 10px; padding: 12px 14px; cursor: pointer; display: grid; gap: 2px; }
.uv-page .uv-stat:hover { border-color: var(--accent); }
.uv-page .uv-stat.on { border-color: var(--accent); box-shadow: 0 0 0 1px var(--accent) inset; }
.uv-page .uv-stat b { font-size: 26px; line-height: 1.1; font-weight: 650; }
.uv-page .uv-stat b.zero { color: var(--uv-ok); }
.uv-page .uv-stat b.none { color: var(--muted); font-size: 18px; font-weight: 500; line-height: 1.6; }
.uv-page .uv-stat .t { font-weight: 600; }
.uv-page .uv-stat .s { color: var(--muted); font-size: 12px; }
.uv-page .uv-two { display: grid; grid-template-columns: 1fr 1fr; gap: 12px; align-items: start; }
.uv-page .uv-two.one { grid-template-columns: 1fr; }
.uv-page .uv-top { display: grid; gap: 6px; }
.uv-page .uv-bars { display: grid; gap: 3px; }
.uv-page .uv-bar { display: grid; grid-template-columns: minmax(70px, 38%) 1fr max-content; gap: 8px; align-items: center; padding: 3px 6px; border-radius: 5px; cursor: pointer; border: 0; background: none; text-align: left; }
.uv-page .uv-bar:hover, .uv-page .uv-bar.on { background: var(--bg-hover); }
.uv-page .uv-bar .n { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.uv-page .uv-bar .b { height: 8px; border-radius: 4px; background: var(--bg-hover); overflow: hidden; }
.uv-page .uv-bar .b > span { display: block; height: 100%; background: var(--uv-warm); border-radius: 4px; }
.uv-page .uv-bar .c { color: var(--muted); font-variant-numeric: tabular-nums; }
.uv-page .uv-tabs { display: flex; gap: 2px; border-bottom: 1px solid var(--border); align-items: flex-end; flex-wrap: wrap; }
.uv-page .uv-tabs > button { border: 0; background: none; padding: 7px 12px; cursor: pointer; border-bottom: 2px solid transparent; margin-bottom: -1px; color: var(--muted); }
.uv-page .uv-tabs > button.on { color: var(--fg); border-bottom-color: var(--accent); font-weight: 600; }
.uv-page .uv-tabs .uv-filter { margin-left: auto; margin-bottom: 5px; }
.uv-page table { width: 100%; border-collapse: collapse; }
.uv-page th { text-align: left; font-weight: 600; color: var(--muted); padding: 6px 8px; border-bottom: 1px solid var(--border); white-space: nowrap; }
.uv-page td { padding: 7px 8px; border-bottom: 1px solid var(--border); vertical-align: top; }
.uv-page tbody tr { cursor: pointer; }
.uv-page tbody tr:hover { background: var(--bg-hover); }
.uv-page td.mono { font-family: var(--mono, monospace); white-space: nowrap; }
.uv-page td.num { text-align: right; font-variant-numeric: tabular-nums; white-space: nowrap; color: var(--muted); }
.uv-page td.row { font-variant-numeric: tabular-nums; white-space: nowrap; color: var(--accent); }
.uv-page tbody tr:hover td.row { text-decoration: underline; }
.uv-page .uv-info { cursor: help; }
.uv-page td.why { color: var(--muted); }
.uv-page .uv-shares { display: flex; height: 8px; border-radius: 4px; overflow: hidden; width: 140px; background: var(--bg-hover); margin-top: 4px; }
.uv-page .uv-shares > span:nth-child(1) { background: var(--uv-hot); }
.uv-page .uv-shares > span:nth-child(2) { background: var(--uv-warm); }
.uv-page .uv-shares > span:nth-child(3) { background: var(--uv-mild); }
.uv-page .uv-cells { display: flex; gap: 4px; flex-wrap: wrap; }
.uv-page .uv-cells span { font-family: var(--mono, monospace); background: var(--uv-card); border-radius: 4px; padding: 1px 6px; }
.uv-page .uv-more { margin-top: 10px; }
.uv-page .uv-empty { padding: 18px 8px; color: var(--muted); }
@media (max-width: 900px) { .uv-page .uv-stats { grid-template-columns: repeat(2, 1fr); } .uv-page .uv-two { grid-template-columns: 1fr; } }
.uv .uv-summary { display: grid; gap: 2px; line-height: 1.45; }
.uv .uv-summary .lead { font-size: 15px; color: var(--fg); }
.uv .uv-summary .more { color: var(--muted); }
.uv .uv-fine { color: var(--muted); line-height: 1.45; padding-left: 1.3em; text-indent: -1.3em; }
.uv .uv-fine::before { content: "✓"; color: var(--uv-ok); font-weight: 600; display: inline-block; width: 1.3em; text-indent: 0; }
.uv .uv-issues { list-style: none; margin: 0; padding: 0; display: grid; gap: 6px; }
.uv .uv-context { margin-top: 10px; }
.uv-page .uv-remembered { grid-column: 1 / -1; }
.uv .uv-dismiss { display: flex; gap: 10px; align-items: baseline; margin-top: 6px; }
.uv .uv-scope.uv-new { color: var(--uv-ok); border-color: currentColor; }
.uv .uv-since { color: var(--muted); line-height: 1.45; }
.uv .uv-fix { margin-top: 8px; display: grid; gap: 6px; }
.uv .uv-seg.small button { padding: 2px 9px; font-size: 12px; }
.uv .uv-fix-head { display: flex; gap: 8px; align-items: center; flex-wrap: wrap; }
.uv .uv-fix-code { margin: 0; padding: 8px 10px; border-radius: 6px; background: var(--uv-card); font-family: var(--mono, ui-monospace, monospace); font-size: 12px; white-space: pre-wrap; word-break: break-word; }
.uv-page .uv-card-head { display: flex; align-items: center; justify-content: space-between; gap: 12px; }
.uv-page .uv-card-head h2 { margin: 0; }
.uv .uv-context > summary { cursor: pointer; color: var(--muted, #888); padding: 4px 2px; font-size: 0.95em; }
.uv .uv-context[open] > summary { margin-bottom: 6px; }
.uv .uv-issue { border-radius: 8px; background: var(--uv-card); border: 1px solid transparent; }
.uv .uv-issue.open { border-color: var(--border); background: var(--bg); }
.uv .uv-issue-head { display: flex; gap: 9px; align-items: flex-start; width: 100%; text-align: left; border: 0; background: none; padding: 8px 10px; cursor: pointer; line-height: 1.4; }
.uv .uv-issue-head:hover { background: var(--bg-hover); border-radius: 8px; }
.uv .uv-issue-head .go { margin-left: auto; color: var(--accent); padding-left: 8px; }
.uv .uv-issue-text { flex: 1; min-width: 0; }
.uv .uv-issue-body { padding: 2px 12px 12px 27px; display: grid; gap: 8px; }
.uv .uv-next { color: var(--fg); }
.uv .uv-next::before { content: "→ "; color: var(--accent); }
.uv .uv-examples { display: flex; gap: 6px; flex-wrap: wrap; align-items: center; }
.uv .uv-rowlink { border: 1px solid var(--border); background: var(--bg); border-radius: 5px; padding: 1px 7px; cursor: pointer; color: var(--accent); font-variant-numeric: tabular-nums; }
.uv .uv-rowlink:hover { border-color: var(--accent); }
.uv .uv-cond { display: flex; gap: 8px; align-items: center; flex-wrap: wrap; }
.uv .uv-cond code { font-family: var(--mono, monospace); background: var(--uv-card); border-radius: 5px; padding: 3px 7px; overflow-wrap: anywhere; max-width: 100%; }
.uv .uv-secondary.small { padding: 2px 9px; font-weight: 500; font-size: 12px; }
`;
