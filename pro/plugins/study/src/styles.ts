// The plan view's styles, from the app's colours so they follow the light and dark themes.

export const STYLES = `
.sp { --sp-line: var(--border, rgba(127,127,127,0.3)); --sp-soft: var(--bg-alt, rgba(127,127,127,0.07));
  --sp-ok: #15803d; --sp-warn: #b45309;
  --k-load: #2563eb; --k-restrict: #7c3aed; --k-construct: #0d9488; --k-select: #475569; --k-aggregate: #9333ea; --k-annotate: #0369a1; --k-winsorise: #0891b2; --k-merge: #c2410c; --k-regress: #be185d; --k-summarize: #4d7c0f;
  --k-filter: #7c3aed; --k-derive: #0d9488; --k-join: #c2410c; --k-append: #b45309; --k-reshape: #0e7490; --k-estimate: #be185d; --k-table: #4d7c0f;
  position: absolute; inset: 0; overflow: auto; color: var(--fg); background: var(--bg); font-size: 13px; line-height: 1.5; }
.sp.dark { --sp-ok: #86efac; --sp-warn: #fbbf24;
  --k-load: #93c5fd; --k-restrict: #c4b5fd; --k-construct: #5eead4; --k-select: #cbd5e1; --k-aggregate: #d8b4fe; --k-annotate: #7dd3fc; --k-winsorise: #67e8f9; --k-merge: #fdba74; --k-regress: #f9a8d4; --k-summarize: #bef264;
  --k-filter: #c4b5fd; --k-derive: #5eead4; --k-join: #fdba74; --k-append: #fcd34d; --k-reshape: #67e8f9; --k-estimate: #f9a8d4; --k-table: #bef264; }
.sp button { font: inherit; color: inherit; }
.sp a, .sp .sp-link { color: var(--accent); cursor: pointer; text-decoration: none; background: none; border: 0; padding: 0; }
.sp a:hover, .sp .sp-link:hover { text-decoration: underline; }
.sp code, .sp .sp-col { font-family: var(--mono, ui-monospace, "Cascadia Mono", Consolas, monospace); font-size: 12px; }
.sp-wrap { max-width: 860px; margin: 0 auto; padding: 24px 28px 48px; }

.sp-head { border-bottom: 1px solid var(--sp-line); padding-bottom: 14px; margin-bottom: 18px; }
.sp-kicker { text-transform: uppercase; letter-spacing: 0.06em; font-size: 11px; color: var(--muted); font-weight: 600; }
.sp-head h1 { margin: 2px 0 6px; font-size: 22px; font-weight: 650; }
.sp-meta { color: var(--muted); display: flex; flex-wrap: wrap; gap: 6px; align-items: baseline; }
.sp-status { margin-top: 10px; padding: 8px 12px; border-radius: 6px; background: var(--sp-soft); display: flex; gap: 8px; align-items: baseline; }
.sp-status .sp-dot { width: 8px; height: 8px; border-radius: 50%; flex: none; transform: translateY(-1px); }
.sp-status.ok .sp-dot { background: var(--sp-ok); }
.sp-status.warn .sp-dot { background: var(--sp-warn); }
.sp-note { color: var(--muted); margin-top: 8px; }
.sp-tabs { display: inline-flex; border: 1px solid var(--sp-line); border-radius: 6px; overflow: hidden; margin-top: 12px; }
.sp-tabs button { background: none; border: 0; padding: 3px 12px; cursor: pointer; }
.sp-tabs button.on { background: var(--bg-selected); font-weight: 600; }

.sp-steps { list-style: none; margin: 0; padding: 0; }
.sp-step { display: grid; grid-template-columns: 34px 1fr; gap: 10px; }
.sp-rail { display: flex; flex-direction: column; align-items: center; }
.sp-num { width: 24px; height: 24px; border-radius: 50%; display: grid; place-items: center; font-size: 11px; font-weight: 700;
  color: var(--bg); background: var(--kind); flex: none; margin-top: 10px; }
.sp-rail::after { content: ""; flex: 1; width: 2px; background: var(--sp-line); margin: 4px 0 -6px; }
.sp-step:last-child .sp-rail::after { display: none; }
.sp-card { border: 1px solid var(--sp-line); border-left: 3px solid var(--kind); border-radius: 8px; padding: 10px 14px 12px; margin-bottom: 14px; background: var(--bg); }
.sp-card.flash { box-shadow: 0 0 0 2px var(--accent); transition: box-shadow 0.2s; }
.sp-card-head { display: flex; align-items: baseline; gap: 8px; flex-wrap: wrap; margin-bottom: 6px; }
.sp-kind { font-size: 11px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.05em; color: var(--kind); }
.sp-id { font-weight: 600; }
.sp-from { color: var(--muted); }
.sp-state { margin-left: auto; font-size: 11px; color: var(--muted); white-space: nowrap; }
.sp-state.changed, .sp-state.missing { color: var(--sp-warn); font-weight: 600; }
.sp-state.same::before { content: "✓ "; color: var(--sp-ok); }
.sp-body p { margin: 4px 0; }
.sp-chips { display: flex; flex-wrap: wrap; gap: 6px; margin: 4px 0; }
.sp-chip { border: 1px solid var(--sp-line); border-radius: 999px; padding: 0 8px; font-size: 12px; background: var(--sp-soft); }
.sp-chip b { font-weight: 600; color: var(--muted); margin-right: 4px; }
.sp-conds { margin: 4px 0 4px 2px; padding-left: 18px; }
.sp-conds li { margin: 2px 0; }
.sp-op { color: var(--muted); padding: 0 3px; }
.sp-str { color: var(--number, #a16207); }
.sp-math { display: grid; gap: 10px; background: var(--sp-soft); border-radius: 6px; padding: 10px 14px; margin: 6px 0; overflow-x: auto; }
.sp-eq { padding-left: 1.5em; text-indent: -1.5em; line-height: 2.2; }
.sp-eq .katex { font-size: 1.08em; text-indent: 0; }
.sp-eq[title] { cursor: help; }
.sp-why { font-style: italic; color: var(--muted); }
.sp-grid { border-collapse: collapse; margin: 6px 0; font-size: 12px; }
.sp-grid th, .sp-grid td { padding: 3px 12px; border-bottom: 1px solid var(--sp-line); text-align: center; }
.sp-grid th:first-child, .sp-grid td:first-child { text-align: left; color: var(--muted); }
.sp-text { margin: 0; padding: 14px 16px; border: 1px solid var(--sp-line); border-radius: 8px; background: var(--sp-soft);
  font-family: var(--mono, ui-monospace, "Cascadia Mono", Consolas, monospace); font-size: 12px; white-space: pre; overflow: auto; }
`;
