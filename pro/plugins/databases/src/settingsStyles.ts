// The connections' styles. The rows are frds's own Settings rows (.setting, .setting-text,
// .setting-control in shell.css); these only size the controls alike and lay out the rest.

export const SETTINGS_STYLES = `
.dbs-settings { --dbs-wide: 240px; --dbs-narrow: 80px; padding: 16px; font-size: 13px; color: var(--fg); }
.dbs-settings [hidden] { display: none !important; }

.dbs-settings .settings-section { margin: 0 0 18px; }
.dbs-settings .settings-section:last-child { margin-bottom: 0; }
.dbs-settings .setting-text { flex: 1 1 auto; min-width: 0; overflow-wrap: anywhere; }
.dbs-settings .setting-control { flex: none; }

/* Two widths of control: one for text and choices (wide enough for "Verify certificate (verify-full)"), a narrow one for numbers. */
.dbs-settings .setting-control input:not([type="checkbox"]),
.dbs-settings .setting-control select { width: var(--dbs-wide); min-width: 0; }
.dbs-settings .setting-control input.dbs-narrow { width: var(--dbs-narrow); text-align: right; }
.dbs-settings .setting-control input.dbs-bad { border-color: var(--error); }
.dbs-settings .dbs-problem { color: var(--error); }
/* A line across a row (Host's), under its label and control: from the label edge to the control edge. */
.dbs-settings .setting.dbs-noted { flex-wrap: wrap; row-gap: 2px; }
.dbs-settings .dbs-note { flex: 1 0 100%; margin-top: 0; line-height: 1.4; }
.dbs-settings .dbs-ok { color: var(--fg); }

/* The list of connections. */
.dbs-settings .dbs-item { cursor: pointer; }
.dbs-settings .dbs-item:hover { background: var(--bg-hover); }
.dbs-settings .dbs-item:focus-visible { outline: 2px solid color-mix(in srgb, var(--accent) 45%, transparent); outline-offset: -2px; }
.dbs-settings .dbs-item-name { font-weight: 600; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.dbs-settings .dbs-item-where { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.dbs-settings .dbs-item .setting-hint { display: flex; flex-wrap: wrap; gap: 0 6px; }
.dbs-settings .dbs-nopass::before { content: "·"; margin-right: 6px; }
.dbs-settings .dbs-nopass { color: var(--fg); }
.dbs-settings .dbs-empty { line-height: 1.5; }
/* Buttons under a card end where its controls do (its border and padding in). */
.dbs-settings .dbs-after { display: flex; justify-content: flex-end; margin-top: 10px; padding: 0 17px; }

/* The form. */
.dbs-settings .dbs-head { display: flex; align-items: center; gap: 10px; margin: 0 0 12px; min-width: 0; }
.dbs-settings .dbs-back { background: none; border: 0; color: var(--accent); padding: 2px 4px; margin-left: -4px; }
.dbs-settings .dbs-back:hover { text-decoration: underline; background: none; }
.dbs-settings .dbs-title { font-weight: 600; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.dbs-settings .dbs-warn { color: var(--error); font-size: 12px; line-height: 1.5; }
.dbs-settings .dbs-actions { display: flex; align-items: center; flex-wrap: wrap; gap: 8px; margin-top: 10px; padding: 0 17px; }
.dbs-settings .dbs-status { flex: 1 1 160px; min-width: 0; font-size: 12px; line-height: 1.4; overflow-wrap: anywhere; }
.dbs-settings .dbs-saved { font-size: 12px; }
.dbs-settings .dbs-actions button.primary { padding: 4px 14px; }
.dbs-settings .setting-control .dbs-remove.sure { border-color: var(--error); color: var(--error); }
`;
