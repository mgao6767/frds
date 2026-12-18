// The frame's styles: the Sidebar beside the editor and its results. Each part adds its own.

export const STYLES = `
.dbs { --dbs-line: var(--border, rgba(127,127,127,0.3)); display: grid; grid-template-columns: var(--dbs-side, 280px) 1fr;
  height: 100%; min-height: 0; font-size: 13px; color: var(--fg); background: var(--bg); }
.dbs button { font: inherit; }
.dbs [hidden] { display: none !important; }
.dbs > .dbs-side-host { border-right: 1px solid var(--dbs-line); min-height: 0; min-width: 0; display: flex; flex-direction: column; }
.dbs > .dbs-main-host { min-height: 0; min-width: 0; display: flex; flex-direction: column; }
/* No connection yet: what the page does, and the form for the first, scrolled when the window is short. */
.dbs.dbs-empty { display: block; overflow: auto; }
.dbs .dbs-empty-box { box-sizing: border-box; max-width: 640px; margin: 0 auto; padding: 32px 24px 24px; display: grid; gap: 8px; }
.dbs .dbs-empty-box h2 { font-size: 15px; margin: 0; font-weight: 600; }
.dbs .dbs-empty-box p { margin: 0; color: var(--muted); line-height: 1.5; }
.dbs .dbs-empty-box .dbs-settings { padding: 8px 0 0; }
@media (max-width: 760px) { .dbs { grid-template-columns: 1fr; grid-template-rows: 40vh 1fr; } .dbs > .dbs-side-host { border-right: 0; border-bottom: 1px solid var(--dbs-line); } }
`;
