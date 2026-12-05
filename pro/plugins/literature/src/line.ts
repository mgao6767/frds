// The line under a paper's title, when it is in a literature folder: the
// databases it uses (each opens the paper where it says so), its sample
// period and frequency, and the way to the details.

import type { PaperInfoContext, ViewerHandle } from "../../../../src/plugins/types.ts";
import { STYLES } from "./styles.ts";
import { dbChip, h, periodText, phrase, type PaperDetail } from "./ui.ts";
import { words } from "./words.ts";

export async function mountLine(element: HTMLElement, ctx: PaperInfoContext): Promise<ViewerHandle> {
  const w = words(ctx.locale);
  const root = h("div", { class: "lit-line" });
  const setTheme = (t: "light" | "dark") => root.classList.toggle("dark", t === "dark");
  setTheme(ctx.theme());
  const stopTheme = ctx.onThemeChange(setTheme);
  const done = { dispose: () => (stopTheme(), element.replaceChildren()) };
  if (!ctx.pro) return done;
  let d: PaperDetail;
  try {
    d = await ctx.pro.invoke<PaperDetail>("pro_literature_paper", { path: ctx.path });
  } catch {
    // Not in a literature folder: nothing to add.
    return done;
  }
  const f = d.findings;
  const wrong = new Set(d.wrong);
  const used = (f?.databases ?? []).filter((x) => x.use === "used" && !wrong.has(`db:${x.id}`));
  const facts = [f?.period && !wrong.has("period") ? periodText([f.period.from, f.period.to]) : null, f?.frequency && !wrong.has("frequency") ? f.frequency.label : null].filter(Boolean).join(" · ");
  const parts: (HTMLElement | null)[] = [
    h("span", { class: "lit-line-k" }, `${w.data}:`),
    d.row.pending ? h("span", { class: "lit-muted" }, w.pending) : null,
    ...used.map((x) => dbChip(x, { title: x.name, onClick: x.evidence[0] ? () => ctx.showInPaper(x.evidence[0].page, phrase(x.evidence[0].sentence)) : undefined })),
    facts ? h("span", { class: "lit-muted" }, facts) : null,
    !d.row.pending && !used.length && !facts ? h("span", { class: "lit-muted" }, d.row.scanned ? w.scanned : "—") : null,
    h("button", { class: "lit-link", type: "button", onclick: () => ctx.openPage("literature", `paper:${ctx.path}`) }, w.details),
  ];
  root.append(...parts.filter((x): x is HTMLElement => x !== null));
  element.replaceChildren(h("style", null, STYLES), root);
  return done;
}
