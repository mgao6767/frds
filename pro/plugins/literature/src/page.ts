// Literature's page: the library of papers, each read by the literature model into a brief and
// grouped by facets (library.ts).

import type { PageContext, ViewerHandle } from "../../../../src/plugins/types.ts";
import { STYLES } from "./styles.ts";
import { fileName, h, message } from "./ui.ts";
import { words } from "./words.ts";
import { LIB_STYLES, mountLibrary } from "./library.ts";

/** The paper picked, as the tab keeps it (`lib:<id>`); a tab from before the library opens it. */
function picked(arg: string | null): number | null {
  return arg?.startsWith("lib:") ? Number(arg.slice(4)) || null : null;
}

export function tabTitle(arg: string | null, locale: string): string | null {
  const w = words(locale);
  return arg?.startsWith("paper:") ? `${w.title}: ${fileName(arg.slice(6))}` : w.title;
}

export function mountPage(element: HTMLElement, ctx: PageContext): ViewerHandle {
  const w = words(ctx.locale);
  const root = h("div", { class: "lit" });
  const setTheme = (t: "light" | "dark") => root.classList.toggle("dark", t === "dark");
  setTheme(ctx.theme());
  const stopTheme = ctx.onThemeChange(setTheme);
  element.replaceChildren(h("style", null, STYLES + LIB_STYLES), root);
  const keep = (id: number | null) => {
    const arg = id !== null ? `lib:${id}` : null;
    ctx.setArg(arg);
    ctx.setTitle(tabTitle(arg, ctx.locale) ?? w.title);
  };
  const lib = ctx.pro ? mountLibrary(ctx, picked(ctx.arg), keep) : null;
  keep(picked(ctx.arg));
  root.replaceChildren(lib ? lib.element : message(w.title, "frds Pro"));
  return {
    dispose() {
      lib?.dispose();
      stopTheme();
      root.remove();
    },
  };
}
