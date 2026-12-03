// Data check: a tab beside the schema of a dataset in frds, and a page of
// its own with every setting and the full lists. Both show one check of the
// dataset (session.ts), run by frds's Rust engine (pro/engine).

import type { PluginApi } from "../../../../src/plugins/types.ts";
import { mountPage } from "./page.ts";
import { mountPanel } from "./panel.ts";
import { words } from "./words.ts";

export function activate(api: PluginApi) {
  api.registerDatasetPanel?.({
    id: "unusual",
    title: words(undefined).title,
    titles: { "zh-CN": words("zh-CN").title },
    mount: (element, ctx) => mountPanel(element, ctx),
  });
  api.registerDatasetPage?.({
    id: "analysis",
    title: words(undefined).title,
    titles: { "zh-CN": words("zh-CN").title },
    mount: (element, ctx) => mountPage(element, ctx),
  });
}
