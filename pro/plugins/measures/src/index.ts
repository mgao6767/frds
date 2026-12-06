// Measures: a reference book of the measures empirical finance builds from
// Compustat and CRSP, each with its definition, sources and code in five
// languages, written for the project's own files. The entries are the files
// of pro/measures; the app tells which of the project's datasets come from
// which database (src-tauri/src/commands/measures.rs). Nothing is written
// to the project: the code is shown, to copy.

import type { PluginApi } from "../../../../src/plugins/types.ts";
import { mountPage } from "./page.ts";
import { mountPanel } from "./panel.ts";
import { words } from "./words.ts";

export function activate(api: PluginApi) {
  const en = words(undefined);
  const zh = words("zh-CN");
  api.registerPage?.({
    id: "measures",
    title: en.title,
    titles: { "zh-CN": zh.title },
    glyph: "∑",
    hint: en.hint,
    hints: { "zh-CN": zh.hint },
    tabTitle: (_arg, locale) => words(locale).title,
    mount: (element, ctx) => mountPage(element, ctx),
  });
  api.registerDatasetPanel?.({ id: "measures", title: en.panel, titles: { "zh-CN": zh.panel }, mount: (element, ctx) => mountPanel(element, ctx) });
}
