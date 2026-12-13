// Literature: what data the papers in a project's literature folders use,
// read from their PDFs on this computer by frds's Rust engine
// (pro/literature, run in src-tauri/src/literature.rs).

import type { PluginApi } from "../../../../src/plugins/types.ts";
import { mountLine } from "./line.ts";
import { mountPage, mountSettings, tabTitle } from "./page.ts";
import { mountPanel } from "./panel.ts";
import { words } from "./words.ts";

export function activate(api: PluginApi) {
  const en = words(undefined);
  const zh = words("zh-CN");
  // A folder of papers is marked from its menu in the side bar.
  api.registerFolderRole?.({ id: "literature", title: en.role, titles: { "zh-CN": zh.role }, glyph: "📖" });
  api.registerPage?.({
    id: "literature",
    title: en.title,
    titles: { "zh-CN": zh.title },
    glyph: "📖",
    hint: en.hint,
    hints: { "zh-CN": zh.hint },
    tabTitle: (arg, locale) => tabTitle(arg, locale),
    mount: (element, ctx) => mountPage(element, ctx),
    settings: { mount: (element, ctx) => mountSettings(element, ctx) },
  });
  api.registerPaperInfo?.({ id: "data", mount: (element, ctx) => mountLine(element, ctx) });
  api.registerDatasetPanel?.({ id: "literature", title: en.panel, titles: { "zh-CN": zh.panel }, mount: (element, ctx) => mountPanel(element, ctx) });
}
