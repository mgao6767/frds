// Databases: a remote database browsed and queried read only, in a tab of its own from the
// toolbar; its connections in Settings ▸ Databases. The connections are made by frds's Rust
// side (pro/connect).

import type { PluginApi } from "../../../../src/plugins/types.ts";
import { mountDatabases, tabTitle } from "./page.ts";
import { mountSettings } from "./settings.ts";
import { words } from "./words.ts";

export function activate(api: PluginApi) {
  api.registerPage?.({
    id: "databases",
    title: words(undefined).title,
    titles: { "zh-CN": words("zh-CN").title },
    glyph: "⛁",
    hint: words(undefined).hint,
    hints: { "zh-CN": words("zh-CN").hint },
    tabTitle: (arg, locale) => tabTitle(arg, words(locale)),
    mount: (element, ctx) => mountDatabases(element, ctx),
    settings: { mount: (element, ctx) => mountSettings(element, ctx) },
  });
}
