// Compare: what changed between two versions of a script, a LaTeX source or
// a Word document, in a tab of its own opened from the file's menu. The
// files are read and compared by frds's Rust engine (pro/compare).

import type { PluginApi } from "../../../../src/plugins/types.ts";
import { EXTENSIONS, mountPage, tabTitle } from "./page.ts";
import { words } from "./words.ts";

export function activate(api: PluginApi) {
  api.registerFilePage?.({
    id: "compare",
    title: words(undefined).title,
    titles: { "zh-CN": words("zh-CN").title },
    command: words(undefined).command,
    commands: { "zh-CN": words("zh-CN").command },
    extensions: EXTENSIONS,
    tabTitle: (file, arg, locale) => tabTitle(file.name, arg, words(locale)),
    mount: (element, ctx) => mountPage(element, ctx),
  });
}
