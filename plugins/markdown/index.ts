// Markdown files, formatted.

import type { PluginApi } from "../../src/plugins/types";
import { el, markdown, markWords, PROSE_CSS, style } from "../shared/dom";

export function activate(api: PluginApi) {
  api.registerViewer({
    id: "frds.markdown",
    title: "Markdown",
    extensions: ["md", "markdown"],
    async mount(element, _file, ctx) {
      style("frds-prose", PROSE_CSS);
      const root = el("div", "fx-prose");
      root.style.cssText = "position:absolute;inset:0;overflow:auto";
      root.append(markdown(ctx, await ctx.readText()));
      element.append(root);
      markWords(root, ctx.find ?? []);
      return { dispose: () => root.remove(), setFind: (words) => markWords(root, words) };
    },
  });
}
