// Markdown files, formatted. Quarto (.qmd) and R Markdown (.Rmd) documents
// are shown the same way, with their code chunks as code: running them
// needs Quarto or R, which frds never starts.

import type { PluginApi } from "../../src/plugins/types";
import { el, literate, markdown, markWords, PROSE_CSS, style } from "../shared/dom";
import { type Words, wordsFor } from "../shared/words";

const WORDS: Words<{ notRun: (tool: string) => string }> = {
  en: { notRun: (tool) => `The code chunks are shown, not run: ${tool} would run them and add their results.` },
  "zh-CN": { notRun: (tool) => `代码块仅作展示，未运行：${tool} 会运行它们并插入结果。` },
};

export function activate(api: PluginApi) {
  api.registerViewer({
    id: "frds.markdown",
    title: "Markdown",
    extensions: ["md", "markdown", "qmd", "rmd"],
    async mount(element, file, ctx) {
      style("frds-prose", PROSE_CSS);
      const root = el("div", "fx-prose");
      root.style.cssText = "position:absolute;inset:0;overflow:auto";
      const source = await ctx.readText();
      if (file.ext === "qmd" || file.ext === "rmd") {
        const { body, front } = literate(source);
        root.append(el("div", "fx-notice", wordsFor(ctx, WORDS).notRun(file.ext === "qmd" ? "Quarto" : "R Markdown")));
        if (front && (front.title || front.byline.length)) {
          const head = el("header", "fx-front");
          if (front.title) head.append(el("h1", undefined, front.title));
          if (front.subtitle) head.append(el("p", "fx-subtitle fx-muted", front.subtitle));
          if (front.byline.length) head.append(el("p", "fx-muted", front.byline.join(" · ")));
          root.append(head);
        }
        root.append(markdown(ctx, body));
      } else {
        root.append(markdown(ctx, source));
      }
      element.append(root);
      markWords(root, ctx.find ?? []);
      return { dispose: () => root.remove(), setFind: (words) => markWords(root, words) };
    },
  });
}
