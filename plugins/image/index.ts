// Images, fitted to the window or at full size. SVG files are shown as
// images, so any scripts inside them do not run.

import type { PluginApi } from "../../src/plugins/types";
import { type Words, wordsFor } from "../shared/words";

const TYPES: Record<string, string> = {
  png: "image/png",
  jpg: "image/jpeg",
  jpeg: "image/jpeg",
  gif: "image/gif",
  webp: "image/webp",
  bmp: "image/bmp",
  svg: "image/svg+xml",
  ico: "image/x-icon",
};

const WORDS: Words<{ actualSize: string; fit: string }> = {
  en: { actualSize: "Actual size", fit: "Fit to window" },
  "zh-CN": { actualSize: "实际大小", fit: "适合窗口" },
};

export function activate(api: PluginApi) {
  api.registerViewer({
    id: "frds.image",
    title: "Image",
    extensions: Object.keys(TYPES),
    async mount(element, file, ctx) {
      const bytes = await ctx.readBytes();
      const url = URL.createObjectURL(new Blob([bytes], { type: TYPES[file.ext] ?? "application/octet-stream" }));
      const root = document.createElement("div");
      root.style.cssText = "position:absolute;inset:0;display:flex;flex-direction:column;background:var(--bg-alt)";
      const bar = document.createElement("div");
      bar.style.cssText = "display:flex;gap:8px;align-items:center;padding:4px 8px;border-bottom:1px solid var(--border);color:var(--muted)";
      const toggle = document.createElement("button");
      const info = document.createElement("span");
      bar.append(toggle, info);
      const stage = document.createElement("div");
      stage.style.cssText = "flex:1;overflow:auto;display:flex;align-items:center;justify-content:center;padding:12px";
      const img = document.createElement("img");
      img.alt = file.name;
      img.src = url;
      // A checkerboard shows transparency.
      img.style.cssText =
        "background:repeating-conic-gradient(#8882 0 25%,transparent 0 50%) 0 0/16px 16px;box-shadow:0 1px 4px #0003";
      const w = wordsFor(ctx, WORDS);
      let fit = true;
      const apply = () => {
        img.style.maxWidth = fit ? "100%" : "none";
        img.style.maxHeight = fit ? "100%" : "none";
        stage.style.alignItems = fit ? "center" : "flex-start";
        stage.style.justifyContent = fit ? "center" : "flex-start";
        toggle.textContent = fit ? w.actualSize : w.fit;
      };
      toggle.onclick = () => {
        fit = !fit;
        apply();
      };
      img.onload = () => {
        info.textContent = `${img.naturalWidth} × ${img.naturalHeight} px`;
      };
      apply();
      stage.append(img);
      root.append(bar, stage);
      element.append(root);
      return {
        dispose() {
          root.remove();
          URL.revokeObjectURL(url);
        },
      };
    },
  });
}
