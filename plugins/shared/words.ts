// The words a plugin shows, in frds's language.

import type { ViewerContext } from "../../src/plugins/types";

/** A plugin's words in each language it has; English is required. */
export type Words<T> = { en: T } & Partial<Record<string, T>>;

/** The words for frds's language, or English when the plugin has none in it. */
export function wordsFor<T>(ctx: Pick<ViewerContext, "locale">, words: Words<T>): T {
  return words[ctx.locale ?? "en"] ?? words.en;
}

/** What stands in for an image that is not in the file itself. */
export const IMAGE: Words<(what: string) => string> = {
  en: (what) => `[image: ${what}]`,
  "zh-CN": (what) => `[图片：${what}]`,
};

/** Headings of Quarto callouts without their own title. */
export const CALLOUT: Words<Record<string, string>> = {
  en: { note: "Note", tip: "Tip", warning: "Warning", important: "Important", caution: "Caution" },
  "zh-CN": { note: "注意", tip: "提示", warning: "警告", important: "重要", caution: "小心" },
};
