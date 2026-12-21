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

/** An image on the web, not fetched until asked for. */
export const WEB_IMAGE: Words<{ load: (host: string) => string; loading: string; failed: (why: string) => string }> = {
  en: { load: (host) => `Load image from ${host}`, loading: "Loading…", failed: (why) => `Not loaded: ${why}` },
  "zh-CN": { load: (host) => `从 ${host} 加载图片`, loading: "正在加载…", failed: (why) => `未能加载：${why}` },
};

/** A notebook's outline of headings, shown or not. */
export const OUTLINE: Words<{ show: string; hide: string; title: string }> = {
  en: { show: "Outline", hide: "Hide outline", title: "Outline" },
  "zh-CN": { show: "大纲", hide: "隐藏大纲", title: "大纲" },
};

/** Headings of Quarto callouts without their own title. */
export const CALLOUT: Words<Record<string, string>> = {
  en: { note: "Note", tip: "Tip", warning: "Warning", important: "Important", caution: "Caution" },
  "zh-CN": { note: "注意", tip: "提示", warning: "警告", important: "重要", caution: "小心" },
};
