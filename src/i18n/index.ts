// The words of the interface, in the person's language.
//
// Messages are looked up by key with t("search.placeholder"). A message is a
// string, or a function of its arguments for counts and names, so that each
// language words plurals and order its own way. English is the source: every
// other language must give every key with the same arguments, which the type
// checker enforces. See docs/translating.md.

import { en } from "./en";
import { locale, Locale } from "./locale";
import { zhCN } from "./zh-CN";

export { formatNumber, locale, resolveLocale, setLocale, setSystemLocale } from "./locale";
export type { LanguageSetting, Locale } from "./locale";

export type Messages = typeof en;

const TABLES: Record<Locale, Messages> = { en, "zh-CN": zhCN };

/** Each language's name in that language, for choosing one. */
export const LANGUAGE_NAMES: Record<Locale, string> = { en: "English", "zh-CN": "简体中文" };

type Args<K extends keyof Messages> = Messages[K] extends (...a: infer A) => unknown ? A : [];
type Result<K extends keyof Messages> = Messages[K] extends (...a: never[]) => infer R ? R : string;

/** The message `key` in the current language. */
export function t<K extends keyof Messages>(key: K, ...args: Args<K>): Result<K> {
  const m = TABLES[locale()][key] ?? en[key];
  return (typeof m === "function" ? (m as (...a: unknown[]) => unknown)(...args) : m) as Result<K>;
}
