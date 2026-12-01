// The words of the interface, in the person's language.
//
// Messages are looked up by key with t("search.placeholder"). A message is a
// string, or a function of its arguments for counts and names, so that each
// language words plurals and order its own way. English is the source: every
// other language must give every key with the same arguments, which the type
// checker enforces. See docs/translating.md.

import { en } from "./en";
import { zhCN } from "./zh-CN";

export type Locale = "en" | "zh-CN";
/** The setting: a language, or the computer's. */
export type LanguageSetting = "system" | Locale;

export type Messages = typeof en;

const TABLES: Record<Locale, Messages> = { en, "zh-CN": zhCN };

/** Each language's name in that language, for choosing one. */
export const LANGUAGE_NAMES: Record<Locale, string> = { en: "English", "zh-CN": "简体中文" };

let system: Locale = "en";
let current: Locale = "en";

/** The computer's language, as frds resolves it (told by the Rust side). */
export function setSystemLocale(l: string) {
  system = l === "zh-CN" ? "zh-CN" : "en";
}

export function resolveLocale(setting: LanguageSetting | undefined): Locale {
  return !setting || setting === "system" ? system : setting;
}

export function setLocale(l: Locale) {
  current = l;
  if (typeof document !== "undefined") document.documentElement.lang = l;
}

export function locale(): Locale {
  return current;
}

type Args<K extends keyof Messages> = Messages[K] extends (...a: infer A) => unknown ? A : [];
type Result<K extends keyof Messages> = Messages[K] extends (...a: never[]) => infer R ? R : string;

/** The message `key` in the current language. */
export function t<K extends keyof Messages>(key: K, ...args: Args<K>): Result<K> {
  const m = TABLES[current][key] ?? en[key];
  return (typeof m === "function" ? (m as (...a: unknown[]) => unknown)(...args) : m) as Result<K>;
}

/** A number as the current language writes it: 1,234,567. */
export function formatNumber(n: number | bigint, options?: Intl.NumberFormatOptions): string {
  return new Intl.NumberFormat(current, options).format(n);
}
