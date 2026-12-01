// The language shown, and number formatting in it. Kept apart from the
// message tables so that messages can format numbers without importing them.

export type Locale = "en" | "zh-CN";
/** The setting: a language, or the computer's. */
export type LanguageSetting = "system" | Locale;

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

/** A number as the current language writes it: 1,234,567. */
export function formatNumber(n: number | bigint, options?: Intl.NumberFormatOptions): string {
  return new Intl.NumberFormat(current, options).format(n);
}
