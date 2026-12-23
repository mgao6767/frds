/** One of frds's icons (icons.css), in the text colour. */
export const ICON_LIST = [
  "gear", "focus", "unfocus", "close", "external", "plus", "chevron", "search", "lineage", "query", "timeline", "changes", "follow", "match", "compare", "book", "palette", "tabs", "database", "folder", "puzzle", "info", "file", "keyboard", "roles", "check", "key", "explorer", "copy", "split", "agent", "pin", "eye", "eye-off", "freeze", "unfreeze", "goto", "folder-plus", "remove", "reopen", "refresh", "pause", "play", "variable", "list", "sidebar", "columns", "zoom-in", "zoom-out", "zoom-reset", "arrow-left", "arrow-right", "tab-next", "tab-prev", "pencil", "quote", "globe", "trash", "monitor", "sun", "moon", "close-right", "text",
] as const;
export type IconName = (typeof ICON_LIST)[number];
/** The icons there are, by name, for names that come from outside (a plugin). */
export const ICON_NAMES: ReadonlySet<string> = new Set(ICON_LIST);

export function Icon({ name, small }: { name: IconName; small?: boolean }) {
  return <i className={`ico ico-${name}${small ? " ico-sm" : ""}`} aria-hidden="true" />;
}

/** A plugin page's glyph, as one of frds's icons where there is one for it. */
export const GLYPH_ICON: Record<string, IconName> = { "📖": "book", "◫": "compare", "⛁": "database" };
