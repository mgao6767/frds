/** One of frds's icons (icons.css), in the text colour. */
export type IconName =
  | "gear" | "focus" | "unfocus" | "close" | "external" | "plus" | "chevron" | "search" | "lineage" | "query" | "timeline" | "changes"
  | "match" | "compare" | "book" | "palette" | "tabs" | "database" | "folder" | "puzzle" | "info" | "file" | "keyboard" | "roles" | "check" | "key" | "explorer" | "copy" | "split" | "agent";

export function Icon({ name, small }: { name: IconName; small?: boolean }) {
  return <i className={`ico ico-${name}${small ? " ico-sm" : ""}`} aria-hidden="true" />;
}

/** A plugin page's glyph, as one of frds's icons where there is one for it. */
export const GLYPH_ICON: Record<string, IconName> = { "📖": "book", "◫": "compare", "⛁": "database" };
