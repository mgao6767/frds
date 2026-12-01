// English messages: common, used across the app. See docs/translating.md.

import type { Definition } from "../../api";

export const common = {
  "common.dragToResize": "Drag to resize; double-click to reset",
  /** A line that defines a name, in search results and lists of definitions. */
  "common.def": (kind: Definition["kind"], name: string) =>
    kind === "column"
      ? `sets ${name}`
      : kind === "change"
        ? `changes ${name}`
        : kind === "table"
          ? `creates table ${name}`
          : `${kind} ${name}`,
};
