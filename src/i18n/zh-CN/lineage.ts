// Simplified Chinese messages: lineage. See docs/translating.md.

import type { lineage as en } from "../en/lineage";
import type { Translation } from "../types";

export const lineage: Translation<typeof en> = {
  "lineage.role.sets": (lines) => `在第 ${lines} 行设置`,
  "lineage.role.changes": (lines) => `在第 ${lines} 行修改`,
  "lineage.role.uses": (n) => `在 ${n} 行中使用`,
  "lineage.role.has": (name) => `含有 ${name}`,
  "lineage.role.passes": (name) => `传递 ${name}，但未直接引用`,
  "lineage.dup.sameFile": "变量、行数和文件大小都相同，可能是同一份数据保存了两次",
  "lineage.dup.sameShape": "变量和行数相同",
  "lineage.dup.sameLabel": (label) => `标签相同：“${label}”`,
  "lineage.dup.sameName": "名称仅在大小写或下划线上不同",
};
