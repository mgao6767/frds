// Simplified Chinese messages: common. See docs/translating.md.

import type { common as en } from "../en/common";
import type { Translation } from "../types";

const KINDS = { function: "函数", class: "类", program: "程序", table: "表", variable: "变量", macro: "宏" } as const;

export const common: Translation<typeof en> = {
  "common.dragToResize": "拖动以调整宽度；双击恢复默认",
  "common.def": (kind, name) =>
    kind === "column" ? `设置 ${name}` : kind === "change" ? `修改 ${name}` : kind === "table" ? `创建表 ${name}` : `${KINDS[kind]} ${name}`,
};
