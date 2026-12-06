// Simplified Chinese messages: lineage. See docs/translating.md.

import type { lineage as en } from "../en/lineage";
import { formatNumber } from "../locale";
import type { Translation } from "../types";

const KINDS = { dataset: "数据集", script: "脚本", file: "文件", missing: "未找到", column: "列" };
const HOW = { sets: "设置", changes: "修改", uses: "使用" };


/** 大约晚了多久："3 小时"、"2 天"。 */
function later(s: number): string {
  return s < 3600 ? `${Math.max(1, Math.round(s / 60))} 分钟` : s < 86400 ? `${Math.round(s / 3600)} 小时` : `${Math.round(s / 86400)} 天`;
}

export const lineage: Translation<typeof en> = {
  "lineage.role.sets": (lines) => `在第 ${lines} 行设置`,
  "lineage.role.changes": (lines) => `在第 ${lines} 行修改`,
  "lineage.role.uses": (n) => `在 ${n} 行中使用`,
  "lineage.role.has": (name) => <>含有 <code className="var-name">{name}</code></>,
  "lineage.role.passes": (name) => <>传递 <code className="var-name">{name}</code>，但未直接引用</>,
  "lineage.dup.sameFile": "变量、行数和文件大小都相同，可能是同一份数据保存了两次",
  "lineage.dup.sameShape": "变量和行数相同",
  "lineage.dup.sameLabel": (label) => `标签相同：“${label}”`,
  "lineage.dup.sameName": "名称仅在大小写或下划线上不同",

  "lineage.kind": (kind) => KINDS[kind],
  "lineage.how": (how) => HOW[how],
  "lineage.focusPlaceholder": "聚焦于某个文件或列…",
  "lineage.building": "正在构建项目关系图…",
  "lineage.columnTitle": (name) => <>列 <code className="var-name">{name}</code></>,
  "lineage.wholeProject": "整个项目",
  "lineage.wholeProjectHint": "显示项目中的所有链接",
  "lineage.steps": "步数",
  "lineage.centre": "以当前文件为中心",
  "lineage.focusHere": "聚焦于此",
  "lineage.legend": "图例",
  "lineage.legendClose": "关闭",
  "lineage.legend.dataset": "数据集",
  "lineage.legend.script": "脚本、笔记本或 LaTeX 文件",
  "lineage.legend.file": "其他文件：表格、图形、PDF 或日志",
  "lineage.legend.missing": "脚本中提到但未找到",
  "lineage.legend.selected": "当前聚焦的文件",
  "lineage.legend.upstream": "它由哪些文件生成",
  "lineage.legend.downstream": "由它生成的文件",
  "lineage.legend.edge": "读取或写入：箭头指向数据流动的方向",
  "lineage.legend.uncertain": "推测：路径按结尾匹配，或含未知部分",
  "lineage.legend.stale": "可能已过时：比生成它的文件旧",
  "lineage.legend.git": "自上次 Git 提交后有改动（M 已修改，A 新增，U 不在 Git 中）",
  "lineage.legend.how": "滚动以移动；按住 Ctrl（Mac 上为 ⌘）并滚动以缩放。单击文件以聚焦，双击打开，右键查看更多。",
  "lineage.stepsAll": "全部",
  "lineage.following": (name) => <>正在追踪 <code className="var-name">{name}</code>…</>,
  "lineage.columnNowhere": (name) => <>项目中没有含有 <code className="var-name">{name}</code> 的数据集或脚本。</>,
  "lineage.noLinks": "此项目中还没有脚本或数据集。数据血缘会绘制 Stata、Python、R、SQL 和 notebook 文件以及它们读写的数据。",
  "lineage.columnNote":
    "按名称匹配，不区分大小写；重命名后视为新名称。虚线链接经过的脚本从未引用该列，可能会丢弃它。",
  "lineage.fileAlone": (name) => `项目中没有找到读取或写入 ${name} 的脚本。frds 无法追踪脚本在运行时才拼出的路径，例如在循环中生成的文件名。`,
  "lineage.noScriptNames": "没有脚本引用它。",
  "lineage.open": "打开",
  "lineage.unlinked": (n, drawn) => `未发现链接（${formatNumber(n)}）${drawn < n ? `：按路径显示前 ${formatNumber(drawn)} 个` : ""}`,
  "lineage.nothingDepends": "项目中没有内容依赖于它。",
  "lineage.impact": (scripts, outputs, depth) =>
    `如果它发生变化，${depth ? `${depth} 步之内` : ""}会影响 ${scripts} 个脚本和 ${outputs} 个输出。`,
  "lineage.project": "项目",
  "lineage.selected": "所选文件",
  "lineage.affected": "受影响",
  "lineage.dependsOnTitle": "依赖于",
  "lineage.projectSummary": (scripts, datasets, links) =>
    `${scripts} 个脚本 · ${datasets} 个数据集 · ${links} 个链接。点击一个文件，或在上方选择文件或列，即可只显示通向它和由它而来的部分。`,
  "lineage.brokenLinks": "失效链接",
  "lineage.noneFound": "未发现",
  "lineage.scriptLine": (script, line) => `${script}，第 ${line} 行`,
  "lineage.stale": "可能已过时",
  "lineage.staleHint": "脚本写出的文件比该脚本或它读取的文件更旧。如果脚本有改动，请重新运行。同步软件和 Git 检出可能改变文件时间，请核实后再采信。",
  "lineage.staleBecause": (name, seconds) => `比 ${name} 旧，后者晚了 ${later(seconds)} 修改`,
  "lineage.staleUpstream": (name) => `由 ${name} 生成，而它可能已过时`,
  "lineage.manifest": "复现清单",
  "lineage.manifestHint": "将项目的数据、代码和输出整理为 Markdown，用于复现材料包的 README（索引 ▸ 复现清单）",
  "manifest.title": "复现清单",
  "manifest.hint": "根据项目的文件和脚本起草。请复制到你的 README 中；frds 不会写入任何文件。",
  "manifest.copy": "复制 Markdown",
  "manifest.copied": "已复制",
  "manifest.showMarkdown": "显示 Markdown",
  "manifest.showFormatted": "显示排版效果",
  "manifest.refresh": "刷新",
  "manifest.making": "正在起草清单…",
  "lineage.orphans": "孤立数据集",
  "lineage.orphansHint": "没有任何脚本读取或写入的数据集。",
  "lineage.duplicates": "可能重复",
  "lineage.sameVariable": "同一变量，不同名称",
};
