// Simplified Chinese messages: data. See docs/translating.md.

import type { data as en } from "../en/data";
import type { Translation } from "../types";

const STATS = { min: "最小值", max: "最大值", mean: "均值", std: "标准差", p25: "p25", median: "中位数", p75: "p75" };
const SETS = { creates: "创建", changes: "修改" };

export const data: Translation<typeof en> = {
  "data.opening": (name) => `正在打开 ${name}…`,
  "data.rows": (rows) => `${rows} 行`,
  "data.rowsOf": (shown, total) => `${shown} / ${total} 行`,
  "data.rowsCounting": (rows) => `约 ${rows} 行（正在计数）`,
  "data.rowsCountingAtLeast": (rows) => `至少 ${rows} 行（正在计数）`,
  "data.largeHint": "文件过大，不整体载入：滚动时从文件读取所需的行。筛选、排序和统计会读取整个文件。",
  "data.columns": (n) => `${n} 列`,
  "data.schema": "结构",
  "data.pageMissing": (name) => `这个关于 ${name} 的页面来自一个当前未加载的插件。它可能需要 frds Pro，或已在“设置 ▸ 插件”中关闭。`,
  "data.hideSchema": "隐藏结构",
  "data.showSchema": "显示结构",
  "data.filterPlaceholder": "筛选行，例如 ret > 0.05 AND ticker = 'IBM'。点击列标题即可排序。",
  "data.filterPlaceholderLarge": "筛选行，例如 ret > 0.05。点击列标题排序。两者都会读取整个文件，文件这么大需要一些时间。",
  "data.filter": "筛选",
  "data.filtering": "正在筛选…",
  "data.sorting": "正在排序…",
  "data.sortingAsc": (column) => `正在按 ${column} 升序排序…`,
  "data.sortingDesc": (column) => `正在按 ${column} 降序排序…`,
  "data.sortingRest": (first, column, others) => `已显示按 ${column} 排序的前 ${first} 行；正在排序其余 ${others} 行…`,
  "data.sortRefused": "正在排序。请先停止，再重新排序。",
  "data.stop": "停止",
  "data.clear": "清除",
  "data.noColumns": "没有列。",

  "data.filterColumns": (n) => `筛选 ${n} 列`,
  "data.computingStats": "正在后台计算统计…",
  "data.missingPercent": (percent) => `缺失 ${percent}%`,
  "data.noMissing": "无缺失",
  "data.unique": (n) => `约 ${n} 个不同值`,
  "data.stat": (name) => STATS[name],

  "data.countingValues": "正在统计值…",
  "data.showMostCommon": "显示最常见的值",
  "data.mostCommonLargeHint": "统计需要读取整个文件",
  "data.mostCommon": "最常见的值",
  "data.countTitle": (rows, percent) => `${rows} 行（${percent}%）`,
  "data.missingValue": "缺失",
  "data.emptyValue": "（空）",

  "data.lookingInScripts": "正在脚本中查找…",
  "data.noScriptMentions": (name) => <>没有脚本提到 <code className="var-name">{name}</code>。</>,
  "data.mentionedIn": (n) => `在 ${n} 个脚本中提到`,
  "data.showInLineage": "在数据血缘中显示",
  "data.sets": (sets) => SETS[sets],
  "data.useLinked": "此脚本也读取或写入此数据集",
  "data.useUnlinked": "此脚本不读取此数据集；该名称可能指的是别的东西",

  "data.createdBy": "创建者",
  "data.usedBy": "使用者",
  "data.noScriptFound": "未找到脚本",
  "data.scriptLine": (script, line) => `${script}，第 ${line} 行`,
  "data.probably": (target, script, line) => `可能是：${script} 第 ${line} 行中的 ${target}`,

  "data.reading": (name) => `正在读取 ${name}…`,
  "data.variables": (n) => `${n} 个变量`,
  "data.filterVariables": "按名称或标签筛选变量",
  "data.variable": "变量",
  "data.type": "类型",
  "data.sheet": "工作表",
  "data.label": "标签",
  "data.noPreview": (format) => `暂不支持预览 ${format} 文件的行。`,

  "data.run": "运行",
  "data.running": "正在运行…",
  "data.queryHint": () => (
    <>
      按 Ctrl+Enter 运行。文件名相对于项目文件夹；用 <code>*</code> 一次读取多个文件，用 <code>JOIN</code>{" "}
      合并它们。Stata、SAS、SPSS、Excel、R 和 Feather 文件按其标签页的方式读取，每个文件写一个名称。查询读取文件并在此显示结果。
    </>
  ),
  "data.result": "结果",
  "data.milliseconds": (ms) => `${ms} ms`,
};
