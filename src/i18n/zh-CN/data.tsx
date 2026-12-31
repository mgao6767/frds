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
  "data.freezeTo": (name) => `冻结到 ${name} 列`,
  "data.unfreeze": "取消冻结列",
  "data.hideColumn": (name) => `隐藏 ${name}`,
  "data.showHidden": (n) => (n ? `显示隐藏的列（${n}）` : "显示隐藏的列"),
  "data.showAll": "显示所有列",
  "data.hiddenCount": (n) => `已隐藏 ${n} 列`,
  "data.copy": "复制",
  "data.copiedFirst": (n, of) => `已复制所选 ${of.toLocaleString("en")} 行中的前 ${n.toLocaleString("en")} 行。`,
  "data.onlyRows": (name, value) => (value === null ? `仅保留 ${name} 缺失的行` : `仅保留 ${name} 为 ${value} 的行`),
  "data.leaveOutRows": (name, value) => (value === null ? `排除 ${name} 缺失的行` : `排除 ${name} 为 ${value} 的行`),
  "data.follow": (name, value) => `在项目中追踪 ${name} ${value}`,
  "data.filterColumnsHint": "按 Enter 在数据行中显示找到的第一列",
  "data.hideDetails": "隐藏详情",
  "data.showDetails": "显示详情",
  "data.showCodes": "隐藏值标签",
  "data.showLabels": "显示值标签",
  "data.showSchema": "显示结构",
  "data.filterPlaceholder": (example) => `筛选行，例如 ${example}。点击列标题即可排序。`,
  "data.filterPlaceholderLarge": (example) => `筛选行（需读取整个文件），例如 ${example}。点击列标题即可排序。`,
  "data.filterPlaceholderPlain": "用列上的条件筛选行。点击列标题即可排序。",
  "data.filter": "筛选",
  "data.filtering": "正在筛选…",
  "data.sorting": "正在排序…",
  "data.readsWhole": (size) => `需要读取整个文件（${size}）。`,
  "data.reads": (size) => `读取 ${size}`,
  "data.sortingAsc": (column) => `正在按 ${column} 升序排序…`,
  "data.sortingDesc": (column) => `正在按 ${column} 降序排序…`,
  "data.sortingRest": (first, column, others) => `已显示按 ${column} 排序的前 ${first} 行；正在排序其余 ${others} 行…`,
  "data.sortRefused": "正在筛选或排序。请先停止，再开始另一个。",
  "data.stop": "停止",
  "data.clear": "清除",
  "data.noColumns": "没有列。",
  "data.openAgain": "重新打开",
  "data.sheets": "工作表",
  "data.rowsUnread": "数据集尚未载入。",
  "data.loadRows": "载入",

  "data.filterColumns": (n) => `筛选 ${n} 列`,
  "data.computingStats": "正在后台计算统计…",
  "data.statsOfView": (rows) => `基于所显示的 ${rows} 行`,
  "data.statsOfFile": "基于整个文件",
  "data.describeFile": "描述整个文件",
  "data.describeView": "描述所显示的行",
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
  "data.scriptLine": (script, where) => `${script}，${where}`,
  "data.probably": (target, script, where) => `可能是：${script} ${where}中的 ${target}`,
  "data.cell": (cell) => `第 ${cell} 个单元格`,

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
  "data.result": "结果",
  "data.milliseconds": (ms) => `${ms} ms`,
  "data.mode": "显示",
  "data.modeRows": "数据行",
  "data.modeOverview": "概览",
  "ov.working": "正在读取数据…",
  "ov.readWhole": (rows) => `基于全部 ${rows} 行。`,
  "ov.readBlocks": (read, rows) => `分布、占比和相关性基于 ${rows} 行中的 ${read} 行，按块均匀取自整个文件。`,
  "ov.readFirst": (read, rows) => `分布、占比和相关性基于 ${rows} 行中的前 ${read} 行。`,
  "ov.workingEvery": "正在读取每一行…",
  "ov.readEvery": (rows, some) => `基于全部 ${rows} 行。分位数、秩相关和重复行基于其中的 ${some} 行。`,
  "ov.readChoice": "读取的行",
  "ov.readSome": "抽样",
  "ov.readAll": "每一行",
  "ov.rows": "行数",
  "ov.columns": "列数",
  "ov.missingCells": "缺失单元格",
  "ov.completeRows": "无缺失的行",
  "ov.repeatedRows": "与其他行完全相同的行",
  "ov.kind": (kind) => ({ number: "数值", flag: "二值", category: "类别", time: "日期", id: "标识符", text: "文本" })[kind] ?? kind,
  "ov.notes": "值得注意",
  "ov.notesNone": "所读取的行中没有特别之处。",
  "ov.columnsHead": "各列",
  "ov.missingHead": "缺失值",
  "ov.relatedHead": "相关关系",
  "ov.timeHead": "时间维度",
  "ov.note": (kind, a, b, v, text) => {
    switch (kind) {
      case "empty":
        return <>{a} 没有任何值。</>;
      case "constant":
        return <>{a} 在每一行都相同{text ? `（${text}）` : ""}。</>;
      case "mostlyMissing":
        return <>{a} 在 {v} 的行中缺失。</>;
      case "numbersAsText":
        return <>{a} 以文本存储，但内容是数字。</>;
      case "dateAsNumber":
        return <>{a} 是以数字书写的日期（{text}）。</>;
      case "piledBoth":
        return <>{a} 有 {v} 的值落在最小值上，最大值上也有同样多：看起来经过缩尾或截断。</>;
      case "piledHigh":
        return <>{a} 有 {v} 的值等于最大值 {text}：可能在此处被截断。</>;
      case "piledLow":
        return <>{a} 有 {v} 的值等于最小值 {text}：可能在此处被截断。</>;
      case "mostlyZero":
        return <>{a} 在 {v} 的行中为零。</>;
      case "heavyTails":
        return <>{a} 尾部很厚：{v} 的值远在通常范围之外。</>;
      case "skewedRight":
        return <>{a} 严重偏斜，有一条很长的大值尾部。</>;
      case "skewedLeft":
        return <>{a} 严重偏斜，有一条很长的小值尾部。</>;
      case "infinite":
        return <>{a} 含有 {v} 个无穷值。</>;
      case "sameAs":
        return <>{a} 与 {b} 携带相同的信息（相关系数 {v}）。</>;
      case "movesWith":
        return <>{a} 与 {b} 高度同步变动（相关系数 {v}）。</>;
      case "startsAt":
        return <>{a} 在 {text} 之前没有值。</>;
      case "endsAt":
        return <>{a} 在 {text} 之后没有值。</>;
      case "keyRepeats":
        return b ? <>{v} 行的 {a} 和 {b} 与其他行重复。</> : <>{v} 行的 {a} 与其他行重复。</>;
      case "keyUnique":
        return b ? <>每一行对应一个 {a} 的一个 {b}：没有重复。</> : <>每一行有自己的 {a}：没有重复。</>;
      case "rowsRepeat":
        return <>{v} 行与另一行完全相同。</>;
      default:
        return <>{a}</>;
    }
  },
  "ov.find": "查找列",
  "ov.allKinds": "所有类型",
  "ov.sort": "排序",
  "ov.sortFile": "按文件顺序",
  "ov.sortMissing": "缺失最多在前",
  "ov.sortSkew": "偏斜最大在前",
  "ov.sortDistinct": "不同值最多在前",
  "ov.showAll": (n) => `显示全部 ${n} 项`,
  "ov.noColumns": "没有匹配的列。",
  "ov.noMissing": "无缺失",
  "ov.missing": (share) => `缺失 ${share}`,
  "ov.distinct": (n, more) => `${n}${more ? "+" : ""} 个不同值`,
  "ov.other": (n) => `其他 ${n}`,
  "ov.chars": (a, b) => (a === b ? `${a} 个字符` : `${a}–${b} 个字符`),
  "ov.stat": (name) =>
    ({
      min: "最小值",
      max: "最大值",
      mean: "均值",
      sd: "标准差",
      median: "中位数",
      skew: "偏度",
      kurtosis: "超额峰度",
      zeros: "零值",
      negatives: "负值",
      missing: "缺失",
      distinct: "不同值",
    })[name] ?? name,
  "ov.close": "关闭",
  "ov.scale": "刻度",
  "ov.linear": "线性",
  "ov.log": "对数",
  "ov.smaller": (n) => `另有 ${n} 个更小`,
  "ov.larger": (n) => `另有 ${n} 个更大`,
  "ov.outliers": (share, low, high) => `${share} 的值在通常范围之外：${low} 个偏低，${high} 个偏高（超出中间一半的宽度的 1.5 倍）。`,
  "ov.noOutliers": "没有值落在通常范围之外（超出中间一半的宽度的 1.5 倍）。",
  "ov.wholeFile": "整个文件",
  "ov.rowsRead": "所读取的行",
  "ov.values": (n) => `${n} 行`,
  "ov.noneMissing": "所读取的行中没有缺失值。",
  "ov.byColumn": "按列",
  "ov.together": "同时缺失",
  "ov.togetherHint": "每一行是一组在相同的行中同时缺失的列。",
  "ov.absentOverTime": (time) => `随时间变化（按 ${time}）`,
  "ov.absentHint": "颜色越深：该列在这段时间内缺失越多。",
  "ov.moreColumns": (n) => `另有 ${n} 列`,
  "ov.relatedHint": "数值列之间的相关系数。标识符、日期和类别不参与。",
  "ov.pearson": "Pearson",
  "ov.spearman": "Spearman（秩）",
  "ov.strongest": "最强",
  "ov.relatedNone": "可比较的数值列少于两列。",
  "ov.relatedMore": (n) => `另有 ${n} 列未显示。`,
  "ov.positive": "同向变动",
  "ov.negative": "反向变动",
  "ov.entity": "个体",
  "ov.time": "时间",
  "ov.none": "无",
  "ov.guessed": "由 frds 根据各列选出；如果不是主键，请更改。",
  "ov.noTime": "没有找到日期、年份或月份列。如果有，请选择。",
  "ov.panelWorking": "正在读取每一行的主键…",
  "ov.entities": "个体数",
  "ov.periods": "期数",
  "ov.step": (step) => ({ year: "年度", quarter: "季度", month: "月度", day: "日度" })[step] ?? step,
  "ov.covers": "覆盖",
  "ov.perEntity": "每个个体的行数（中位数）",
  "ov.range": (a, b) => `${a} 至 ${b}`,
  "ov.inEvery": "每期都在的个体",
  "ov.withGaps": "中间有缺期的个体",
  "ov.repeatedKeys": "主键重复的行",
  "ov.rowsOverTime": "各期行数",
  "ov.entered": "首次出现的个体",
  "ov.left": "最后出现的个体",
  "ov.perEntityHist": "按行数划分的个体",
  "ov.entitiesMore": "个体超过 500 万：按个体的数字仅基于前 500 万个。",
  "ov.unkeyed": (n) => `${n} 行没有时间或个体，未计入。`,
};
