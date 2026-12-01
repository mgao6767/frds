// Simplified Chinese messages: search. See docs/translating.md.

import type { search as en } from "../en/search";
import type { Translation } from "../types";

export const search: Translation<typeof en> = {
  "search.placeholder": "搜索全部内容：文件、变量、代码、注释、备注和论文",
  "search.saveTitle": "把这次搜索保存在侧边栏中",
  "search.saved": "已保存",
  "search.save": "保存为智能文件夹",
  "search.help":
    "输入任意内容。词语会匹配文件名、数据集的变量和标签、脚本的代码和注释、备注、论文和文本文件，以及名称的定义位置。每个词都必须匹配；最后一个词可以只是词的开头。用结果上方出现的选项缩小结果范围。",
  "search.syntax": "搜索语法",
  "search.syntaxHelp": (c) => (
    <>
      也可以直接输入筛选条件：{c("kind:")}（data、code、paper、text）、{c("ext:")}、{c("in:")}（文件夹）、
      {c("name:")}、{c("var:")}、{c("tag:")}、{c("reads:")}、{c("writes:")}、{c("uses:")}（提到某个变量的代码）、
      {c("def:")}（定义或设置函数、程序、表或列的位置）、{c("comment:")}（注释中的词）和 {c("found:")}
      （name、variables、definitions、contents、comments、notes）。{c("*")} 匹配任意结尾；含空格的名称请加引号。
    </>
  ),
  "search.contentsOff": "已在设置中关闭文件内容搜索，因此只会匹配名称和变量。",

  "search.kind.data": "数据集",
  "search.kind.code": "脚本",
  "search.kind.paper": "论文",
  "search.kind.text": "文本和备注",
  "search.kind.other": "其他文件",
  "search.kind.dir": "文件夹",

  "search.place.name": "文件名",
  "search.place.variables": "变量",
  "search.place.definitions": "定义",
  "search.place.contents": "代码和文本",
  "search.place.comments": "注释",
  "search.place.notes": "备注",
  "search.foundIn": (places) => places.join("、"),

  "search.chips.kind": "类型",
  "search.chips.found": "匹配位置",
  "search.chips.type": "扩展名",
  "search.chips.folder": "文件夹",
  "search.clearChoices": "清除选项",

  "search.results": (_n, count) => `${count} 个结果`,
  "search.showingFirst": (count) => `，显示前 ${count} 个`,
  "search.took": (ms) => ` · ${ms} 毫秒`,

  "search.groupBy": "分组方式",
  "search.group.none": "不分组",
  "search.group.kind": "类型",
  "search.group.folder": "文件夹",
  "search.group.type": "文件类型",
  "search.group.root": "项目文件夹",
  "search.noExtension": "（无扩展名）",
  "search.topLevel": "（顶层）",

  "search.sortBy": "排序方式",
  "search.sort.relevance": "相关性",
  "search.sort.name": "名称",
  "search.sort.modified": "修改日期",
  "search.sort.size": "大小",
  "search.sort.path": "路径",

  "search.noneWithChoices": "在这些选项下没有匹配的结果。",
  "search.noneForQuery": (query) => `没有同时匹配“${query}”中所有词语的结果。`,
  "search.variableBadge": "变量",
  "search.rows": (count) => ` · ${count} 行`,
  "search.moreMatches": (count) => `另有 ${count} 个`,

  "search.smartFolders": "智能文件夹",
  "search.removeSmartFolder": "移除智能文件夹",
  "search.tags": "标签",
};
