// Simplified Chinese messages: files. See docs/translating.md.

import type { Definition } from "../../api";
import type { files as en } from "../en/files";
import type { Translation } from "../types";

const DEF_WORDS: Record<Definition["kind"], string> = {
  function: "函数",
  class: "类",
  program: "程序",
  table: "表",
  column: "设置",
  change: "修改",
  variable: "变量",
  macro: "宏",
};

export const files: Translation<typeof en> = {
  "files.menu.revealFinder": "在访达中显示",
  "files.menu.revealExplorer": "在文件资源管理器中显示",
  "files.menu.revealFolder": "打开所在文件夹",
  "files.menu.openDefault": "用默认程序打开",
  "files.menu.openDefaultRefused": "frds 只用其他程序打开数据、文档和图片，因为其他文件可能会运行代码",
  "files.menu.copyPath": "复制路径",
  "files.menu.copyRelativePath": "复制相对路径",
  "files.menu.copyName": "复制名称",
  "files.menu.pathCopied": "已复制路径。",
  "files.menu.relativePathCopied": "已复制相对路径。",
  "files.menu.nameCopied": "已复制名称。",
  "files.menu.openAsList": "以列表打开",
  "files.menu.searchFolder": "在此文件夹中搜索",
  "files.menu.useRole": (title) => `用作${title}文件夹`,
  "files.menu.stopRole": (title) => `不再用作${title}文件夹`,
  "files.role.inherited": (title) => `位于${title}文件夹中`,
  "files.menu.open": "打开",
  "files.menu.openSide": "在侧边打开",
  "files.menu.showLineage": "在数据血缘中显示",
  "files.menu.query": "查询此文件",
  "files.menu.findReaders": "查找读取它的脚本",
  "files.menu.findWrites": "查找它写入的文件",

  "files.sidebar.switchProject": "切换项目",
  "files.sidebar.addFolder": "向此项目添加文件夹",
  "files.sidebar.rescan": "检查项目中所有文件夹的更改（F5）",
  "files.sidebar.folderCount": (_n, count) => `${count} 个文件夹`,
  "files.sidebar.closeProject": "关闭项目",
  "files.sidebar.newProject": "新建项目…",
  "files.sidebar.noFolders": "此项目还没有文件夹。",
  "files.sidebar.addFolderLink": "添加文件夹…",
  "files.sidebar.unavailableTitle": (path) => `${path}\n暂时无法访问（设备已拔出或处于离线状态？）`,
  "files.sidebar.addAnother": "再添加一个文件夹…",
  "files.sidebar.remove": "从项目中移除",
  "files.sidebar.removeHint": "不会更改磁盘上的任何内容",
  "files.sidebar.unavailable": "无法访问",
  "files.sidebar.searchFolder": "在此文件夹中搜索",
  "files.sidebar.removeTitle": "从项目中移除此文件夹（不会删除任何内容）",

  "files.tab.opening": (name) => `正在打开 ${name}…`,
  "files.tab.cloudOnly": (name) => <>{name} 仅在云端。</>,
  "files.tab.cloudOff": "设置中已关闭下载仅在云端的文件。",
  "files.tab.cloudAsk": "打开它会通过同步应用（OneDrive、Dropbox、iCloud 等）将其下载到这台电脑。",
  "files.tab.download": "下载并打开",
  "files.tab.noViewer": "没有可查看此类文件的查看器。",
  "files.tab.showAsText": "以文本显示",

  "files.kind.dir": "文件夹",
  "files.kind.data": "数据集",
  "files.kind.code": "脚本",
  "files.kind.paper": "PDF",
  "files.kind.text": "文本",
  "files.kind.other": "文件",
  "files.kind.withExt": (kind, ext) => `${kind}（.${ext}）`,

  "files.loading": "正在加载…",

  "files.folder.filter": "筛选此文件夹",
  "files.folder.summary": (folders, files, size) => `${folders} 个文件夹 · ${files} 个文件 · ${size}`,
  "files.folder.cloud": (n) => ` · ${n} 个仅在云端`,
  "files.bulk.names": (n, ext) => `此处的 ${n} 个 .${ext} 文件只按名称列出；其内容未被索引，搜索不会找到其中的文字。`,
  "files.bulk.indexed": (n, ext) => `已按要求索引此处 ${n} 个 .${ext} 文件的内容。`,
  "files.bulk.index": "索引其内容",
  "files.bulk.stop": "停止索引其内容",
  "files.folder.name": "名称",
  "files.folder.modified": "修改时间",
  "files.folder.kind": "类型",
  "files.folder.size": "大小",
  "files.folder.noMatch": "没有匹配项。",
  "files.folder.empty": "此文件夹为空。",

  "files.tree.empty": "空文件夹",
  "files.tree.cloudTitle": (path) => `${path}\n仅在云端，打开时会下载`,

  "files.io.none": "未找到",
  "files.io.unresolvedTitle": (target) => `无法确定 ${target} 的完整路径`,
  "files.io.notFoundTitle": (path) => `未找到：${path}`,
  "files.io.line": (line) => `第 ${line} 行`,
  "files.io.unresolved": "未解析",
  "files.io.notFound": "未找到",
  "files.io.defTitle": (kind, name, line) => `${DEF_WORDS[kind]} ${name}，第 ${line} 行`,
  "files.io.defLine": (kind, line) => (kind === "column" ? `第 ${line} 行` : `${DEF_WORDS[kind]} · 第 ${line} 行`),
  "files.io.counts": (reads, writes) => `读取 ${reads} · 写入 ${writes}`,
  "files.io.reads": "读取",
  "files.io.writes": "写入",
  "files.io.defines": "定义",
  "files.io.setsColumns": "设置的列",

  "files.text.noDefinition": (name) => `项目中未找到 ${name} 的定义`,
  "files.text.defSite": (kind, name, where) => `${DEF_WORDS[kind] ?? kind} ${name}  ${where}`,
  "files.text.goToDefinition": (name) => `转到 ${name} 的定义`,
  "files.text.showInLineage": (name) => `在数据血缘中显示 ${name}`,
  "files.text.searchProject": (name) => `在项目中搜索 ${name}`,
  "files.text.copy": "复制",
  "files.text.findStatus": (current, total, words) =>
    current ? (
      <>
        {words}：第 {current} 处，共 {total} 处
      </>
    ) : (
      <>未找到 {words}</>
    ),
  "files.text.prevMatch": "上一处",
  "files.text.nextMatch": "下一处",
  "files.text.stopHighlighting": "停止突出显示",
  "files.text.ctrlClickHint": "按住 Ctrl 单击名称，或单击名称后按 F12，即可转到其定义",
  "files.text.truncated": "仅显示此文件的前 512 KB。",

  "files.paper.reading": (name) => `正在读取 ${name}…`,
  "files.paper.pages": (_n, count) => `PDF · ${count} 页`,
  "files.paper.doi": "DOI",

  "files.plugin.failed": (viewer, error) => `${viewer} 查看器无法显示此文件：${error}`,

  "files.notes.tags": "标签",
  "files.notes.removeTag": (tag) => `移除 ${tag}`,
  "files.notes.addTag": "添加标签",
  "files.notes.addNote": "添加备注",
  "files.notes.placeholder": "关于此文件的备注，例如它的来源或需要注意的地方。点击别处时保存。",
  "files.git.modified": "自上次提交后已修改",
  "files.git.added": "已添加，尚未提交",
  "files.git.untracked": "尚未纳入 Git",
  "files.git.folder": "包含自上次提交后有改动的文件",
  "files.git.lineAdded": "自上次提交后新增",
  "files.git.lineChanged": "自上次提交后修改",
  "files.git.lineDeleted": "自上次提交后此处有行被删除",
  "files.git.compareHint": "点击与上次提交比较",
  "files.git.asAt": (short, date, summary) => `${short} 时的版本（${date}）：“${summary}”。只读。`,
};
