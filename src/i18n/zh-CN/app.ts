// Simplified Chinese messages: app. See docs/translating.md.

import type { app as en } from "../en/app";
import { formatNumber } from "../locale";
import type { Translation } from "../types";

export const app: Translation<typeof en> = {
  // Notices
  "app.saveSettingsFailed": (error) => `无法保存设置：${error}`,
  "app.openProjectFailed": (error) => `无法打开项目：${error}`,
  "app.chooseNewProjectFolder": "为新项目选择文件夹",
  "app.addFolderTo": (project) => `向 ${project} 添加文件夹`,
  "app.folderAlreadyInProject": (folder, project) => `${folder} 已在 ${project} 中。`,
  "app.folderRemoved": (folder, project) => `已从 ${project} 中移除 ${folder}。磁盘上的文件没有任何改动。`,
  "app.undo": "撤销",
  "app.datasetChanged": (name, scripts, outputs) =>
    `${name} 已更改。有 ${formatNumber(scripts)} 个脚本和 ${formatNumber(outputs)} 个其他文件依赖它。`,
  "app.showLineage": "查看数据血缘",
  "app.pathCopied": "已复制路径。",
  "app.rescanning": "正在检查所有文件夹中的更改…",
  "app.bulk.found": (folder, files, ext) => `${folder} 中有 ${files.toLocaleString("zh-CN")} 个 .${ext} 文件：只按名称列出，不读取其内容，以便索引保持快速。`,
  "app.bulk.index": "索引其内容",
  "app.bulk.indexing": (folder) => `正在用所有处理器核心读取 ${folder} 中的文件…`,
  "app.starting": "正在启动…",
  "app.dismiss": "关闭",

  // Toolbar
  "app.back": "后退（Alt+Left）",
  "app.forward": "前进（Alt+Right）",
  "app.searchProject": "搜索项目（Ctrl+Shift+F）",
  "app.lineageHint": "数据如何在脚本之间流转，以当前打开的文件为中心（Ctrl+Shift+L）",
  "app.queryHint": "用 SQL 查询项目文件（Ctrl+Shift+Q）",
  "app.search": "搜索",
  "app.lineage": "数据血缘",
  "app.timelineHint": "按最后修改时间排列的脚本、数据集和输出",
  "app.railProject": "项目",
  "app.railTools": "工具",
  "app.query": "查询",
  "app.backToStart": "返回开始页 (Esc)",
  "app.settings": "设置",
  "app.viewSettings": "此标签页的设置",
  "app.focus": "专注",
  "app.focusKey": "专注：窗口中只显示此标签页（F11）",
  "app.explorer": "文件",
  "app.explorerHint": "显示或隐藏侧边栏 (Ctrl+B)",
  "app.focusLeave": "退出专注",
  "app.viewSettingsNone": "此标签页没有设置",
  "app.settingsAll": "在设置中打开",
  "app.close": "关闭",

  // An open project with no tabs
  "app.start.search": "查找文件、变量，以及代码、备注和论文中的文字。",
  "app.start.lineage": "查看哪些脚本读取和写入哪些数据，从原始文件一直到论文。",
  "app.start.timeline": "查看每个脚本、数据集和输出最后修改于何时，以及哪些文件一起改动。",
  "app.start.query": "对项目文件运行 SQL（可跨文件连接），用来读取和汇总数据。",
  "app.empty.intro": "从侧边栏打开一个文件，或从下面任选一项开始。",
  "app.empty.hint": (files) =>
    `已索引 ${formatNumber(files)} 个文件。单击预览文件，双击保持打开；把文件或标签页拖到右侧边缘可并排打开。`,

  // Welcome
  "app.welcome.tagline": "浏览研究项目的数据集、代码和论文，并查看它们之间的联系。",
  "app.welcome.projects": "最近的项目",
  "app.welcome.start": "开始",
  "app.welcome.noFolders": "没有文件夹",
  "app.welcome.forgetHint": "从列表中移除此项目",
  "app.welcome.forget": "从列表中移除",
  "app.welcome.removed": (name: string) => `已从列表中移除 ${name}`,
  "app.welcome.undo": "撤销",
  "app.welcome.newProject": "从文件夹新建项目…",

  "app.about.edition": "Lite",
  "app.about.editionPro": "Pro",
  "app.about.purpose": "frds 是一款帮助你理清研究项目的桌面应用：浏览数据集、代码和论文，在其中搜索，并查看哪些脚本读取和写入哪些文件。",
  "app.about.licence": "frds Lite 免费开源，采用 MIT 许可证，按“原样”提供，不附带任何担保。",
  "app.about.close": "关闭",

  // Status bar
  "app.status.paused": "索引已暂停",
  "app.status.indexingFolder": (folder) => `正在索引 ${folder}`,
  "app.status.progress": (done, total) => `已处理 ${formatNumber(done)} / ${formatNumber(total)} 个有更改的文件`,
  "app.status.queued": (n) => `还有 ${formatNumber(n)} 个文件夹在等待`,
  "app.status.details": (texts, links) => `${formatNumber(texts)} 个文本文件 · 文件之间有 ${formatNumber(links)} 个链接`,
  "app.status.unavailable": (folders) => `不可用：${folders.join("、")}`,
  "app.loose.note": (name) => `${name} 单独打开，不属于任何项目。`,
  "app.loose.makeProject": "将其所在文件夹作为项目打开",
  "app.loose.projects": "项目",
  "app.loose.empty": "文件已关闭。点击上方的“项目”返回您的项目。",
  "app.status.summary": (files, datasets, variables, scripts) =>
    `${formatNumber(files)} 个文件 · ${formatNumber(datasets)} 个数据集 · ${formatNumber(variables)} 个变量 · ${formatNumber(scripts)} 个脚本`,
  "app.status.papers": (n) => `${formatNumber(n)} 篇论文`,
  "app.status.cloud": (n) => `☁ ${formatNumber(n)} 个仅在云端的文件`,
  "app.status.indexing": "正在索引…",
  "app.status.pause": "暂停",
  "app.status.resume": "继续",
  "app.status.update": (version: string) => `frds ${version} 已发布`,
  "app.status.updateHint": "在浏览器中打开下载页面。frds 不会自行下载或安装任何内容。",

  // Keyboard shortcuts
  "app.shortcuts.title": "键盘快捷键",
  "app.shortcuts.mac": "在 macOS 上，用 ⌘ 代替 Ctrl，用 ⌘[ 和 ⌘] 后退和前进。",
  "app.shortcuts.search": "搜索项目",
  "app.shortcuts.goToFile": "转到文件",
  "app.shortcuts.backForward": "后退和前进（也可用鼠标侧键）",
  "app.shortcuts.nextTab": "下一个和上一个标签页",
  "app.shortcuts.closeTab": "关闭标签页",
  "app.shortcuts.reopenTab": "重新打开最近关闭的标签页",
  "app.shortcuts.sidebar": "显示或隐藏侧边栏",
  "app.shortcuts.focus": "专注：窗口中只显示此标签页，或恢复",
  "app.shortcuts.copyPath": "复制当前文件的路径",
  "app.shortcuts.rescan": "重新扫描项目",
  "app.shortcuts.definitionKeys": "F12 或 Ctrl+单击",
  "app.shortcuts.definition": "在脚本中转到所选名称的定义处",
  "app.shortcuts.zoom": "放大、缩小和还原当前文件（或按住 Ctrl 滚动滚轮）；其他地方为放大、缩小和恢复正常文字大小",
  "app.zoomReset": "恢复到 100%",
  "app.shortcuts.treeKeys": "方向键、Enter",
  "app.shortcuts.tree": "在文件树中移动并打开文件",
  "app.shortcuts.middleClickKeys": "用鼠标中键单击标签页",
  "app.shortcuts.middleClick": "关闭该标签页",
  "app.shortcuts.doubleClickKeys": "双击标签页",
  "app.shortcuts.doubleClick": "让预览标签页保持打开",

  // Tabs
  "app.tab.search": (query) => `搜索：${query}`,
  "app.tab.close": "关闭",
  "app.tab.closeHint": "关闭（Ctrl+W）",
  "app.tab.closeOthers": "关闭其他",
  "app.tab.closeRight": "关闭右侧",
  "app.tab.keepOpen": "保持打开",
  "app.tab.splitRight": "向右拆分",
  "app.tab.copyPath": "复制路径",
  "app.tab.revealFinder": "在 Finder 中显示",
  "app.tab.revealExplorer": "在文件资源管理器中显示",
  "app.tab.revealFolder": "打开所在文件夹",

  // File icons
  "app.cloudOnly": "仅在云端：打开时会下载",

  // Jobs and disk space
  "app.jobs.diskHint": (free, total) => `可用 ${free}，共 ${total}`,
  "app.usage.cpu": "CPU",
  "app.usage.memory": "内存",
  "app.usage.read": "磁盘读",
  "app.usage.write": "写",
  "app.usage.free": "剩余",
  "app.usage.hint": "frds（含其网页视图）的占用：处理器（占整台电脑的比例）、内存，以及磁盘读写。可在“设置 ▸ 外观”中选择此处显示的内容。",
  "app.jobs.running": (n) => `${formatNumber(n)} 个任务正在运行`,
  "app.jobs.elapsed": (h, m, sec) => (h ? `${h} 小时 ${m} 分` : m ? `${m} 分 ${sec} 秒` : `${sec} 秒`),
  "app.jobs.detail": (elapsed, memory, pid) => `已运行 ${elapsed} · 内存 ${memory} · pid ${pid}`,
};
