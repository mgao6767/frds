// Simplified Chinese messages: settings. See docs/translating.md.

import type { settings as en } from "../en/settings";
import type { Translation } from "../types";

export const settings: Translation<typeof en> = {
  "settings.language": "语言",
  "settings.languageHint": "跟随系统：若 frds 已翻译成电脑的语言则使用该语言，否则使用英语",
  "settings.languageSystem": "跟随系统",

  "settings.appearance": "外观",
  "settings.theme": "主题",
  "settings.themeSystem": "跟随系统",
  "settings.themeLight": "浅色",
  "settings.themeDark": "深色",
  "settings.textSize": "文字大小",
  "settings.textSizeHint": "也可用 Ctrl + 和 Ctrl − 调整",
  "settings.fileIcons": "文件图标",
  "settings.fileIconsHint": "图标来自 Material Icon Theme（MIT 许可）",
  "settings.wrapLines": "长行自动换行",
  "settings.wrapLinesHint": "适用于脚本、文本文件和代码块。关闭时，长行可横向滚动。",
  "settings.dataInMargin": "边栏数据",
  "settings.dataInMarginHint": "在脚本各行旁显示其读取和写入的数据集以及生成的列及其统计量。小于大文件阈值的数据集会自动计算统计量。",
  "settings.statusBar": "状态栏显示",
  "settings.statusBarHint": "右侧显示 frds 自身对电脑的占用，以及项目所在磁盘的剩余空间",
  "settings.statusCpu": "处理器占用",
  "settings.statusMemory": "内存占用",
  "settings.statusDiskIo": "磁盘读写",
  "settings.statusDiskFree": "磁盘剩余空间",
  "settings.showHidden": "显示隐藏文件",
  "settings.showHiddenHint": "名称以点开头的文件和文件夹",

  "settings.startup": "frds 启动时",
  "settings.startupHint": "打开上次打开的项目及其标签页，或从欢迎页开始、不打开标签页",
  "settings.startupRestore": "从上次离开的地方继续",
  "settings.startupFresh": "重新开始",
  "settings.checkUpdates": "检查是否有新版 frds",
  "settings.checkUpdatesHint": "frds 每次启动时，以及保持打开期间每天至多一次，向 frds.io 询问最新版本号，如有更新则在状态栏提示。不会发送任何有关您或项目的信息，也不会下载或安装任何内容",
  "settings.updateOpen": "打开下载页面",
  "settings.tabs": "启动与标签页",
  "settings.datasets": "数据集",
  "settings.previewTabs": "预览标签页",
  "settings.previewTabsHint": "单击文件时在一个标签页中显示，下次单击会替换它",
  "settings.maxTabs": "最多打开的标签页",
  "settings.maxTabsHint": "打开新标签页时关闭最早的一个；每个打开的数据集都会占用内存",
  "settings.largeFile": "大数据文件不载入（MB）",
  "settings.largeFileHint": "达到此大小的文件不整体载入：滚动时从文件读取所需的行，筛选、排序和统计会读取整个文件。R 和 Excel 文件始终整体载入。",
  "settings.memory": "数据可用内存（GB）",
  "settings.memoryHint": "frds 处理数据时可使用的内存：用于筛选、排序和统计，以及数据检查预读和同时保留的数据。内存越多，逐行检查越能跟上快速磁盘。0 表示使用本机内存的四分之一；至少使用 2 GB，至多为本机内存。",

  "settings.indexing": "索引和搜索",
  "settings.watchFolders": "监视文件夹的变化",
  "settings.watchFoldersHint": "文件一有变化就更新索引",
  "settings.rescanMinutes": "重新扫描间隔（分钟）",
  "settings.rescanMinutesHint": "设为 0 则关闭定期重新扫描；随时可用 索引 ▸ 重新扫描项目",
  "settings.indexContents": "搜索文件内容",
  "settings.indexContentsHint": "为脚本、备注、文本文件和 PDF 的文字建立索引",
  "settings.searchComments": "搜索注释",
  "settings.searchCommentsHint": "让搜索词匹配脚本中的注释。无论是否开启，comment: 都会搜索注释",
  "settings.maxIndexMb": "读取文件的大小上限（MB）",
  "settings.maxIndexMbHint": "更大的文本文件只按名称列出",
  "settings.skipFolders": "跳过的文件夹",
  "settings.skipFoldersHint": "以逗号分隔的名称，无论出现在哪里都会跳过",

  "settings.cloud": "云端文件",
  "settings.cloudOnly": "仅在云端的文件",
  "settings.cloudOnlyHint": "OneDrive、Dropbox 和 iCloud 会将部分文件只保存在云端。frds 建立索引时会跳过它们。",
  "settings.cloudAsk": "下载前询问",
  "settings.cloudOpen": "打开时下载",
  "settings.cloudNever": "从不下载",

  "settings.project": "本项目：路径变量",
  "settings.projectIntro": () => (
    <>
      脚本常用在别处设置的宏或变量来构建路径，例如主 do-file 中的 <code>global root</code>
      。为每个宏或变量指定它在这台电脑上代表的文件夹，经由它的链接即可解析。frds 通过阅读脚本来推算，不会运行它们。
    </>
  ),
  "settings.resolveWithComputer": "用这台电脑的信息推算路径",
  "settings.resolveWithComputerHint":
    "用这台电脑的信息回答 c(username)、c(hostname)、`: env X'、os.getenv、Path.home()、~ 等，从而沿着主 do-file 中针对这台电脑的分支推算路径。脚本只被读取，不被运行。",

  "settings.pro": "frds Pro",
  "settings.proIntro":
    "frds Pro 提供“数据检查”等插件，可判断数据集的结构，并指出值得查看之处：突出的值和行、缺失值编码、重复和缺口，并逐一说明原因。这些插件随 frds 一起提供，输入许可证密钥后即可使用。",
  "settings.proKey": "许可证密钥",
  "settings.proActivate": "激活",
  "settings.proLicensedTo": (name) => `授权给 ${name}`,
  "settings.proDetails": (id, issued, expires) => `许可证 ${id}，签发于 ${issued}${expires ? `，有效期至 ${expires}` : ""}`,
  "settings.libraryKeep": (n: number) =>
    `你的文献库有 ${n} 篇论文。没有 frds Pro 无法打开它，但其中的论文、笔记、标签和列表属于你：可导出为 BibTeX 和 Markdown 笔记。`,
  "settings.libraryExport": "导出文献库…",
  "settings.libraryKept": (n: number) => `已导出 ${n} 篇论文。`,
  "settings.proRemove": "移除许可证密钥",
  "settings.proSaved": (problem) => `已保存的许可证密钥无效：${problem}`,
  "settings.plugins": "插件",
  "settings.pluginsIntro":
    "查看器和语法高亮来自插件，因此无需重新安装 frds 即可更新。插件文件夹中较新的版本会替换应用自带的版本。",
  "settings.pluginsChanged": "插件的更改在重新加载后生效。",
  "settings.reloadNow": "立即重新加载",
  "settings.agents": "智能体",
  "settings.agentsIntro": "有了 frds Pro，本机上的 AI 智能体可在 frds 打开时通过 MCP 构建研究的蓝图：了解当前项目的数据，声明各个步骤（每一步都对照数据检查），并取得编译好的脚本。frds 只读取项目，不向其中写入任何内容；蓝图和脚本由智能体保存。",
  "settings.agentsOn": "允许智能体连接",
  "settings.agentsOnHint": "frds 仅在本机的一个地址上监听，网页无法使用",
  "settings.agentsPort": "端口",
  "settings.agentsPortHint": "仅在其他程序占用此端口时更改",
  "settings.agentsAddress": "地址",
  "settings.agentsAddressHint": "将它作为 HTTP 方式的 MCP 服务器添加到您的智能体中。请先在 frds 中打开项目",
  "settings.agentsCopy": "复制",
  "settings.agentsCopied": "已复制",
  "settings.agentsProblem": (port: number, why: string) => `frds 无法在端口 ${port} 上监听：${why}。请换一个端口。`,
  "settings.pluginsPro": "frds Pro 功能（需要许可证密钥）",
  "settings.pluginsBuiltIn": "内置和已安装",
  "settings.pluginShipped": "自带",
  "settings.pluginInstalled": "已安装",
  "settings.pluginFailed": (error) => `启动失败：${error}`,
  "settings.pluginEnabled": "启用",
  "settings.remove": "移除",
  "settings.choosePluginFolder": "选择插件文件夹（其中含有 manifest.json）",
  "settings.installPlugin": "从文件夹安装插件…",
  "settings.pluginFolderHint": "插件会复制到这里",

  "settings.about": "关于",
  "settings.thirdParty":
    "使用的开源软件：Tauri（MIT 或 Apache 2.0）、DuckDB (MIT)、SQLite（公有领域）、tree-sitter 及其语法 (MIT)、Apache Arrow (Apache 2.0)、calamine (MIT)、pdf.js (Apache 2.0)、docx-preview (Apache 2.0)、JSZip (MIT)、highlight.js（BSD 3-Clause）、marked (MIT)、DOMPurify (Apache 2.0)、smol-toml（BSD 3-Clause）、KaTeX (MIT)、Mermaid (MIT)、React (MIT)、Glide Data Grid (MIT)、React Flow (MIT) 以及 Material Icon Theme 图标 (MIT)。",

  "settings.pathVarPick": (name) => `${name} 代表哪个文件夹？`,
  "settings.pathVarsUnresolved": "frds 无法推算的路径",
  "settings.pathVarsUnresolvedHint":
    "脚本用在别处设置的宏或变量构建这些路径。请告诉 frds 每个宏或变量代表什么；frds 读取脚本，但不运行它们。",
  "settings.pathVarsUseComputer": (link) => <>按用户名或环境变量选择的路径也可以根据这台电脑推算：{link("在设置中开启")}。</>,
  "settings.pathVarUses": (n, example) => (
    <>
      用于 {n} 个链接，例如 {example}
    </>
  ),
  "settings.pathVarWhere": (script, line) => `${script}，第 ${line} 行`,
  "settings.pathVarAgree": (n) => `有 ${n} 个链接指向此文件夹下存在的文件`,
  "settings.pathVarUse": (folder) => `使用 ${folder}`,
  "settings.pathVarChoose": "选择文件夹…",
  "settings.pathVarsSet": "本项目已设置",
  "settings.pathVarsNone": "暂无。",
  "settings.pathVarChange": "更改…",
  "settings.pathVarName": "名称，例如 root",
  "settings.pathVarFolder": "它代表的文件夹",
  "settings.pathVarAdd": "添加",
};
