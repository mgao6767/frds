// The library's words, in the languages frds ships.

export interface LibWords {
  library: string;
  data: string;
  papers(n: number): string;
  search: string;
  searchHelp: string;
  syncing: string;
  all: string;
  /** The heading over where to look (all papers, this project's, those without a PDF). */
  papersHead: string;
  /** The heading over the facets. */
  facetsHead: string;
  thisProject: string;
  noPdf: string;
  toCheck: string;
  confirmMark: string;
  noFolder: string;
  noFolderHow: string;
  empty: string;
  noMatch: string;
  pick: string;
  importBib: string;
  imported(added: number, matched: number, skipped: number): string;
  exportBib: string;
  exported(where: string): string;
  addPaper: string;
  settings: string;
  papersFrom: string;
  papersFromHow: string;
  importTitle: string;
  doiPlaceholder: string;
  addDoi: string;
  addByHand: string;
  lookups: string;
  back: string;
  modeBrief: string;
  modePdf: string;
  modeBoth: string;
  asPage: string;
  besideList: string;
  moreActions: string;
  focus: string;
  focusLeave: string;
  focusHow: string;
  pdfInTab: string;
  open: string;
  readPdf: string;
  copyBibtex: string;
  inLibrary: string;
  notInLibrary: string;
  lookUp: string;
  lookUpN(n: number): string;
  lookingUp(done: number, total: number): string;
  stop: string;
  lookupSettings: string;
  afterBrief: string;
  lookupWhat(services: string): string;
  lookupNone: string;
  lookupEmail: string;
  lookupEmailHow: string;
  openalexKey: string;
  openalexKeyHow: string;
  save: string;
  cancel: string;
  close: string;
  selected(n: number): string;
  tickAll: string;
  merge: string;
  mergeHow: string;
  clear: string;
  edit: string;
  change: string;
  meaningSwitch: string;
  remove: string;
  removeSure: string;
  removeMany(n: number): string;
  removeManySure(n: number): string;
  removeManyHow: string;
  title: string;
  authors: string;
  authorsHow: string;
  year: string;
  venue: string;
  doi: string;
  doiChecked: string;
  doiUnchecked: string;
  kind: string;
  abstract: string;
  pdfs: string;
  openPdf: string;
  notThisPaper: string;
  noPdfHere: string;
  dataUsed: string;
  page(n: number): string;
  offered(source: string): string;
  take: string;
  notThis: string;
  foundAt(source: string): string;
  notFound: string;
  failed: string;
  sample: string;
  kinds: Record<string, string>;
  more(n: number): string;
  sort: string;
  byRelevance: string;
  byNewest: string;
  byYear: string;
  byTitle: string;
  cite: string;
  copy: string;
  reference: string;
  copied(what: string): string;
  brokenTitle: string;
  brokenHow(file: string): string;
  brokenNewer(file: string): string;
  brokenRestore(date: string): string;
  brokenNew: string;
  meaning: string;
  meaningHow(model: string, size: string): string;
  meaningHere: string;
  meaningOn(size: string): string;
  meaningOff: string;
  meaningOnHere: string;
  meaningReady: string;
  meaningStarting: string;
  meaningFailed(why: string): string;
  meaningDownloading(what: string, done: string, total: string): string;
  meaningReading(done: number, total: number): string;
  byMeaning: string;
  /** The heading over where papers come from, in the side bar and the settings. */
  sources: string;
  sourcesHow: string;
  /** The two ways a source goes, side by side: for now (the switch), or for good (Stop using). */
  offTerm: string;
  offHow: string;
  stopHow: string;
  /** What the switch means, on pointing at it. */
  switchHow(on: boolean): string;
  leftOutNow(name: string, n: number): string;
  backNow(name: string, n: number): string;
  rescanHow: string;
  stopUsingInstead: string;
  /** Opens the library's settings at its sources. */
  manage: string;
  importedSource: string;
  /** Where a folder is: the project it is a literature folder of, or none. */
  inProjects(names: string[]): string;
  notInProject: string;
  fromBibtex: string;
  leftOut: string;
  folderNotFound: string;
  sourcePapers(n: number): string;
  rescan: string;
  rescanning(name: string): string;
  stopUsing: string;
  stopUsingSure: string;
  stopUsingHow(n: number): string;
  anotherFolder: string;
  anotherFolderHow: string;
  addFolder: string;
  added(name: string, project: string | null): string;
  alreadyIn(name: string): string;
  stoppedUsing(name: string, n: number): string;
  clearSources: string;
}

const en: LibWords = {
  library: "Library",
  data: "Data",
  papers: (n) => (n === 1 ? "1 paper" : `${n.toLocaleString()} papers`),
  search: "Search the library (author:, year:2010-2020, design:iv…)",
  searchHelp:
    "Words must all match, in a paper's details, brief or its PDF's text. \"A phrase\" in quotes; author:, title:, journal:, year:2015 or year:2010-2020 or year:>2015, method: (did, iv, rdd, event, synth, matching, natural, structural, fe, portfolio-sorts, textual, theory…), country:, unit:, type: (empirical, theory, structural, experiment, methods, review), period:2000-2010 (the sample's years), db: (a database's id such as crsp or compustat), a JEL code such as G32; OR between words; -word leaves out.",
  syncing: "Bringing the library up to date…",
  all: "All papers",
  papersHead: "Papers",
  facetsHead: "Narrow by",
  thisProject: "This project",
  noPdf: "Without a PDF",
  toCheck: "Details to confirm",
  confirmMark: "to confirm",
  noFolder: "No literature folder yet.",
  noFolderHow:
    "Right-click a folder of papers in the side bar and choose Use as literature folder. Every project's literature folders make one library: each paper once, however many copies of its PDF there are. You can also import a BibTeX file.",
  empty: "The library is empty. Its PDFs are being read, or import a BibTeX file.",
  noMatch: "No paper matches.",
  pick: "Pick a paper to read its brief.",
  importBib: "Import BibTeX…",
  imported: (a, m, s) => `Imported: ${a} new, ${m} already in the library${s ? `, ${s} could not be read` : ""}.`,
  exportBib: "Export BibTeX…",
  exported: (w) => `Saved as ${w}.`,
  addPaper: "Add a paper…",
  settings: "Settings",
  papersFrom: "Papers come from your literature folders",
  papersFromHow: "Put a PDF in a literature folder and it appears here, read and briefed, with nothing to click. To make a folder one, right-click it in the files and choose \"Use as literature folder\".",
  importTitle: "Import",
  doiPlaceholder: "A DOI, e.g. 10.1111/jofi.12345",
  addDoi: "Add by DOI",
  addByHand: "Type a paper in by hand…",
  lookups: "Publication details",
  back: "← Papers",
  modeBrief: "Brief",
  modePdf: "PDF",
  modeBoth: "Both",
  asPage: "Open on a page of its own",
  besideList: "Show beside the list",
  moreActions: "More",
  focus: "Focus",
  focusLeave: "Leave focus",
  focusHow: "Literature alone in the window, without frds's toolbar, files and tabs (Esc to leave)",
  pdfInTab: "Open in a tab",
  open: "Open",
  readPdf: "Read its PDF",
  copyBibtex: "Copy BibTeX",
  inLibrary: "In your library: open it",
  notInLibrary: "Not in your library",
  lookUp: "Find publication details",
  lookUpN: (n) => (n === 1 ? "Find publication details for 1 paper" : `Find publication details for ${n} papers`),
  lookingUp: (d, t) => `Finding publication details… ${d} of ${t}`,
  stop: "Stop",
  lookupSettings: "Publication details settings",
  afterBrief: "Find publication details automatically",
  lookupWhat: (s) => `Sends a paper's DOI, or its title and first author, to ${s}. Never a PDF or its text.`,
  lookupNone: "No service is turned on.",
  lookupEmail: "Your email, for Crossref (optional)",
  lookupEmailHow: "Crossref answers faster when a request says who is asking. It is sent to Crossref only.",
  openalexKey: "OpenAlex key (optional)",
  openalexKeyHow: "OpenAlex is asked only with your own free key (openalex.org).",
  save: "Save",
  cancel: "Cancel",
  close: "Close",
  selected: (n) => `${n} selected`,
  tickAll: "Pick all those shown",
  merge: "Merge",
  mergeHow: "These are one paper: keep the first, with the others' PDFs, tags, lists and notes.",
  clear: "Clear",
  edit: "Edit",
  change: "Change…",
  meaningSwitch: "Find papers by meaning",
  remove: "Remove from library",
  removeSure: "Remove this paper from the library? Click Remove again to remove it.",
  removeMany: (n) => `Remove ${n} without a PDF`,
  removeManySure: (n) => `Remove ${n} papers without a PDF from the library? Click again to remove them.`,
  removeManyHow: "Papers with a PDF stay: they are the literature folders'.",
  title: "Title",
  authors: "Authors",
  authorsHow: "One a line, family name first: Fama, Eugene F.",
  year: "Year",
  venue: "Journal",
  doi: "DOI",
  doiChecked: "Confirmed by its publication details",
  doiUnchecked: "Read from the PDF; its publication details confirm it",
  kind: "Kind",
  abstract: "Abstract",
  pdfs: "PDFs",
  openPdf: "Open",
  notThisPaper: "Another paper",
  noPdfHere: "No PDF in the literature folders.",
  dataUsed: "Data used",
  page: (n) => `p. ${n}`,
  offered: (s) => `${s} has a record that may be this paper:`,
  take: "It is",
  notThis: "It is not",
  foundAt: (s) => `Details from ${s}.`,
  notFound: "No publication details found.",
  failed: "Finding its publication details failed last time.",
  sample: "Sample",
  kinds: { article: "Article", "working paper": "Working paper", book: "Book", chapter: "Chapter", thesis: "Thesis", other: "Other" },
  more: (n) => `${n.toLocaleString()} more…`,
  sort: "Sort",
  byRelevance: "Best match",
  byNewest: "Newest added",
  byYear: "Year",
  byTitle: "Title",
  cite: "Cite",
  copy: "Copy:",
  reference: "Reference",
  copied: (what) => `${what} copied.`,
  brokenTitle: "The library could not be opened",
  brokenHow: (f) =>
    `Your papers, notes, tags and lists are in ${f}. frds has not changed it. You can restore the newest backup (made each day, seven kept), or begin a new library; either way the file is kept beside it, renamed papers-damaged-….sqlite.`,
  brokenNewer: (f) => `Your library (${f}) was saved by a newer frds. frds has not changed it; update frds to open it.`,
  brokenRestore: (d) => `Restore the backup of ${d}`,
  brokenNew: "Begin a new library",
  meaning: "Search by meaning",
  meaningHow: (m, size) => `${m}, ${size} from Hugging Face; runs on this computer, nothing is sent.`,
  meaningHere: "Runs on this computer; nothing is sent.",
  meaningOn: (size) => `Turn on (downloads ${size})`,
  meaningOff: "Turn off",
  meaningOnHere: "Turn on",
  meaningReady: "On: searches find papers by meaning too.",
  meaningStarting: "Starting…",
  meaningFailed: (why) => `Search by meaning could not start: ${why}`,
  meaningDownloading: (what, d, t) => `Downloading ${what}… ${d} of ${t}`,
  meaningReading: (d, t) => `Reading papers for meaning… ${d} of ${t}`,
  byMeaning: "Matched by meaning",
  sources: "Sources",
  sourcesHow: "Where the library's papers come from. Each paper shows once, however many sources have its PDF.",
  offTerm: "Switch off",
  offHow: "to leave a source out for now. Its papers are hidden and not briefed, but nothing is lost: switch it on and they are back at once.",
  stopHow: "to forget a folder. Its papers stay in the library with their notes and briefs, but without its PDFs. Add the folder again to bring them back.",
  switchHow: (on) => (on ? "In the library. Switch off to leave it out for now; nothing is lost." : "Left out for now. Switch on to bring its papers back."),
  leftOutNow: (name, n) => `${name} is left out for now: ${n === 1 ? "1 paper" : `${n} papers`} hidden, nothing lost. Switch it on in Sources to bring ${n === 1 ? "it" : "them"} back.`,
  backNow: (name, n) => `${name} is back in the library: ${n === 1 ? "1 paper" : `${n} papers`}.`,
  rescanHow: "Look through the folder again for PDFs added, changed or removed.",
  stopUsingInstead: "To hide it only for now, switch it off instead.",
  manage: "Manage…",
  importedSource: "Imported",
  inProjects: (names) => names.join(", "),
  notInProject: "Not in a project",
  fromBibtex: "Papers imported from BibTeX",
  leftOut: "Left out",
  folderNotFound: "Not found on this computer",
  sourcePapers: (n) => (n === 1 ? "1 paper" : `${n} papers`),
  rescan: "Rescan",
  rescanning: (name) => `Looking through ${name} for new and changed PDFs…`,
  stopUsing: "Stop using",
  stopUsingSure: "Stop using it",
  stopUsingHow: (n) => `frds forgets this folder and stops watching it. Its ${n === 1 ? "paper stays" : `${n} papers stay`} in the library with notes and briefs, but without these PDFs (under Without a PDF). The folder and its files are not touched.`,
  anotherFolder: "Another folder",
  anotherFolderHow: "Any folder on this computer. One inside a project becomes that project's literature folder.",
  addFolder: "Add folder…",
  added: (name, project) => (project ? `${name} is now a literature folder of ${project}. Its papers appear as they are read.` : `${name} is in the library. Its papers appear as they are read.`),
  alreadyIn: (name) => `Already in the library, through ${name}.`,
  stoppedUsing: (name, n) => `Stopped using ${name}. ${n === 1 ? "Its paper is" : `Its ${n} papers are`} under Without a PDF; add the folder again to bring the PDFs back.`,
  clearSources: "Clear",
};

const zh: LibWords = {
  library: "文献库",
  data: "数据",
  papers: (n) => `${n.toLocaleString()} 篇论文`,
  search: "搜索文献库（author:、year:2010-2020、design:iv…）",
  searchHelp:
    "所有词语都须在论文的信息、简报或 PDF 正文中出现。引号内为短语；可用 author:、title:、journal:、year:2015、year:2010-2020 或 year:>2015、method:（did、iv、rdd、event、synth、matching、natural、structural、fe、portfolio-sorts、textual、theory 等）、country:、unit:、type:（empirical、theory、structural、experiment、methods、review）、period:2000-2010（样本年份）、db:（数据库编号，如 crsp、compustat）、JEL 代码如 G32；词语之间可用 OR；-词语 表示排除。",
  syncing: "正在更新文献库…",
  all: "全部论文",
  papersHead: "论文",
  facetsHead: "筛选",
  thisProject: "本项目",
  noPdf: "没有 PDF",
  toCheck: "待确认的出版信息",
  confirmMark: "待确认",
  noFolder: "尚无文献文件夹。",
  noFolderHow: "在侧边栏中右键点击论文所在的文件夹，选择“用作文献文件夹”。所有项目的文献文件夹组成一个文献库：每篇论文只出现一次，无论其 PDF 有多少份。也可以导入 BibTeX 文件。",
  empty: "文献库为空。正在读取其中的 PDF，或可导入 BibTeX 文件。",
  noMatch: "没有匹配的论文。",
  pick: "选择一篇论文，阅读其简报。",
  importBib: "导入 BibTeX…",
  imported: (a, m, s) => `已导入：新增 ${a} 篇，${m} 篇已在文献库中${s ? `，${s} 条无法读取` : ""}。`,
  exportBib: "导出 BibTeX…",
  exported: (w) => `已保存为 ${w}。`,
  addPaper: "添加论文…",
  settings: "设置",
  papersFrom: "论文来自您的文献文件夹",
  papersFromHow: "把 PDF 放进文献文件夹，它就会出现在这里，自动读取并撰写简报，无需任何点击。要设置文献文件夹，请在文件列表中右键点击文件夹，选择“用作文献文件夹”。",
  importTitle: "导入",
  doiPlaceholder: "DOI，例如 10.1111/jofi.12345",
  addDoi: "按 DOI 添加",
  addByHand: "手动输入一篇论文…",
  lookups: "出版信息",
  back: "← 论文",
  modeBrief: "简报",
  modePdf: "PDF",
  modeBoth: "并排",
  asPage: "单独一页打开",
  besideList: "在列表旁显示",
  moreActions: "更多",
  focus: "专注",
  focusLeave: "退出专注",
  focusHow: "让文献独占窗口，隐藏 frds 的工具栏、文件和标签页（按 Esc 退出）",
  pdfInTab: "在标签页中打开",
  open: "打开",
  readPdf: "阅读 PDF",
  copyBibtex: "复制 BibTeX",
  inLibrary: "在你的文献库中：打开",
  notInLibrary: "不在你的文献库中",
  lookUp: "查找出版信息",
  lookUpN: (n) => `为 ${n} 篇论文查找出版信息`,
  lookingUp: (d, t) => `正在查找出版信息… 第 ${d} 篇，共 ${t} 篇`,
  stop: "停止",
  lookupSettings: "出版信息设置",
  afterBrief: "自动查找出版信息",
  lookupWhat: (s) => `会将论文的 DOI，或其标题和第一作者，发送给 ${s}。不会发送 PDF 或其正文。`,
  lookupNone: "未开启任何服务。",
  lookupEmail: "你的电子邮箱，供 Crossref 使用（可选）",
  lookupEmailHow: "请求注明发送者时，Crossref 的回应更快。邮箱只发送给 Crossref。",
  openalexKey: "OpenAlex 密钥（可选）",
  openalexKeyHow: "只有提供你自己的免费密钥（openalex.org）时才会查询 OpenAlex。",
  save: "保存",
  cancel: "取消",
  close: "关闭",
  selected: (n) => `已选 ${n} 篇`,
  tickAll: "选择所有显示的论文",
  merge: "合并",
  mergeHow: "这些是同一篇论文：保留第一篇，并合并其他论文的 PDF、标签、列表和笔记。",
  clear: "清除",
  edit: "编辑",
  change: "更改…",
  meaningSwitch: "按含义查找论文",
  remove: "从文献库中移除",
  removeSure: "将这篇论文从文献库中移除？再次点击“移除”以确认。",
  removeMany: (n) => `移除 ${n} 篇没有 PDF 的论文`,
  removeManySure: (n) => `从文献库中移除 ${n} 篇没有 PDF 的论文？再次点击以移除。`,
  removeManyHow: "有 PDF 的论文会保留：它们属于文献文件夹。",
  title: "标题",
  authors: "作者",
  authorsHow: "每行一位，姓在前：Fama, Eugene F.",
  year: "年份",
  venue: "期刊",
  doi: "DOI",
  doiChecked: "已由出版信息确认",
  doiUnchecked: "读取自 PDF；待出版信息确认",
  kind: "类型",
  abstract: "摘要",
  pdfs: "PDF",
  openPdf: "打开",
  notThisPaper: "另一篇论文",
  noPdfHere: "文献文件夹中没有其 PDF。",
  dataUsed: "使用的数据",
  page: (n) => `第 ${n} 页`,
  offered: (s) => `${s} 有一条记录可能是这篇论文：`,
  take: "是",
  notThis: "不是",
  foundAt: (s) => `信息来自 ${s}。`,
  notFound: "未找到出版信息。",
  failed: "上次查找出版信息失败。",
  sample: "样本",
  kinds: { article: "期刊论文", "working paper": "工作论文", book: "书籍", chapter: "章节", thesis: "学位论文", other: "其他" },
  more: (n) => `还有 ${n.toLocaleString()} 篇…`,
  sort: "排序",
  byRelevance: "最相关",
  byNewest: "最近添加",
  byYear: "年份",
  byTitle: "标题",
  cite: "引用",
  copy: "复制：",
  reference: "参考文献",
  copied: (what) => `已复制${what}。`,
  brokenTitle: "无法打开文献库",
  brokenHow: (f) =>
    `你的论文、笔记、标签和列表保存在 ${f}。frds 没有改动它。你可以恢复最新的备份（每天一份，保留七份），或新建一个文献库；无论哪种，原文件都会保留在旁边，改名为 papers-damaged-….sqlite。`,
  brokenNewer: (f) => `你的文献库（${f}）由更新版本的 frds 保存。frds 没有改动它；请更新 frds 后打开。`,
  brokenRestore: (d) => `恢复 ${d} 的备份`,
  brokenNew: "新建文献库",
  meaning: "按含义搜索",
  meaningHow: (m, size) => `${m}，从 Hugging Face 下载 ${size}；在本机运行，不发送任何内容。`,
  meaningHere: "在本机运行，不发送任何内容。",
  meaningOn: (size) => `开启（下载 ${size}）`,
  meaningOff: "关闭",
  meaningOnHere: "开启",
  meaningReady: "已开启：搜索也会按含义找到论文。",
  meaningStarting: "正在启动…",
  meaningFailed: (why) => `按含义搜索无法启动：${why}`,
  meaningDownloading: (what, d, t) => `正在下载 ${what}… ${d}，共 ${t}`,
  meaningReading: (d, t) => `正在按含义读取论文… 第 ${d} 篇，共 ${t} 篇`,
  byMeaning: "按含义匹配",
  sources: "来源",
  sourcesHow: "文献库中论文的来源。无论几个来源中有同一篇论文的 PDF，它都只出现一次。",
  offTerm: "关闭",
  offHow: "可暂时排除某个来源。其论文会被隐藏、不再生成简报，但不会丢失任何内容：重新开启后立即恢复。",
  stopHow: "会让 frds 忘记该文件夹。其论文仍留在文献库中，笔记和简报都保留，只是不再有其 PDF。重新添加该文件夹即可恢复。",
  switchHow: (on) => (on ? "在文献库中。关闭可暂时排除它，不会丢失任何内容。" : "已暂时排除。开启即可恢复其论文。"),
  leftOutNow: (name, n) => `${name} 已暂时排除：隐藏了 ${n} 篇论文，没有丢失任何内容。在“来源”中开启即可恢复。`,
  backNow: (name, n) => `${name} 已回到文献库：${n} 篇论文。`,
  rescanHow: "重新查找该文件夹中新增、修改或删除的 PDF。",
  stopUsingInstead: "如只想暂时隐藏，请改为关闭它。",
  manage: "管理…",
  importedSource: "导入",
  inProjects: (names) => names.join("、"),
  notInProject: "不在项目中",
  fromBibtex: "从 BibTeX 导入的论文",
  leftOut: "已排除",
  folderNotFound: "在这台电脑上找不到",
  sourcePapers: (n) => `${n} 篇论文`,
  rescan: "重新扫描",
  rescanning: (name) => `正在查找 ${name} 中新增和修改的 PDF…`,
  stopUsing: "停止使用",
  stopUsingSure: "确认停止使用",
  stopUsingHow: (n) => `frds 将忘记此文件夹并停止监视它。其 ${n} 篇论文仍留在文献库中，笔记和简报都保留，只是不再有这些 PDF（归入“没有 PDF”）。文件夹及其中的文件不受影响。`,
  anotherFolder: "其他文件夹",
  anotherFolderHow: "这台电脑上的任意文件夹。位于某个项目中的文件夹会成为该项目的文献文件夹。",
  addFolder: "添加文件夹…",
  added: (name, project) => (project ? `${name} 已成为 ${project} 的文献文件夹。读取后其论文会出现在这里。` : `${name} 已加入文献库。读取后其论文会出现在这里。`),
  alreadyIn: (name) => `已在文献库中，来自 ${name}。`,
  stoppedUsing: (name, n) => `已停止使用 ${name}。其 ${n} 篇论文已归入“没有 PDF”；重新添加该文件夹即可恢复 PDF。`,
  clearSources: "清除",
};

export function libWords(locale: string | undefined): LibWords {
  return locale?.startsWith("zh") ? zh : en;
}
