// The library's words, in the languages frds ships.

export interface LibWords {
  library: string;
  data: string;
  papers(n: number): string;
  search: string;
  searchHelp: string;
  syncing: string;
  all: string;
  thisProject: string;
  noPdf: string;
  toCheck: string;
  lists: string;
  newList: string;
  listName: string;
  tags: string;
  designs: string;
  databases: string;
  years: string;
  noFolder: string;
  noFolderHow: string;
  empty: string;
  noMatch: string;
  pick: string;
  importBib: string;
  imported(added: number, matched: number, skipped: number): string;
  exportBib: string;
  exportNotes: string;
  exported(where: string): string;
  notesExported(n: number): string;
  addPaper: string;
  lookUp: string;
  lookUpN(n: number): string;
  lookingUp(done: number, total: number): string;
  stop: string;
  lookupSettings: string;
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
  addToList: string;
  removeFromList: string;
  merge: string;
  mergeHow: string;
  clear: string;
  edit: string;
  done: string;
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
  tagsHow: string;
  note: string;
  noteHow: string;
  inLists: string;
  card: string;
  summary: string;
  summaryFromPdf: string;
  question: string;
  design: string;
  instrument: string;
  findings: string;
  conclusion: string;
  dataUsed: string;
  cardNone: string;
  cardWhy: string;
  notRead: string;
  page(n: number): string;
  offered(source: string): string;
  take: string;
  notThis: string;
  foundAt(source: string): string;
  notFound: string;
  failed: string;
  up: string;
  down: string;
  itemNote: string;
  listNote: string;
  deleteList: string;
  deleteListSure(name: string): string;
  designName: Record<string, string>;
  distil: string;
  distilHow: string;
  distilDone(n: number, of: number): string;
  distilRunning(model: string): string;
  distilOn: string;
  distilOff: string;
  distilled: string;
  distilledWhy(model: string): string;
  paperKind: string;
  kindName: Record<string, string>;
  methods: string;
  methodName: Record<string, string>;
  searchMethod: string;
  identification: string;
  sample: string;
  unit: string;
  period: string;
  countries: string;
  observations: string;
  sources: string;
  treatment: string;
  outcomes: string;
  mechanism: string;
  contribution: string;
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
  meaningOn(size: string): string;
  meaningOff: string;
  meaningOnHere: string;
  meaningReady: string;
  meaningStarting: string;
  meaningFailed(why: string): string;
  meaningDownloading(what: string, done: string, total: string): string;
  meaningReading(done: number, total: number): string;
  byMeaning: string;
}

const en: LibWords = {
  library: "Library",
  data: "Data",
  papers: (n) => (n === 1 ? "1 paper" : `${n.toLocaleString()} papers`),
  search: "Search the library (author:, year:2010-2020, design:iv…)",
  searchHelp:
    "Words must all match, in a paper's details, card, note or its PDF's text. \"A phrase\" in quotes; author:, title:, journal:, year:2015 or year:2010-2020 or year:>2015, tag:, list:, method: or design: (did, iv, rdd, event, synth, matching, natural, structural, fe; and once distilled experiment, theory, textual…), country:, unit:, type: (empirical, theory), period:2000-2010 (the sample's years), db: (a database's id such as crsp or compustat); OR between words; -word leaves out.",
  syncing: "Bringing the library up to date…",
  all: "All papers",
  thisProject: "This project",
  noPdf: "Without a PDF",
  toCheck: "Lookups to confirm",
  lists: "Lists",
  newList: "New list…",
  listName: "The list's name",
  tags: "Tags",
  designs: "Design",
  databases: "Data",
  years: "Years",
  noFolder: "No literature folder yet.",
  noFolderHow:
    "Right-click a folder of papers in the side bar and choose Use as literature folder. Every project's literature folders make one library: each paper once, however many copies of its PDF there are. You can also import a BibTeX file.",
  empty: "The library is empty. Its PDFs are being read, or import a BibTeX file.",
  noMatch: "No paper matches.",
  pick: "Pick a paper to see its card, notes and lists.",
  importBib: "Import BibTeX…",
  imported: (a, m, s) => `Imported: ${a} new, ${m} already in the library${s ? `, ${s} could not be read` : ""}.`,
  exportBib: "Export BibTeX…",
  exportNotes: "Export notes…",
  exported: (w) => `Saved as ${w}.`,
  notesExported: (n) => `Saved ${n} notes.`,
  addPaper: "Add a paper…",
  lookUp: "Look up",
  lookUpN: (n) => (n === 1 ? "Look up 1 paper" : `Look up ${n} papers`),
  lookingUp: (d, t) => `Looking up… ${d} of ${t}`,
  stop: "Stop",
  lookupSettings: "Lookup settings",
  lookupWhat: (s) =>
    `A lookup sends each paper's DOI, or its title and first author's family name, to ${s}, one a second, and fills in what the paper lacks: its DOI, journal, year and abstract. Never a PDF or its text, and never a value you typed.`,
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
  addToList: "Add to list",
  removeFromList: "Take out of this list",
  merge: "Merge",
  mergeHow: "These are one paper: keep the first, with the others' PDFs, tags, lists and notes.",
  clear: "Clear",
  edit: "Edit",
  done: "Done",
  remove: "Remove from library",
  removeSure: "Remove this paper, with its tags and note, from the library?",
  removeMany: (n) => `Remove ${n} without a PDF`,
  removeManySure: (n) => `Remove ${n} papers without a PDF, with their tags and notes, from the library? Click again to remove.`,
  removeManyHow: "Papers with a PDF stay: they are the literature folders'.",
  title: "Title",
  authors: "Authors",
  authorsHow: "One a line, family name first: Fama, Eugene F.",
  year: "Year",
  venue: "Journal",
  doi: "DOI",
  doiChecked: "Confirmed by a lookup",
  doiUnchecked: "Read from the PDF; a lookup confirms it",
  kind: "Kind",
  abstract: "Abstract",
  pdfs: "PDFs",
  openPdf: "Open",
  notThisPaper: "Another paper",
  noPdfHere: "No PDF in the literature folders.",
  tagsHow: "Tags, separated by commas",
  note: "Note",
  noteHow: "Your note on this paper (Markdown). Kept in the library, not in the project.",
  inLists: "In lists",
  card: "Card",
  summary: "Abstract",
  summaryFromPdf: "Abstract (from the PDF)",
  question: "Question",
  design: "Design",
  instrument: "Instrument",
  findings: "Findings",
  conclusion: "Conclusion",
  dataUsed: "Data used",
  cardNone: "Nothing found for the card yet.",
  cardWhy: "Each line is the paper's own sentence, with its page; a part not found is left out.",
  notRead: "Its PDF is not read yet.",
  page: (n) => `p. ${n}`,
  offered: (s) => `${s} has a record that may be this paper:`,
  take: "It is",
  notThis: "It is not",
  foundAt: (s) => `Details from ${s}.`,
  notFound: "Not found by a lookup.",
  failed: "The last lookup failed.",
  up: "Up",
  down: "Down",
  itemNote: "A note in this list",
  listNote: "What this list is for",
  deleteList: "Delete list",
  deleteListSure: (n) => `Delete the list “${n}”? Its papers stay in the library.`,
  designName: {
    did: "Diff-in-diff",
    iv: "IV",
    rdd: "RDD",
    event: "Event study",
    synth: "Synthetic control",
    matching: "Matching",
    natural: "Natural experiment",
    structural: "Structural",
    fe: "Fixed effects",
    experiment: "Experiment",
    "cross-section": "Regressions",
    textual: "Text analysis",
    ml: "Machine learning",
    theory: "Theory",
    "survey-data": "Survey data",
    "selection-model": "Selection model",
  },
  distil: "Distil papers",
  distilHow:
    "The literature model reads each PDF's abstract, introduction, data and methods, and conclusion, and records its kind, methods, identification, sample, question and findings, each with the paper's own words. Search them with method:did, country:china, unit:firm, type:theory or period:2000-2010. With a local model it stays on this computer, about 20 seconds a paper on a GPU; with a subscription, each paper's excerpt is sent to that service.",
  distilDone: (n, of) => `${n.toLocaleString()} of ${of.toLocaleString()} papers with a PDF distilled.`,
  distilRunning: (m) => `Distilling with ${m}…`,
  distilOn: "Distil papers",
  distilOff: "Stop distilling",
  distilled: "Distilled",
  distilledWhy: (m) => `Written by ${m}; each part kept only when the paper's own words, quoted with their page, bear it out.`,
  paperKind: "Kind",
  kindName: { empirical: "Empirical", theory: "Theory", "survey-of-literature": "Survey of the literature", methods: "Methods", other: "Other" },
  methods: "Methods",
  methodName: {
    did: "Diff-in-diff",
    "event-study": "Event study",
    iv: "IV",
    rdd: "RDD",
    "synthetic-control": "Synthetic control",
    matching: "Matching",
    "selection-model": "Selection model",
    "natural-experiment": "Natural experiment",
    experiment: "Experiment",
    structural: "Structural",
    "panel-fe": "Fixed effects",
    "cross-section": "Regressions",
    textual: "Text analysis",
    "machine-learning": "Machine learning",
    theory: "Theory",
    "survey-data": "Survey data",
  },
  searchMethod: "Find papers using this method",
  identification: "Identification",
  sample: "Sample",
  unit: "Unit",
  period: "Years",
  countries: "Countries",
  observations: "Observations",
  sources: "Data",
  treatment: "Treatment",
  outcomes: "Outcomes",
  mechanism: "Mechanism",
  contribution: "Contribution",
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
  meaningHow: (m, size) =>
    `A search also finds papers that say what you typed in other words. Each paper's title and abstract is turned into a vector by a small model, ${m} (${size}, Apache 2.0), run on this computer with llama.cpp; nothing is sent anywhere. Turning it on downloads the model from Hugging Face, checked against its published checksum. Searches with author:, quotes or other fields match words only.`,
  meaningOn: (size) => `Turn on (downloads ${size})`,
  meaningOff: "Turn off",
  meaningOnHere: "Turn on",
  meaningReady: "On: searches find papers by meaning too.",
  meaningStarting: "Starting…",
  meaningFailed: (why) => `Search by meaning could not start: ${why}`,
  meaningDownloading: (what, d, t) => `Downloading ${what}… ${d} of ${t}`,
  meaningReading: (d, t) => `Reading papers for meaning… ${d} of ${t}`,
  byMeaning: "Matched by meaning",
};

const zh: LibWords = {
  library: "文献库",
  data: "数据",
  papers: (n) => `${n.toLocaleString()} 篇论文`,
  search: "搜索文献库（author:、year:2010-2020、design:iv…）",
  searchHelp:
    "所有词语都须在论文的信息、卡片、笔记或 PDF 正文中出现。引号内为短语；可用 author:、title:、journal:、year:2015、year:2010-2020 或 year:>2015、tag:、list:、method: 或 design:（did、iv、rdd、event、synth、matching、natural、structural、fe；提炼后另有 experiment、theory、textual 等）、country:、unit:、type:（empirical、theory）、period:2000-2010（样本年份）、db:（数据库 id，如 crsp、compustat）；词语之间可用 OR；-词语 表示排除。",
  syncing: "正在更新文献库…",
  all: "全部论文",
  thisProject: "本项目",
  noPdf: "没有 PDF",
  toCheck: "待确认的查询",
  lists: "列表",
  newList: "新建列表…",
  listName: "列表名称",
  tags: "标签",
  designs: "研究设计",
  databases: "数据",
  years: "年份",
  noFolder: "尚无文献文件夹。",
  noFolderHow: "在侧边栏中右键点击论文所在的文件夹，选择“用作文献文件夹”。所有项目的文献文件夹组成一个文献库：每篇论文只出现一次，无论其 PDF 有多少份。也可以导入 BibTeX 文件。",
  empty: "文献库为空。正在读取其中的 PDF，或可导入 BibTeX 文件。",
  noMatch: "没有匹配的论文。",
  pick: "选择一篇论文，查看其卡片、笔记和所在列表。",
  importBib: "导入 BibTeX…",
  imported: (a, m, s) => `已导入：新增 ${a} 篇，${m} 篇已在文献库中${s ? `，${s} 条无法读取` : ""}。`,
  exportBib: "导出 BibTeX…",
  exportNotes: "导出笔记…",
  exported: (w) => `已保存为 ${w}。`,
  notesExported: (n) => `已保存 ${n} 份笔记。`,
  addPaper: "添加论文…",
  lookUp: "查询",
  lookUpN: (n) => `查询 ${n} 篇论文`,
  lookingUp: (d, t) => `正在查询… 第 ${d} 篇，共 ${t} 篇`,
  stop: "停止",
  lookupSettings: "查询设置",
  lookupWhat: (s) => `查询会将每篇论文的 DOI，或其标题和第一作者的姓，发送给 ${s}，每秒一次，并补全论文缺少的信息：DOI、期刊、年份和摘要。不会发送 PDF 或其正文，也不会改动你输入的内容。`,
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
  addToList: "加入列表",
  removeFromList: "移出此列表",
  merge: "合并",
  mergeHow: "这些是同一篇论文：保留第一篇，并合并其他论文的 PDF、标签、列表和笔记。",
  clear: "清除",
  edit: "编辑",
  done: "完成",
  remove: "从文献库中移除",
  removeSure: "将这篇论文及其标签和笔记从文献库中移除？",
  removeMany: (n) => `移除 ${n} 篇没有 PDF 的论文`,
  removeManySure: (n) => `从文献库中移除 ${n} 篇没有 PDF 的论文及其标签和笔记？再次点击以移除。`,
  removeManyHow: "有 PDF 的论文会保留：它们属于文献文件夹。",
  title: "标题",
  authors: "作者",
  authorsHow: "每行一位，姓在前：Fama, Eugene F.",
  year: "年份",
  venue: "期刊",
  doi: "DOI",
  doiChecked: "已由查询确认",
  doiUnchecked: "读取自 PDF；查询可确认",
  kind: "类型",
  abstract: "摘要",
  pdfs: "PDF",
  openPdf: "打开",
  notThisPaper: "另一篇论文",
  noPdfHere: "文献文件夹中没有其 PDF。",
  tagsHow: "标签，以逗号分隔",
  note: "笔记",
  noteHow: "你对这篇论文的笔记（Markdown）。保存在文献库中，不在项目里。",
  inLists: "所在列表",
  card: "卡片",
  summary: "摘要",
  summaryFromPdf: "摘要（来自 PDF）",
  question: "研究问题",
  design: "研究设计",
  instrument: "工具变量",
  findings: "发现",
  conclusion: "结论",
  dataUsed: "使用的数据",
  cardNone: "尚未找到卡片内容。",
  cardWhy: "每一条都是论文原句并注明页码；未找到的部分不显示。",
  notRead: "其 PDF 尚未读取。",
  page: (n) => `第 ${n} 页`,
  offered: (s) => `${s} 有一条记录可能是这篇论文：`,
  take: "是",
  notThis: "不是",
  foundAt: (s) => `信息来自 ${s}。`,
  notFound: "查询未找到。",
  failed: "上次查询失败。",
  up: "上移",
  down: "下移",
  itemNote: "在此列表中的备注",
  listNote: "此列表的用途",
  deleteList: "删除列表",
  deleteListSure: (n) => `删除列表“${n}”？其中的论文仍保留在文献库中。`,
  designName: {
    did: "双重差分",
    iv: "工具变量",
    rdd: "断点回归",
    event: "事件研究",
    synth: "合成控制",
    matching: "匹配",
    natural: "自然实验",
    structural: "结构模型",
    fe: "固定效应",
    experiment: "实验",
    "cross-section": "回归",
    textual: "文本分析",
    ml: "机器学习",
    theory: "理论",
    "survey-data": "调查数据",
    "selection-model": "样本选择模型",
  },
  distil: "提炼论文",
  distilHow:
    "文献模型阅读每篇 PDF 的摘要、引言、数据与方法和结论，记录其类型、方法、识别策略、样本、研究问题和发现，每项都附论文原句。可用 method:did、country:china、unit:firm、type:theory 或 period:2000-2010 搜索。使用本机模型时不离开本机，有显卡时每篇约 20 秒；使用订阅服务时，每篇的摘录会发送到该服务。",
  distilDone: (n, of) => `有 PDF 的 ${of.toLocaleString()} 篇论文中已提炼 ${n.toLocaleString()} 篇。`,
  distilRunning: (m) => `正在用 ${m} 提炼…`,
  distilOn: "提炼论文",
  distilOff: "停止提炼",
  distilled: "提炼",
  distilledWhy: (m) => `由 ${m} 写出；每项只有在论文原句（附页码）能印证时才保留。`,
  paperKind: "类型",
  kindName: { empirical: "实证", theory: "理论", "survey-of-literature": "文献综述", methods: "方法", other: "其他" },
  methods: "方法",
  methodName: {
    did: "双重差分",
    "event-study": "事件研究",
    iv: "工具变量",
    rdd: "断点回归",
    "synthetic-control": "合成控制",
    matching: "匹配",
    "selection-model": "样本选择模型",
    "natural-experiment": "自然实验",
    experiment: "实验",
    structural: "结构模型",
    "panel-fe": "固定效应",
    "cross-section": "回归",
    textual: "文本分析",
    "machine-learning": "机器学习",
    theory: "理论",
    "survey-data": "调查数据",
  },
  searchMethod: "查找使用此方法的论文",
  identification: "识别策略",
  sample: "样本",
  unit: "观测单位",
  period: "年份",
  countries: "国家",
  observations: "观测数",
  sources: "数据",
  treatment: "处理变量",
  outcomes: "结果变量",
  mechanism: "机制",
  contribution: "贡献",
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
  meaningHow: (m, size) =>
    `搜索时也会找到用其他措辞表达相同内容的论文。每篇论文的标题和摘要由一个小模型 ${m}（${size}，Apache 2.0）在本机通过 llama.cpp 转为向量；不会发送任何内容。开启时会从 Hugging Face 下载该模型，并按其公布的校验和核对。带 author:、引号或其他字段的搜索只匹配词语。`,
  meaningOn: (size) => `开启（下载 ${size}）`,
  meaningOff: "关闭",
  meaningOnHere: "开启",
  meaningReady: "已开启：搜索也会按含义找到论文。",
  meaningStarting: "正在启动…",
  meaningFailed: (why) => `按含义搜索无法启动：${why}`,
  meaningDownloading: (what, d, t) => `正在下载 ${what}… ${d}，共 ${t}`,
  meaningReading: (d, t) => `正在按含义读取论文… 第 ${d} 篇，共 ${t} 篇`,
  byMeaning: "按含义匹配",
};

export function libWords(locale: string | undefined): LibWords {
  return locale?.startsWith("zh") ? zh : en;
}
