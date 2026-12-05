// The plugin's words, in the languages frds ships. Database names and
// filters come from the engine's catalogue, in English.

export interface Words {
  title: string;
  hint: string;
  role: string;
  panel: string;
  papers(n: number): string;
  reading(done: number, total: number): string;
  search: string;
  list: string;
  grid: string;
  allDatabases: string;
  years: string;
  yearFrom: string;
  yearTo: string;
  noFolder: string;
  noFolderHow: string;
  noPdfs: string;
  noMatch: string;
  pickPaper: string;
  pending: string;
  cloud: string;
  readCloud: string;
  scanned: string;
  failed(why: string): string;
  nothingFound: string;
  openPdf: string;
  page(n: number): string;
  dataUsed: string;
  mentioned: string;
  mentionedHint: string;
  sample: string;
  period: string;
  frequency: string;
  size: string;
  filters: string;
  variables: string;
  markWrong: string;
  markRight: string;
  wrongHint: string;
  fromSection(title: string): string;
  fromBody: string;
  data: string;
  details: string;
  used: string;
  total: string;
  looksLike: string;
  notKnown: string;
  by: string;
  usedBy(n: number, total: number): string;
  noneUse(total: number): string;
  notReadYet(n: number): string;
  filtersApplied: string;
  columnsNamed: string;
  inPapers(n: number): string;
  family: Record<string, string>;
  modelOff: string;
  modelOn(name: string): string;
  modelChecking(name: string, done: number, total: number): string;
  setupTitle: string;
  setupWhat: string;
  close: string;
  onComputer: string;
  onComputerHow: string;
  runtimeNeeded: string;
  runtimeGet: string;
  runtimeGetting: string;
  runtimeReady: string;
  runtimeRemove: string;
  runtimeNotHere: string;
  recommended: string;
  measured(scores: string): string;
  copyLink: string;
  copied: string;
  chooseFile: string;
  checkingFile: string;
  inUseLocal(file: string): string;
  inUseHosted(model: string): string;
  stopUsing: string;
  ownSubscription: string;
  ownSubscriptionHow: string;
  provider: string;
  openaiCompatible: string;
  endpoint: string;
  modelName: string;
  key: string;
  useSubscription: string;
  byModel: string;
}

const en: Words = {
  title: "Literature",
  hint: "What data the papers in your literature folders use",
  role: "Literature",
  panel: "Literature",
  papers: (n) => (n === 1 ? "1 paper" : `${n.toLocaleString()} papers`),
  reading: (d, t) => `Reading papers… ${d} of ${t}`,
  search: "Search titles, authors, databases",
  list: "Papers",
  grid: "Grid",
  allDatabases: "All databases",
  years: "Years",
  yearFrom: "From year",
  yearTo: "To year",
  noFolder: "No literature folder yet.",
  noFolderHow: "Right-click a folder of papers in the side bar and choose Use as literature folder. Its PDFs, and those in the folders inside it, are read on this computer; nothing is sent anywhere.",
  noPdfs: "There are no PDFs in the literature folders.",
  noMatch: "No paper matches.",
  pickPaper: "Pick a paper to see what data it uses and where it says so.",
  pending: "Not read yet",
  cloud: "Only in the cloud: it is read when you ask, which downloads it.",
  readCloud: "Download and read",
  scanned: "This PDF has no text layer (a scan), so nothing could be read from it.",
  failed: (why) => `It could not be read: ${why}`,
  nothingFound: "No database or sample was found in it. It may be a theory paper, or describe its data in words the catalogue does not know.",
  openPdf: "Open PDF",
  page: (n) => `p. ${n}`,
  dataUsed: "Data used",
  mentioned: "Also mentioned",
  mentionedHint: "Named, but not as data this paper uses (in the literature it cites, for instance).",
  sample: "Sample",
  period: "Period",
  frequency: "Frequency",
  size: "Size",
  filters: "Filters",
  variables: "Variables",
  markWrong: "Wrong",
  markRight: "Not wrong",
  wrongHint: "Marked wrong: left out of the lists, the grid and datasets.",
  fromSection: (t) => `Read from the data section, “${t}”.`,
  fromBody: "No data section heading was found; this was read from the body of the paper.",
  data: "Data",
  details: "Details",
  used: "used",
  total: "Papers",
  looksLike: "Comes from",
  notKnown: "Not recognised as a known database by its path, file name or columns.",
  by: "by",
  usedBy: (n, t) => `${n} of ${t} papers in your literature use it`,
  noneUse: (t) => `None of the ${t} papers in your literature use it.`,
  notReadYet: (n) => (n === 1 ? "1 paper is not read yet." : `${n} papers are not read yet.`),
  filtersApplied: "Filters these papers apply",
  columnsNamed: "Its columns these papers name",
  inPapers: (n) => (n === 1 ? "1 paper" : `${n} papers`),
  family: {
    accounting: "Accounting",
    analysts: "Analysts",
    banking: "Banking",
    bonds: "Bonds",
    deals: "Deals",
    funds: "Funds",
    governance: "Governance",
    international: "International",
    macro: "Macro",
    market: "Market",
    options: "Options",
    ownership: "Ownership",
    patents: "Patents",
    platform: "Platform",
    survey: "Survey",
    text: "Text",
  },
  modelOff: "Model: off",
  modelOn: (n) => `Model: ${n}`,
  modelChecking: (n, d, t) => `Model: ${n}, checking ${d} of ${t}`,
  setupTitle: "A model to check what was found",
  setupWhat:
    "A language model can read each paper again and check the databases the rules found and the sample period, changing a finding only when it quotes the paper. Without one, Literature works as it does now.",
  close: "Close",
  onComputer: "A model on this computer",
  onComputerHow:
    "Download one of these files from its page (frds does not fetch models), then choose it here. It runs on this computer; nothing is sent anywhere. A GPU makes it fast (a few seconds a paper); on the processor alone a paper takes about a minute.",
  runtimeNeeded: "It runs with llama.cpp, about 35 MB, fetched once and checked.",
  runtimeGet: "Get llama.cpp",
  runtimeGetting: "Getting llama.cpp…",
  runtimeReady: "llama.cpp is here",
  runtimeRemove: "Remove",
  runtimeNotHere: "There is no build of llama.cpp for this computer.",
  recommended: "Recommended",
  measured: (s) => `Measured on papers it had never seen: ${s}.`,
  copyLink: "Copy download link",
  copied: "Copied",
  chooseFile: "Choose the model file…",
  checkingFile: "Checking the file…",
  inUseLocal: (f) => `In use: ${f}, on this computer.`,
  inUseHosted: (m) => `In use: ${m}, with your key.`,
  stopUsing: "Stop using it",
  ownSubscription: "Your own subscription",
  ownSubscriptionHow:
    "Use a hosted model with your own key instead. Each paper's excerpt (its opening, data section and the sentences naming a database) is then sent to that provider; nothing else is. The key is kept in this computer's keychain.",
  provider: "Provider",
  openaiCompatible: "OpenAI-compatible",
  endpoint: "Address",
  modelName: "Model",
  key: "Key",
  useSubscription: "Use it",
  byModel: "checked by the model",
};

const zh: Words = {
  title: "文献",
  hint: "文献文件夹中的论文使用了哪些数据",
  role: "文献",
  panel: "文献",
  papers: (n) => `${n.toLocaleString()} 篇论文`,
  reading: (d, t) => `正在读取论文… ${d} / ${t}`,
  search: "搜索标题、作者、数据库",
  list: "论文",
  grid: "表格",
  allDatabases: "全部数据库",
  years: "年份",
  yearFrom: "起始年份",
  yearTo: "截止年份",
  noFolder: "还没有文献文件夹。",
  noFolderHow: "在侧栏中右键点击存放论文的文件夹，选择“用作文献文件夹”。其中及其子文件夹中的 PDF 会在本机读取，不会发送到任何地方。",
  noPdfs: "文献文件夹中没有 PDF。",
  noMatch: "没有匹配的论文。",
  pickPaper: "选择一篇论文，查看它使用的数据及出处。",
  pending: "尚未读取",
  cloud: "仅在云端：需要时读取，会先下载。",
  readCloud: "下载并读取",
  scanned: "此 PDF 没有文字层（扫描件），无法读取内容。",
  failed: (why) => `无法读取：${why}`,
  nothingFound: "未找到数据库或样本信息。可能是理论文章，或用目录未收录的说法描述数据。",
  openPdf: "打开 PDF",
  page: (n) => `第 ${n} 页`,
  dataUsed: "使用的数据",
  mentioned: "另外提及",
  mentionedHint: "提到了，但不是本文使用的数据（例如在所引文献中）。",
  sample: "样本",
  period: "期间",
  frequency: "频率",
  size: "规模",
  filters: "筛选条件",
  variables: "变量",
  markWrong: "有误",
  markRight: "取消有误",
  wrongHint: "已标为有误：不计入列表、表格和数据集。",
  fromSection: (t) => `读取自数据部分“${t}”。`,
  fromBody: "未找到数据部分的标题；以下读取自正文。",
  data: "数据",
  details: "详情",
  used: "使用",
  total: "论文数",
  looksLike: "来自",
  notKnown: "根据路径、文件名或列名，未识别为已知数据库。",
  by: "依据",
  usedBy: (n, t) => `文献中 ${t} 篇论文有 ${n} 篇使用它`,
  noneUse: (t) => `文献中的 ${t} 篇论文都没有使用它。`,
  notReadYet: (n) => `${n} 篇论文尚未读取。`,
  filtersApplied: "这些论文采用的筛选条件",
  columnsNamed: "这些论文提到的列",
  inPapers: (n) => `${n} 篇论文`,
  family: {
    accounting: "会计",
    analysts: "分析师",
    banking: "银行",
    bonds: "债券",
    deals: "交易",
    funds: "基金",
    governance: "公司治理",
    international: "国际",
    macro: "宏观",
    market: "市场",
    options: "期权",
    ownership: "持股",
    patents: "专利",
    platform: "平台",
    survey: "调查",
    text: "文本",
  },
  modelOff: "模型：未使用",
  modelOn: (n) => `模型：${n}`,
  modelChecking: (n, d, t) => `模型：${n}，正在核对 ${d} / ${t}`,
  setupTitle: "用模型核对读取结果",
  setupWhat: "语言模型可以再次阅读每篇论文，核对规则找到的数据库和样本期间，只有在引用论文原文时才会更改结果。不使用模型时，文献功能照常工作。",
  close: "关闭",
  onComputer: "本机上的模型",
  onComputerHow: "从模型页面下载下列文件之一（frds 不会下载模型），然后在此选择。模型在本机运行，不发送任何内容。有 GPU 时较快（每篇几秒）；仅用处理器时每篇约一分钟。",
  runtimeNeeded: "模型通过 llama.cpp 运行，约 35 MB，只需获取一次并经过校验。",
  runtimeGet: "获取 llama.cpp",
  runtimeGetting: "正在获取 llama.cpp…",
  runtimeReady: "已有 llama.cpp",
  runtimeRemove: "移除",
  runtimeNotHere: "没有适用于本机的 llama.cpp 版本。",
  recommended: "推荐",
  measured: (s) => `在未见过的论文上测得：${s}。`,
  copyLink: "复制下载链接",
  copied: "已复制",
  chooseFile: "选择模型文件…",
  checkingFile: "正在检查文件…",
  inUseLocal: (f) => `正在使用：本机上的 ${f}。`,
  inUseHosted: (m) => `正在使用：${m}（您的密钥）。`,
  stopUsing: "停止使用",
  ownSubscription: "您自己的订阅",
  ownSubscriptionHow: "也可以用您自己的密钥使用托管模型。此时每篇论文的摘录（开头、数据部分及提到数据库的句子）会发送给该服务商，不发送其他内容。密钥保存在本机的钥匙串中。",
  provider: "服务商",
  openaiCompatible: "兼容 OpenAI",
  endpoint: "地址",
  modelName: "模型",
  key: "密钥",
  useSubscription: "使用",
  byModel: "经模型核对",
};

export function words(locale: string | undefined): Words {
  return locale?.startsWith("zh") ? zh : en;
}
