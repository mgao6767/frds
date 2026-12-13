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
  sample: string;
  frequency: string;
  size: string;
  filters: string;
  variables: string;
  fromSection(title: string): string;
  fromBody: string;
  data: string;
  details: string;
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
  runtimeReady: string;
  runtimeRemove: string;
  runtimeFaster: (size: string) => string;
  runtimeNotHere: string;
  recommended: string;
  measured(scores: string): string;
  download(size: string): string;
  useIt: string;
  remove: string;
  downloading(what: "runtime" | "model", done: string, total: string): string;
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
  takenOut(names: string): string;
  more(n: number): string;
}

const en: Words = {
  title: "Literature",
  hint: "What data the papers in your literature folders use",
  role: "Literature",
  panel: "Literature",
  papers: (n) => (n === 1 ? "1 paper" : `${n.toLocaleString()} papers`),
  reading: (d, t) => `Reading papers… ${d} of ${t}`,
  search: "Search titles and databases",
  list: "Papers",
  grid: "Grid",
  allDatabases: "All databases",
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
  sample: "Sample",
  frequency: "Frequency",
  size: "Size",
  filters: "Filters",
  variables: "Variables",
  fromSection: (t) => `Read from the data section, “${t}”.`,
  fromBody: "No data section heading was found; this was read from the body of the paper.",
  data: "Data",
  details: "Details",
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
  setupTitle: "The literature model",
  setupWhat: "The model reads each paper into a one-page brief: its question, theory, data, method, results and conclusions, by which the library is grouped and searched. Pick one on this computer, or use your own subscription.",
  close: "Close",
  onComputer: "A model on this computer",
  onComputerHow: "Pick one and frds downloads it, with llama.cpp to run it (about 35 MB; with an NVIDIA GPU, its CUDA build, about 770 MB and much faster), each checked against its published checksum. It runs on this computer; nothing is sent anywhere. Qwen4 35B-A3B reads a whole paper in about 2 minutes with a 10 GB NVIDIA GPU and 32 GB of memory; a smaller model reads only its main sections.",
  runtimeReady: "llama.cpp is here",
  runtimeRemove: "Remove",
  runtimeFaster: (size) => `Get its CUDA build for this NVIDIA GPU, about twice as fast (${size})`,
  runtimeNotHere: "There is no build of llama.cpp for this computer.",
  recommended: "Recommended",
  measured: (s) => `Measured on papers it had never seen: ${s}.`,
  download: (size) => `Download and use (${size})`,
  useIt: "Use it",
  remove: "Remove",
  downloading: (what, d, t) => `Downloading ${what === "runtime" ? "llama.cpp" : "the model"}… ${d} of ${t}`,
  inUseLocal: (f) => `In use: ${f}, on this computer.`,
  inUseHosted: (m) => `In use: ${m}, with your key.`,
  stopUsing: "Stop using it",
  ownSubscription: "Your own subscription",
  ownSubscriptionHow: "Or use a hosted model with your own key: each paper's text is then sent to that provider, and nothing else. The key is kept in this computer's keychain.",
  provider: "Provider",
  openaiCompatible: "OpenAI-compatible",
  endpoint: "Address",
  modelName: "Model",
  key: "Key",
  useSubscription: "Use it",
  takenOut: (names) => `The model checked this paper and took out ${names}: named, but not as data it uses.`,
  more: (n) => `${n.toLocaleString()} more…`,
};

const zh: Words = {
  title: "文献",
  hint: "文献文件夹中的论文使用了哪些数据",
  role: "文献",
  panel: "文献",
  papers: (n) => `${n.toLocaleString()} 篇论文`,
  reading: (d, t) => `正在读取论文… ${d} / ${t}`,
  search: "搜索标题和数据库",
  list: "论文",
  grid: "表格",
  allDatabases: "全部数据库",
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
  sample: "样本",
  frequency: "频率",
  size: "规模",
  filters: "筛选条件",
  variables: "变量",
  fromSection: (t) => `读取自数据部分“${t}”。`,
  fromBody: "未找到数据部分的标题；以下读取自正文。",
  data: "数据",
  details: "详情",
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
  setupTitle: "文献模型",
  setupWhat: "模型把每篇论文读成一页简报：研究问题、理论、数据、方法、结果与结论，文献库据此分组和检索。可选用本机模型，或您自己的订阅。",
  close: "关闭",
  onComputer: "本机上的模型",
  onComputerHow: "选择一个模型，frds 会下载它以及运行它的 llama.cpp（约 35 MB；有 NVIDIA GPU 时为其 CUDA 版本，约 770 MB，快得多），并按发布的校验值核对。模型在本机运行，不发送任何内容。Qwen4 35B-A3B 在 10 GB NVIDIA GPU 和 32 GB 内存下阅读全文每篇约 2 分钟；较小的模型只读主要部分。",
  runtimeReady: "已有 llama.cpp",
  runtimeRemove: "移除",
  runtimeFaster: (size) => `获取适用于此 NVIDIA GPU 的 CUDA 版本，约快一倍（${size}）`,
  runtimeNotHere: "没有适用于本机的 llama.cpp 版本。",
  recommended: "推荐",
  measured: (s) => `在未见过的论文上测得：${s}。`,
  download: (size) => `下载并使用（${size}）`,
  useIt: "使用",
  remove: "移除",
  downloading: (what, d, t) => `正在下载${what === "runtime" ? " llama.cpp" : "模型"}… ${d} / ${t}`,
  inUseLocal: (f) => `正在使用：本机上的 ${f}。`,
  inUseHosted: (m) => `正在使用：${m}（您的密钥）。`,
  stopUsing: "停止使用",
  ownSubscription: "您自己的订阅",
  ownSubscriptionHow: "也可以用您自己的密钥使用托管模型。此时每篇论文的文本会发送给该服务商，不发送其他内容。密钥保存在本机的钥匙串中。",
  provider: "服务商",
  openaiCompatible: "兼容 OpenAI",
  endpoint: "地址",
  modelName: "模型",
  key: "密钥",
  useSubscription: "使用",
  takenOut: (names) => `模型核对了本文，去掉了 ${names}：文中提到，但不是本文使用的数据。`,
  more: (n) => `还有 ${n.toLocaleString()} 篇…`,
};

export function words(locale: string | undefined): Words {
  return locale?.startsWith("zh") ? zh : en;
}
