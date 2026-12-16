// Words of the library's briefs and facets, in English and Chinese: the kinds of paper, the
// designs (ids as frds_pro_literature::brief::DESIGNS), the JEL fields, and the brief's parts.

export interface BriefWords {
  facet: { brief: string; kind: string; field: string; method: string; data: string; country: string; period: string; journal: string; published: string };
  /** The brief facet's values. */
  briefed: { yes: string; no: string };
  allValues(n: number): string;
  fewer: string;
  clearFacets: string;
  matchHow: string;
  kindName: Record<string, string>;
  designName: Record<string, string>;
  /** JEL fields by their first two characters, and by their letter. */
  jel: Record<string, string>;
  brief: string;
  question: string;
  motivation: string;
  theory: string;
  hypotheses: string;
  data: string;
  sources: string;
  sample: string;
  unit: string;
  size: string;
  period: string;
  countries: string;
  strategy: string;
  measures: string;
  results: string;
  mechanisms: string;
  robustness: string;
  contribution: string;
  limitations: string;
  implications: string;
  topics: string;
  briefBy(model: string, whole: boolean): string;
  noBrief: string;
  briefs: string;
  briefsHow: string;
  briefsDone(n: number, of: number): string;
  briefsRunning(model: string): string;
  briefsOn: string;
  instructions: string;
  briefsAgainTitle: string;
  instructionsFrds: string;
  instructionsOwn: string;
  instructionsEdit: string;
  instructionsOwnEdit: string;
  instructionsReset: string;
  instructionsSaved: string;
  briefsAgain: string;
  briefsAgainSure: string;
  briefsAgainStarted: string;
  briefsAgainHow: string;
  briefsOff: string;
  briefNow: string;
  briefAgainOne: string;
  briefSelected(n: number): string;
  briefAsked(n: number): string;
  searchThis: string;
}

const en: BriefWords = {
  facet: { brief: "Brief", kind: "Type", field: "Field", method: "Method", data: "Data", country: "Country", period: "Sample period", journal: "Journal", published: "Published" },
  briefed: { yes: "With a brief", no: "Without a brief" },
  allValues: (n) => `Show all ${n}`,
  fewer: "Show fewer",
  clearFacets: "Clear",
  matchHow: "Within a group any value matches; across groups all must.",
  kindName: { empirical: "Empirical", theory: "Theory", structural: "Structural", experiment: "Experiment", methods: "Methods", review: "Review" },
  designName: {
    did: "Difference in differences",
    event: "Event study",
    iv: "Instrumental variables",
    rdd: "Regression discontinuity",
    synth: "Synthetic control",
    matching: "Matching",
    selection: "Selection model",
    natural: "Natural experiment",
    "field-experiment": "Field experiment",
    "lab-experiment": "Lab experiment",
    survey: "Survey",
    structural: "Structural estimation",
    calibration: "Calibration",
    fe: "Panel regression",
    "cross-section": "Cross-sectional regression",
    "time-series": "Time series",
    "portfolio-sorts": "Portfolio sorts",
    "fama-macbeth": "Fama-MacBeth",
    textual: "Textual analysis",
    ml: "Machine learning",
    bunching: "Bunching",
    "case-study": "Case study",
    "meta-analysis": "Meta-analysis",
    theory: "Theory model",
    simulation: "Simulation",
  },
  jel: {
    A: "General economics", B: "History of thought", C: "Quantitative methods", D: "Microeconomics", E: "Macroeconomics", F: "International economics",
    G: "Financial economics", H: "Public economics", I: "Health, education, welfare", J: "Labor economics", K: "Law and economics", L: "Industrial organization",
    M: "Business, accounting", N: "Economic history", O: "Development and growth", P: "Economic systems", Q: "Agricultural, environmental", R: "Urban, regional, real estate",
    Y: "Miscellaneous", Z: "Other special topics",
    A1: "General economics", A2: "Economic education",
    C1: "Econometric methods", C2: "Single-equation models", C3: "Multiple-equation models", C4: "Statistical methods: special topics", C5: "Econometric modeling",
    C6: "Mathematical methods", C7: "Game theory", C8: "Data and software", C9: "Experiments",
    D0: "Microeconomics: general", D1: "Household behavior", D2: "Production and organizations", D3: "Distribution", D4: "Market structure, pricing, design", D5: "General equilibrium",
    D6: "Welfare economics", D7: "Collective decision-making", D8: "Information and uncertainty", D9: "Behavioral economics",
    E0: "Macroeconomics: general", E1: "Aggregative models", E2: "Consumption, saving, investment", E3: "Prices and business cycles", E4: "Money and interest rates",
    E5: "Monetary policy and central banking", E6: "Macroeconomic policy", E7: "Macro behavioral economics",
    F0: "International: general", F1: "Trade", F2: "International factor movements", F3: "International finance", F4: "International macroeconomics",
    F5: "International political economy", F6: "Globalization",
    G0: "Financial economics: general", G1: "Asset pricing and financial markets", G2: "Financial institutions and services", G3: "Corporate finance and governance",
    G4: "Behavioral finance", G5: "Household finance",
    H0: "Public economics: general", H1: "Structure of government", H2: "Taxation and subsidies", H3: "Fiscal policy and agents", H4: "Publicly provided goods",
    H5: "Government expenditures", H6: "Budget, deficit, debt", H7: "State and local government", H8: "Public economics: other",
    I0: "Health, education, welfare: general", I1: "Health", I2: "Education", I3: "Welfare and poverty",
    J0: "Labor: general", J1: "Demographic economics", J2: "Labor supply and demand", J3: "Wages and compensation", J4: "Particular labor markets",
    J5: "Unions and bargaining", J6: "Mobility, unemployment, migration", J7: "Discrimination", J8: "Labor standards",
    K0: "Law: general", K1: "Basic areas of law", K2: "Regulation and business law", K3: "Other areas of law", K4: "Legal system and illegal behavior",
    L0: "IO: general", L1: "Market structure and performance", L2: "Firm objectives and organization", L3: "Nonprofits and public enterprise", L4: "Antitrust",
    L5: "Regulation and industrial policy", L6: "Manufacturing", L7: "Primary products and construction", L8: "Services", L9: "Transportation and utilities",
    M0: "Business: general", M1: "Business administration", M2: "Business economics", M3: "Marketing and advertising", M4: "Accounting and auditing", M5: "Personnel economics",
    N1: "Macroeconomic history", N2: "Financial history", N3: "Labor and consumer history", N4: "Government and law history", N5: "Agricultural history", N7: "Business history",
    O1: "Economic development", O2: "Development policy", O3: "Innovation and technology", O4: "Growth and productivity", O5: "Country studies",
    P0: "Economic systems: general", P1: "Capitalist systems", P2: "Socialist and transition economies", P3: "Socialist institutions", P4: "Other economic systems", P5: "Comparative systems",
    Q0: "Agricultural, environmental: general", Q1: "Agriculture", Q2: "Renewable resources", Q3: "Nonrenewable resources", Q4: "Energy", Q5: "Environmental economics",
    R0: "Regional: general", R1: "Regional economics", R2: "Household analysis", R3: "Real estate and location", R4: "Transportation", R5: "Regional government",
    Z0: "Special topics: general", Z1: "Cultural economics and sociology", Z2: "Sports economics", Z3: "Tourism",
  },
  brief: "Brief",
  question: "Question",
  motivation: "Why it matters",
  theory: "Theory and mechanism",
  hypotheses: "Hypotheses and propositions",
  data: "Data",
  sources: "Sources",
  sample: "Sample",
  unit: "Unit",
  size: "Size",
  period: "Period",
  countries: "Countries",
  strategy: "Empirical strategy",
  measures: "Key measures",
  results: "Key results",
  mechanisms: "Mechanisms and heterogeneity",
  robustness: "Robustness",
  contribution: "Contribution",
  limitations: "Limitations",
  implications: "Conclusions and implications",
  topics: "Topics",
  briefBy: (m, whole) => `Written by ${m} from ${whole ? "the whole paper" : "the paper's abstract, introduction, data, methods and conclusion"}. Check numbers against the paper before citing them.`,
  noBrief: "No brief yet.",
  briefs: "Briefs",
  briefsHow:
    "The literature model reads each paper with a PDF and writes a one-page brief: the question and why it matters, the theory, the data, the empirical strategy, the key results with their sizes, the contribution and the limitations. The library is then grouped by type, field, method, data, country and sample period. A subscription model (Claude or GPT) also reads the whole paper, which is then sent to that service: with Claude Opus 5.5, about 30 seconds and $0.30 a paper. On this computer, Qwen4 35B-A3B reads the whole paper in about a minute with an NVIDIA GPU (3 minutes with another GPU) and 32 GB of memory, with briefs close to Claude's; a smaller model reads only the main sections, and its briefs are thinner.",
  briefsDone: (n, of) => `${n.toLocaleString()} of ${of.toLocaleString()} papers with a PDF briefed.`,
  briefsRunning: (m) => `Writing briefs with ${m}…`,
  briefsOn: "Write briefs",
  instructions: "Instructions to the model",
  briefsAgainTitle: "Write all briefs again",
  instructionsFrds: "Each brief is written to frds's instructions: what each part holds and how to write it. You can change them; what each field, kind of paper and method means is given with them.",
  instructionsOwn: "Briefs are written to your own instructions.",
  instructionsEdit: "Instructions to the model…",
  instructionsOwnEdit: "Your instructions to the model…",
  instructionsReset: "Back to frds's",
  instructionsSaved: "Saved: briefs written from now on follow them. Those written already stay until they are written again.",
  briefsAgain: "Start…",
  briefsAgainSure: "Click again to start",
  briefsAgainStarted: "Writing them again…",
  briefsAgainHow: "Each brief is shown until its new one is written.",
  briefsOff: "Stop writing briefs",
  briefNow: "Write its brief",
  briefAgainOne: "Write its brief again",
  briefSelected: (n) => `Write briefs for the ${n} selected`,
  briefAsked: (n) => (n === 1 ? "Its brief is being written." : `${n} briefs are being written.`),
  searchThis: "Show papers with this",
};

const zh: BriefWords = {
  facet: { brief: "简报", kind: "类型", field: "领域", method: "方法", data: "数据", country: "国家", period: "样本期间", journal: "期刊", published: "发表" },
  briefed: { yes: "有简报", no: "无简报" },
  allValues: (n) => `显示全部 ${n} 项`,
  fewer: "收起",
  clearFacets: "清除",
  matchHow: "同一组内满足任一值即可；不同组须同时满足。",
  kindName: { empirical: "实证", theory: "理论", structural: "结构估计", experiment: "实验", methods: "方法论", review: "综述" },
  designName: {
    did: "双重差分",
    event: "事件研究",
    iv: "工具变量",
    rdd: "断点回归",
    synth: "合成控制",
    matching: "匹配",
    selection: "选择模型",
    natural: "自然实验",
    "field-experiment": "田野实验",
    "lab-experiment": "实验室实验",
    survey: "问卷调查",
    structural: "结构估计",
    calibration: "校准",
    fe: "面板回归",
    "cross-section": "横截面回归",
    "time-series": "时间序列",
    "portfolio-sorts": "组合排序",
    "fama-macbeth": "Fama-MacBeth 回归",
    textual: "文本分析",
    ml: "机器学习",
    bunching: "聚束分析",
    "case-study": "案例研究",
    "meta-analysis": "元分析",
    theory: "理论模型",
    simulation: "模拟",
  },
  jel: {
    A: "一般经济学", B: "经济思想史", C: "数量方法", D: "微观经济学", E: "宏观经济学", F: "国际经济学",
    G: "金融经济学", H: "公共经济学", I: "健康、教育与福利", J: "劳动经济学", K: "法经济学", L: "产业组织",
    M: "工商管理与会计", N: "经济史", O: "发展与增长", P: "经济体制", Q: "农业与环境经济学", R: "城市、区域与房地产",
    Y: "其他类别", Z: "其他专题",
    A1: "一般经济学", A2: "经济学教育",
    C1: "计量方法", C2: "单方程模型", C3: "多方程模型", C4: "统计方法专题", C5: "计量建模",
    C6: "数学方法", C7: "博弈论", C8: "数据与软件", C9: "实验设计",
    D0: "微观经济学总论", D1: "家庭行为", D2: "生产与组织", D3: "分配", D4: "市场结构、定价与设计", D5: "一般均衡",
    D6: "福利经济学", D7: "集体决策", D8: "信息与不确定性", D9: "行为经济学",
    E0: "宏观经济学总论", E1: "总量模型", E2: "消费、储蓄与投资", E3: "价格与经济周期", E4: "货币与利率",
    E5: "货币政策与央行", E6: "宏观经济政策", E7: "宏观行为经济学",
    F0: "国际经济学总论", F1: "国际贸易", F2: "国际要素流动", F3: "国际金融", F4: "国际宏观经济学",
    F5: "国际政治经济学", F6: "全球化",
    G0: "金融经济学总论", G1: "资产定价与金融市场", G2: "金融机构与服务", G3: "公司金融与治理",
    G4: "行为金融", G5: "家庭金融",
    H0: "公共经济学总论", H1: "政府结构", H2: "税收与补贴", H3: "财政政策与经济主体", H4: "公共品",
    H5: "政府支出", H6: "预算、赤字与债务", H7: "地方政府", H8: "公共经济学其他",
    I0: "健康教育福利总论", I1: "健康", I2: "教育", I3: "福利与贫困",
    J0: "劳动经济学总论", J1: "人口经济学", J2: "劳动供求", J3: "工资与薪酬", J4: "特定劳动市场",
    J5: "工会与集体谈判", J6: "流动、失业与移民", J7: "歧视", J8: "劳动标准",
    K0: "法律总论", K1: "基本法律领域", K2: "监管与商法", K3: "其他法律领域", K4: "法律制度与违法行为",
    L0: "产业组织总论", L1: "市场结构与绩效", L2: "企业目标与组织", L3: "非营利与公共企业", L4: "反垄断",
    L5: "监管与产业政策", L6: "制造业", L7: "初级产品与建筑", L8: "服务业", L9: "交通与公用事业",
    M0: "工商管理总论", M1: "企业管理", M2: "企业经济学", M3: "市场营销与广告", M4: "会计与审计", M5: "人事经济学",
    N1: "宏观经济史", N2: "金融史", N3: "劳动与消费史", N4: "政府与法律史", N5: "农业史", N7: "企业史",
    O1: "经济发展", O2: "发展政策", O3: "创新与技术", O4: "增长与生产率", O5: "国别研究",
    P0: "经济体制总论", P1: "资本主义体制", P2: "社会主义与转型经济", P3: "社会主义制度", P4: "其他经济体制", P5: "比较经济体制",
    Q0: "农业与环境总论", Q1: "农业", Q2: "可再生资源", Q3: "不可再生资源", Q4: "能源", Q5: "环境经济学",
    R0: "区域经济学总论", R1: "区域经济学", R2: "家庭分析", R3: "房地产与区位", R4: "交通经济学", R5: "区域政府",
    Z0: "专题总论", Z1: "文化经济学与经济社会学", Z2: "体育经济学", Z3: "旅游经济学",
  },
  brief: "简报",
  question: "研究问题",
  motivation: "研究意义",
  theory: "理论与机制",
  hypotheses: "假说与命题",
  data: "数据",
  sources: "来源",
  sample: "样本",
  unit: "观测单位",
  size: "样本量",
  period: "期间",
  countries: "国家",
  strategy: "实证策略",
  measures: "关键变量",
  results: "主要结果",
  mechanisms: "机制与异质性",
  robustness: "稳健性",
  contribution: "贡献",
  limitations: "局限",
  implications: "结论与启示",
  topics: "主题",
  briefBy: (m, whole) => `由 ${m} 根据${whole ? "全文" : "论文的摘要、引言、数据、方法与结论"}撰写。引用数字前请与原文核对。`,
  noBrief: "尚无简报。",
  briefs: "简报",
  briefsHow:
    "文献模型阅读每篇有 PDF 的论文，撰写一页简报：研究问题与意义、理论、数据、实证策略、带效应大小的主要结果、贡献与局限。文献库随后可按类型、领域、方法、数据、国家与样本期间分组。订阅模型（Claude 或 GPT）阅读全文，全文会发送给该服务：使用 Claude Opus 5.5 时每篇约 30 秒、约 0.30 美元。在本机上，Qwen4 35B-A3B 阅读全文，有 NVIDIA GPU 时每篇约 1 分钟（其他 GPU 约 3 分钟），需 32 GB 内存，简报接近 Claude；较小的模型只阅读主要部分，简报较简略。",
  briefsDone: (n, of) => `有 PDF 的 ${of.toLocaleString()} 篇论文中已撰写 ${n.toLocaleString()} 篇简报。`,
  briefsRunning: (m) => `正在用 ${m} 撰写简报…`,
  briefsOn: "撰写简报",
  instructions: "给模型的指示",
  briefsAgainTitle: "重新撰写全部简报",
  instructionsFrds: "每份简报按 frds 的指示撰写：各部分写什么、怎么写。您可以修改；各字段、论文类型与方法的含义会随指示一并给出。",
  instructionsOwn: "简报按您自己的指示撰写。",
  instructionsEdit: "给模型的指示…",
  instructionsOwnEdit: "你给模型的指示…",
  instructionsReset: "恢复 frds 的指示",
  instructionsSaved: "已保存：此后撰写的简报按此指示。已写好的简报保留，直到重新撰写。",
  briefsAgain: "开始…",
  briefsAgainSure: "再点一次以开始",
  briefsAgainStarted: "正在重新撰写…",
  briefsAgainHow: "每份简报在新简报写好之前照常显示。",
  briefsOff: "停止撰写简报",
  briefNow: "撰写简报",
  briefAgainOne: "重新撰写简报",
  briefSelected: (n) => `为所选的 ${n} 篇撰写简报`,
  briefAsked: (n) => (n === 1 ? "正在撰写简报。" : `正在撰写 ${n} 篇简报。`),
  searchThis: "显示含此项的论文",
};

export function briefWords(locale: string): BriefWords {
  return locale.startsWith("zh") ? zh : en;
}

/** A JEL field's name: its two characters', else its letter's. */
export function fieldName(w: BriefWords, code: string): string {
  return `${code} ${w.jel[code] ?? w.jel[code[0]] ?? ""}`.trim();
}
