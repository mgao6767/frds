// The Sidebar's words, in English and Chinese: the connection, its state, the filter and the tree.

export interface BrowserWords {
  connection: string;
  connections: string;
  connect: string;
  disconnect: string;
  stop: string;
  refresh: string;
  refreshOff: string;
  notConnected: string;
  connecting: string;
  connectingAndListing: string;
  listing: string;
  connected: string;
  /** Said after the state, as "Connected · tables listed just now". */
  listedAgo: (seconds: number) => string;
  notListed: string;
  summary: (schemas: number, tables: number, columns: number) => string;
  approve: string;
  noPassword: string;
  addPassword: string;
  neverListed: string;
  connectedNeverListed: string;
  nothingReadable: string;
  noTables: string;
  filter: string;
  filterTip: string;
  tree: string;
  matched: (tables: number, columns: number) => string;
  showAll: (n: number) => string;
  refine: (n: number) => string;
  noMatch: string;
  loading: string;
  view: string;
  aboutRows: (n: string) => string;
  readableOf: (readable: number, tables: number) => string;
  lockedTable: string;
  lockedSchema: string;
  preview: string;
  tableTip: string;
  insertColumn: string;
  showLockedSchemas: (n: number) => string;
  hideLockedSchemas: (n: number) => string;
  showLockedTables: (n: number) => string;
  hideLockedTables: (n: number) => string;
  lockedTablesToo: string;
  more: (n: number) => string;
}

const en: BrowserWords = {
  connection: "Connection",
  connections: "Connections",
  connect: "Connect",
  disconnect: "Disconnect",
  stop: "Stop",
  refresh: "Refresh the list of tables",
  refreshOff: "Refresh the list of tables (connect first)",
  notConnected: "Not connected",
  connecting: "Connecting…",
  connectingAndListing: "Connecting… then listing tables",
  listing: "Listing tables…",
  connected: "Connected",
  listedAgo: (s) =>
    s < 90
      ? "tables listed just now"
      : s < 5400
        ? `tables listed ${Math.round(s / 60)} minutes ago`
        : s < 129600
          ? `tables listed ${Math.round(s / 3600)} hours ago`
          : `tables listed ${Math.round(s / 86400)} days ago`,
  notListed: "tables not listed yet",
  summary: (s, t, c) =>
    `${s.toLocaleString()} ${s === 1 ? "schema" : "schemas"}, ${t.toLocaleString()} ${t === 1 ? "table" : "tables"}, ${c.toLocaleString()} ${c === 1 ? "column" : "columns"}`,
  approve: "If the server asks you to approve the sign-in on your phone, do it now.",
  noPassword: "No password is kept for this connection.",
  addPassword: "Add password…",
  neverListed: "Connect to list this server's schemas, tables and columns. The list is kept on this computer, so you can browse it without connecting.",
  connectedNeverListed: "Refresh to list this server's schemas, tables and columns.",
  nothingReadable: "You may not read any table on this server.",
  noTables: "The server lists no tables.",
  filter: "Filter tables and columns",
  filterTip: "Filter tables and columns (Esc clears)",
  tree: "Schemas and tables",
  matched: (t, c) => {
    const parts = [
      t ? `${t.toLocaleString()} ${t === 1 ? "table" : "tables"}` : "",
      c ? `${c.toLocaleString()} ${c === 1 ? "column" : "columns"}` : "",
    ].filter(Boolean);
    return `${parts.join(" and ")} ${t + c === 1 ? "matches" : "match"}`;
  },
  showAll: (n) => `Show all ${n.toLocaleString()}`,
  refine: (n) => `${n.toLocaleString()} more; refine the filter`,
  noMatch: "No table or column matches.",
  loading: "Loading…",
  view: "View",
  aboutRows: (n) => `About ${n} rows`,
  readableOf: (r, t) => `${r.toLocaleString()} ${r === 1 ? "table" : "tables"} you may read of ${t.toLocaleString()}`,
  lockedTable: "You may not read this table",
  lockedSchema: "You may not read its tables",
  preview: "Preview (double-click)",
  tableTip: "Click to show its columns, double-click to preview its rows",
  insertColumn: "Click to put the name in the query",
  showLockedSchemas: (n) => `Show ${n.toLocaleString()} ${n === 1 ? "schema" : "schemas"} you can't read`,
  hideLockedSchemas: (n) => `Hide ${n.toLocaleString()} ${n === 1 ? "schema" : "schemas"} you can't read`,
  showLockedTables: (n) => `Show ${n.toLocaleString()} ${n === 1 ? "table" : "tables"} you can't read`,
  hideLockedTables: (n) => `Hide ${n.toLocaleString()} ${n === 1 ? "table" : "tables"} you can't read`,
  lockedTablesToo: "The tables you can't read in the other schemas too",
  more: (n) => `Show ${n.toLocaleString()} more`,
};

const zh: BrowserWords = {
  connection: "连接",
  connections: "连接设置",
  connect: "连接",
  disconnect: "断开",
  stop: "停止",
  refresh: "刷新表列表",
  refreshOff: "刷新表列表（需先连接）",
  notConnected: "未连接",
  connecting: "正在连接…",
  connectingAndListing: "正在连接…随后列出表",
  listing: "正在列出表…",
  connected: "已连接",
  listedAgo: (s) =>
    s < 90
      ? "表列表刚刚更新"
      : s < 5400
        ? `表列表更新于 ${Math.round(s / 60)} 分钟前`
        : s < 129600
          ? `表列表更新于 ${Math.round(s / 3600)} 小时前`
          : `表列表更新于 ${Math.round(s / 86400)} 天前`,
  notListed: "尚未列出表",
  summary: (s, t, c) => `${s.toLocaleString()} 个模式，${t.toLocaleString()} 个表，${c.toLocaleString()} 列`,
  approve: "如果服务器要求您在手机上批准登录，请现在批准。",
  noPassword: "此连接未保存密码。",
  addPassword: "添加密码…",
  neverListed: "连接后即可列出此服务器的模式、表和列。列表保存在本机，无需连接即可浏览。",
  connectedNeverListed: "刷新即可列出此服务器的模式、表和列。",
  nothingReadable: "您无权读取此服务器上的任何表。",
  noTables: "服务器未列出任何表。",
  filter: "筛选表和列",
  filterTip: "筛选表和列（Esc 清除）",
  tree: "模式和表",
  matched: (t, c) => {
    const parts = [t ? `${t.toLocaleString()} 个表` : "", c ? `${c.toLocaleString()} 列` : ""].filter(Boolean);
    return `匹配 ${parts.join("、")}`;
  },
  showAll: (n) => `显示全部 ${n.toLocaleString()} 个`,
  refine: (n) => `另有 ${n.toLocaleString()} 个；请细化筛选`,
  noMatch: "没有匹配的表或列。",
  loading: "正在加载…",
  view: "视图",
  aboutRows: (n) => `约 ${n} 行`,
  readableOf: (r, t) => `共 ${t.toLocaleString()} 个表，您可读取 ${r.toLocaleString()} 个`,
  lockedTable: "您无权读取此表",
  lockedSchema: "您无权读取其中的表",
  preview: "预览（双击）",
  tableTip: "单击显示其列，双击预览其行",
  insertColumn: "单击将名称放入查询",
  showLockedSchemas: (n) => `显示 ${n.toLocaleString()} 个您无权读取的模式`,
  hideLockedSchemas: (n) => `隐藏 ${n.toLocaleString()} 个您无权读取的模式`,
  showLockedTables: (n) => `显示 ${n.toLocaleString()} 个您无权读取的表`,
  hideLockedTables: (n) => `隐藏 ${n.toLocaleString()} 个您无权读取的表`,
  lockedTablesToo: "也包括其他模式中您无权读取的表",
  more: (n) => `再显示 ${n.toLocaleString()} 个`,
};

export function browserWords(locale: string | undefined): BrowserWords {
  return locale?.startsWith("zh") ? zh : en;
}
