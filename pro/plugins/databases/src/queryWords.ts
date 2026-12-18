// The words of the query part: the editor, Run and Stop, and the rows a query or a preview gave.

export interface QueryWords {
  run: string;
  runTip: string;
  stop: string;
  stopTip: string;
  noServer: string;
  noSql: string;
  readOnly: string;
  readOnlyTip: string;
  placeholder: string;
  sqlLabel: string;
  connecting: string;
  approve: string;
  running: string;
  received: (mb: string) => string;
  rows: (n: number) => string;
  milliseconds: (ms: number) => string;
  seconds: (s: string) => string;
  minutes: (m: number, s: number) => string;
  shownOf: (shown: number, all: number) => string;
  showMore: string;
  result: string;
  previewOf: (table: string) => string;
  rowNumber: string;
  openData: string;
  saveAs: string;
  saveParquet: string;
  saveCsv: string;
  saved: (path: string) => string;
  empty: string;
  noRows: string;
  failed: string;
  failedHint: string;
  connectHint: string;
  editConnection: string;
  stopped: string;
  actionFailed: string;
}

const en: QueryWords = {
  run: "Run",
  runTip: "Run · Ctrl+Enter",
  stop: "Stop",
  stopTip: "Stop the query; nothing more is read",
  noServer: "Choose a connection first",
  noSql: "Write a query first",
  readOnly: "Read only",
  readOnlyTip: "Queries run in a read-only transaction: nothing is ever written to the server.",
  placeholder: "Write a query; Ctrl+Enter runs it",
  sqlLabel: "SQL query",
  connecting: "Connecting…",
  approve: "If the server asks you to approve the sign-in (on your phone, say), do it now.",
  running: "Running…",
  received: (mb) => `Running… ${mb} MB received`,
  rows: (n) => `${n.toLocaleString()} ${n === 1 ? "row" : "rows"}`,
  milliseconds: (ms) => `${ms} ms`,
  seconds: (s) => `${s} s`,
  minutes: (m, s) => `${m} min ${s} s`,
  shownOf: (shown, all) => `${shown.toLocaleString()} of ${all.toLocaleString()} rows shown`,
  showMore: "Show more",
  result: "Query result",
  previewOf: (t) => `Preview of ${t}`,
  rowNumber: "Row",
  openData: "Open as dataset",
  saveAs: "Save as…",
  saveParquet: "Parquet…",
  saveCsv: "CSV…",
  saved: (p) => `Saved to ${p}`,
  empty: "Double-click a table to preview it, or write a query and press Run.",
  noRows: "The query gave no rows.",
  failed: "The query did not run",
  failedHint: "Change the query as the message says, then run it again.",
  connectHint: "If the server could not be reached or the sign-in failed, check the connection's details.",
  editConnection: "Edit connection…",
  stopped: "Stopped. Run the query again to get its rows.",
  actionFailed: "That did not work",
};

const zh: QueryWords = {
  run: "运行",
  runTip: "运行 · Ctrl+Enter",
  stop: "停止",
  stopTip: "停止查询；不再读取任何内容",
  noServer: "请先选择一个连接",
  noSql: "请先编写查询",
  readOnly: "只读",
  readOnlyTip: "查询在只读事务中运行：从不向服务器写入任何内容。",
  placeholder: "编写查询；按 Ctrl+Enter 运行",
  sqlLabel: "SQL 查询",
  connecting: "正在连接…",
  approve: "如果服务器要求您批准登录（例如在手机上），请现在批准。",
  running: "正在运行…",
  received: (mb) => `正在运行… 已收到 ${mb} MB`,
  rows: (n) => `${n.toLocaleString()} 行`,
  milliseconds: (ms) => `${ms} 毫秒`,
  seconds: (s) => `${s} 秒`,
  minutes: (m, s) => `${m} 分 ${s} 秒`,
  shownOf: (shown, all) => `已显示 ${shown.toLocaleString()} / ${all.toLocaleString()} 行`,
  showMore: "显示更多",
  result: "查询结果",
  previewOf: (t) => `${t} 的预览`,
  rowNumber: "行",
  openData: "作为数据集打开",
  saveAs: "另存为…",
  saveParquet: "Parquet…",
  saveCsv: "CSV…",
  saved: (p) => `已保存到 ${p}`,
  empty: "双击表以预览，或编写查询并点击“运行”。",
  noRows: "查询没有返回任何行。",
  failed: "查询未能运行",
  failedHint: "请按提示修改查询，然后再次运行。",
  connectHint: "如果无法连接服务器或登录失败，请检查连接的详细信息。",
  editConnection: "编辑连接…",
  stopped: "已停止。再次运行查询即可获取其行。",
  actionFailed: "操作未能完成",
};

export function queryWords(locale: string | undefined): QueryWords {
  return locale?.startsWith("zh") ? zh : en;
}
