// The words the page's frame uses; each part has its own (settingsWords.ts, browserWords.ts, queryWords.ts).

export interface Words {
  title: string;
  hint: string;
  /** The page with no connection yet. */
  emptyTitle: string;
  emptyText: string;
  addConnection: string;
}

const en: Words = {
  title: "Databases",
  hint: "Browse and query a remote database, read only",
  emptyTitle: "No connections yet",
  emptyText: "Add a database server you have an account on. frds lists its tables for you to browse and search, and runs your queries read only; nothing is ever written to the server.",
  addConnection: "Add connection…",
};

const zh: Words = {
  title: "数据库",
  hint: "浏览和查询远程数据库（只读）",
  emptyTitle: "尚无连接",
  emptyText: "添加一个您有账户的数据库服务器。frds 会列出它的表供您浏览和搜索，并以只读方式运行您的查询；从不向服务器写入任何内容。",
  addConnection: "添加连接…",
};

export function words(locale: string | undefined): Words {
  return locale?.startsWith("zh") ? zh : en;
}
