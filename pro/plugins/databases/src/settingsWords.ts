// The words of the connections (Settings ▸ Databases, and ⚙ beside a Databases tab).

export interface SettingsWords {
  needsPro: string;
  connections: string;
  add: string;
  empty: string;
  edit: string;
  editHint: (name: string) => string;
  listed: (ago: string) => string;
  notConnected: string;
  noPassword: string;
  noPasswordHint: string;
  ago: (seconds: number) => string;
  back: string;
  backHint: string;
  newTitle: string;
  url: string;
  urlHint: string;
  urlFilled: string;
  urlBad: string;
  urlPlaceholder: string;
  loadFailed: (why: string) => string;
  name: string;
  namePlaceholder: string;
  nameHint: string;
  kind: string;
  kinds: Record<string, string>;
  host: string;
  hostNote: string;
  port: string;
  database: string;
  user: string;
  password: string;
  passwordKept: string;
  passwordHint: string;
  tls: string;
  tlsHint: string;
  tlsChoices: Record<"verify" | "unverified" | "off", string>;
  tlsOffWarning: string;
  required: string;
  portRange: string;
  test: string;
  testHint: string;
  testing: string;
  works: (version: string) => string;
  save: string;
  saveHint: string;
  saving: string;
  saved: string;
  cancel: string;
  remove: string;
  removeLabel: string;
  removeHint: string;
  removeSure: string;
}

const en: SettingsWords = {
  needsPro: "Databases is part of frds Pro.",
  connections: "Connections",
  add: "Add connection…",
  empty: "No connections yet. Add a database server you have an account on; frds only reads from it.",
  edit: "Edit",
  editHint: (name) => `Edit ${name}`,
  listed: (ago) => `Tables listed ${ago}`,
  notConnected: "Not connected yet",
  noPassword: "No password kept",
  noPasswordHint: "frds asks for none when it connects; add one if the server needs it",
  ago: (s) =>
    s < 90
      ? "just now"
      : s < 5400
        ? `${Math.round(s / 60)} minutes ago`
        : s < 129600
          ? `${Math.round(s / 3600)} ${Math.round(s / 3600) === 1 ? "hour" : "hours"} ago`
          : `${Math.round(s / 86400)} ${Math.round(s / 86400) === 1 ? "day" : "days"} ago`,
  back: "Connections",
  backHint: "Back to the list of connections, leaving what is not saved",
  newTitle: "New connection",
  url: "Connection URL",
  urlHint: "Paste a postgresql:// URL to fill in the details",
  urlFilled: "Details filled in",
  urlBad: "Not a PostgreSQL URL",
  urlPlaceholder: "postgresql://…",
  loadFailed: (why) => `The connections could not be read: ${why}`,
  name: "Name",
  namePlaceholder: "As you call it",
  nameHint: "Left empty, the host is used",
  kind: "Type",
  kinds: { postgres: "PostgreSQL" },
  host: "Host",
  hostNote: "Behind a VPN or SSH? Connect to it on this computer first; frds does not open SSH tunnels yet.",
  port: "Port",
  database: "Database",
  user: "User name",
  password: "Password",
  passwordKept: "Kept; type to change it",
  passwordHint: "Kept in this computer's keychain and sent only to this server",
  tls: "Encryption",
  tlsHint: "Verifying the certificate proves the server is the one named; encrypting only does not prove it",
  tlsChoices: { verify: "Verify certificate (verify-full)", unverified: "Encrypt only (require)", off: "Off (disable)" },
  tlsOffWarning: "The password and the data would cross the network unencrypted. Choose this only for a server on this computer or a network you trust.",
  required: "Required",
  portRange: "From 1 to 65535",
  test: "Test",
  testHint: "Sign in to the server once, to check these details",
  testing: "Testing… If the server asks you to approve the sign-in on your phone, do it now.",
  works: (v) => `Signed in · ${v}`,
  save: "Save",
  saveHint: "Fill in the host, database and user name first",
  saving: "Saving…",
  saved: "Saved",
  cancel: "Cancel",
  remove: "Remove",
  removeLabel: "Remove connection",
  removeHint: "Its kept password and list of tables go too",
  removeSure: "Remove it and its password? Click again",
};

const zh: SettingsWords = {
  needsPro: "数据库是 frds Pro 的一部分。",
  connections: "连接",
  add: "添加连接…",
  empty: "尚无连接。添加一个您有账户的数据库服务器；frds 只从中读取。",
  edit: "编辑",
  editHint: (name) => `编辑 ${name}`,
  listed: (ago) => `${ago}列出表`,
  notConnected: "尚未连接",
  noPassword: "未保存密码",
  noPasswordHint: "连接时 frds 不发送密码；如果服务器需要，请添加一个",
  ago: (s) => (s < 90 ? "刚刚" : s < 5400 ? `${Math.round(s / 60)} 分钟前` : s < 129600 ? `${Math.round(s / 3600)} 小时前` : `${Math.round(s / 86400)} 天前`),
  back: "连接",
  backHint: "返回连接列表，未保存的内容将丢弃",
  newTitle: "新连接",
  url: "连接 URL",
  urlHint: "粘贴 postgresql:// URL 以填写详情",
  urlFilled: "已填写详情",
  urlBad: "不是 PostgreSQL URL",
  urlPlaceholder: "postgresql://…",
  loadFailed: (why) => `无法读取连接：${why}`,
  name: "名称",
  namePlaceholder: "您对它的称呼",
  nameHint: "留空则使用主机",
  kind: "类型",
  kinds: { postgres: "PostgreSQL" },
  host: "主机",
  hostNote: "需经 VPN 或 SSH 访问？请先在本机连上；frds 暂不打开 SSH 隧道。",
  port: "端口",
  database: "数据库",
  user: "用户名",
  password: "密码",
  passwordKept: "已保存；输入以更改",
  passwordHint: "保存在本机的钥匙串中，只发送给此服务器",
  tls: "加密",
  tlsHint: "验证证书可证明服务器就是所指定的那台；仅加密则不作此证明",
  tlsChoices: { verify: "验证证书（verify-full）", unverified: "仅加密（require）", off: "关闭（disable）" },
  tlsOffWarning: "密码和数据将以明文经过网络。仅在服务器位于本机或可信网络时选择此项。",
  required: "必填",
  portRange: "1 到 65535",
  test: "测试",
  testHint: "登录服务器一次，以检查这些详情",
  testing: "正在测试… 如果服务器要求您在手机上批准登录，请现在批准。",
  works: (v) => `已登录 · ${v}`,
  save: "保存",
  saveHint: "请先填写主机、数据库和用户名",
  saving: "正在保存…",
  saved: "已保存",
  cancel: "取消",
  remove: "移除",
  removeLabel: "移除连接",
  removeHint: "它保存的密码和表列表也会一并移除",
  removeSure: "移除它及其密码？请再次点击",
};

export function words(locale: string | undefined): SettingsWords {
  return locale?.startsWith("zh") ? zh : en;
}
