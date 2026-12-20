// The page's words, in the languages frds ships.

export interface Words {
  title: string;
  command: string;
  pickTitle(name: string): string;
  likely: string;
  noLikely: string;
  similar: string;
  others: string;
  filter: string;
  browse: string;
  identical: string;
  noneFound: string;
  reading: string;
  failed(why: string): string;
  cloudOnly(name: string): string;
  download: string;
  sideBySide: string;
  oneColumn: string;
  ignoreSpace: string;
  ignoreCase: string;
  hideComments: string;
  swap: string;
  changeFile: string;
  changeFiles: string;
  twoTitle: string;
  hint: string;
  leftFile: string;
  rightFile: string;
  noneChosen: string;
  compareButton: string;
  pickBoth: string;
  sameFile: string;
  notSameKind: string;
  cannotCompare: string;
  noFolders: string;
  prev: string;
  next: string;
  of(at: number, all: number): string;
  counts(c: { changed: number; added: number; deleted: number; moved: number }): string;
  same: string;
  showUnchanged(n: number): string;
  showMore(n: number): string;
  encoding(name: string, encoding: string): string;
  moved: string;
  movedHint: string;
  format: string;
  trackedLeft: string;
  trackedRight: string;
  large: string;
  timeout: string;
  modified(when: string): string;
  cell(table: number, row: number, col: number): string;
  footnote(n: number): string;
  endnote(n: number): string;
  remark(n: number): string;
  history: string;
  uncommitted: string;
  uncommittedHint: string;
  notCommitted: string;
  showOlder: string;
  openVersion: string;
  openVersionHint: string;
  wasNamed(path: string): string;
  version: string;
  versionNow: string;
  twoFiles: string;
  changesSince: string;
  sinceTitle: string;
  since: string;
  tags: string;
  recentCommits: string;
  noRepo: string;
  noChanges: string;
  nothingThen: string;
  changeLetter: Record<"added" | "modified" | "deleted" | "renamed", string>;
  changeKind: Record<"added" | "modified" | "deleted" | "renamed", string>;
  // Datasets.
  numbers: string;
  exact: string;
  within: string;
  toleranceHint: string;
  badTolerance: string;
  asText: string;
  rowsLine(left: number, right: number): string;
  rowCount(n: number): string;
  /** A workbook's sheet that was compared: the one shown in its tab. */
  sheet(name: string): string;
  pairedBy: string;
  wholeRows: string;
  changeKey: string;
  keyPick: string;
  keyApply: string;
  keyAuto: string;
  keyBadge: string;
  columnsTab: string;
  changedTab(n: number): string;
  onlyLeftTab(n: number): string;
  onlyRightTab(n: number): string;
  sameRows(n: number): string;
  colName: string;
  colType: string;
  colMissing: string;
  colMean: string;
  colRange: string;
  colChanged: string;
  colChange: Record<"added" | "dropped" | "retyped" | "relabelled", string>;
  noKey: string;
  keyRepeats: string;
  nothingPaired: string;
  capped(kept: number, total: number): string;
  dataSame: string;
  noRows: string;
  dataAtCommit: string;
}

const en: Words = {
  title: "Compare",
  command: "Compare with…",
  pickTitle: (name) => `Compare ${name} with…`,
  likely: "Its other versions",
  noLikely: "No other versions found by name, beside it or in a backup folder.",
  similar: "Similar names",
  others: "Other files",
  filter: "Find a file by name",
  browse: "Browse…",
  identical: "identical",
  noneFound: "No file of this kind has that in its name.",
  reading: "Comparing…",
  failed: (why) => `Could not compare: ${why}`,
  cloudOnly: (name) => `${name} is only in the cloud: comparing it downloads it.`,
  download: "Download and compare",
  sideBySide: "Side by side",
  oneColumn: "One column",
  ignoreSpace: "Ignore spaces",
  ignoreCase: "Ignore case",
  hideComments: "Hide comments",
  swap: "Swap sides",
  changeFile: "Compare with another…",
  changeFiles: "Choose other files…",
  twoTitle: "Compare two files",
  hint: "Compare two versions of a script, a LaTeX source, a Word document or a dataset",
  leftFile: "Left",
  rightFile: "Right",
  noneChosen: "none chosen",
  compareButton: "Compare",
  pickBoth: "Pick a file on each side.",
  sameFile: "That is the same file on both sides.",
  notSameKind: "Only files of the same kind can be compared.",
  cannotCompare: "This kind of file cannot be compared.",
  noFolders: "No project is open: browse for a file.",
  prev: "Previous change",
  next: "Next change",
  of: (at, all) => `${at} of ${all}`,
  counts: (c) =>
    [
      c.changed && `${c.changed} changed`,
      c.added && `${c.added} added`,
      c.deleted && `${c.deleted} deleted`,
      c.moved && `${c.moved} moved`,
    ]
      .filter(Boolean)
      .join(" · "),
  same: "The two files read the same.",
  showUnchanged: (n) => `Show ${n.toLocaleString()} unchanged`,
  showMore: (n) => `Show ${n.toLocaleString()} more`,
  encoding: (name, encoding) => `${name} is not UTF-8; it was read as ${encoding}.`,
  moved: "moved",
  movedHint: "Moved: go to where it is on the other side",
  format: "Only bold or italic changed",
  trackedLeft: "The older file has tracked changes; it is shown as it now reads, with insertions kept and deletions left out.",
  trackedRight: "The newer file has tracked changes; it is shown as it now reads, with insertions kept and deletions left out.",
  large: "These files are large: whole lines and paragraphs are compared, not the words within them.",
  timeout: "Comparing took too long, so some changes are shown as a block deleted and another added.",
  modified: (when) => `modified ${when}`,
  cell: (t, r, c) => `table ${t}, row ${r}, column ${c}`,
  footnote: (n) => `footnote ${n}`,
  endnote: (n) => `endnote ${n}`,
  remark: (n) => `comment ${n}`,
  history: "History in Git",
  uncommitted: "Uncommitted changes",
  uncommittedHint: "the file now against its last commit",
  notCommitted: "Not committed to Git yet.",
  showOlder: "Show older…",
  openVersion: "Open",
  openVersionHint: "Open the file as it was at this commit, read only",
  wasNamed: (path) => `then ${path}`,
  version: "Version",
  versionNow: "Now (the file on disk)",
  twoFiles: "Two files",
  changesSince: "Changes since…",
  sinceTitle: "Changes since a commit",
  since: "since",
  tags: "Tags",
  recentCommits: "Recent commits",
  noRepo: "The project has no Git repository.",
  noChanges: "Nothing in the project has changed since then.",
  nothingThen: "(none)",
  changeLetter: { added: "A", modified: "M", deleted: "D", renamed: "R" },
  changeKind: { added: "added", modified: "modified", deleted: "deleted", renamed: "renamed" },
  numbers: "Numbers",
  exact: "Exact",
  within: "Within",
  toleranceHint: "Numbers count as the same when they differ by no more than this share of the larger one, or by this much when both are below 1",
  badTolerance: "Enter a number such as 1e-6.",
  asText: "Compare as text",
  rowsLine: (l, r) => `${l.toLocaleString()} ${l === 1 ? "row" : "rows"} → ${r.toLocaleString()} ${r === 1 ? "row" : "rows"}`,
  rowCount: (n) => `${n.toLocaleString()} ${n === 1 ? "row" : "rows"}`,
  sheet: (name) => `sheet ${name}`,
  pairedBy: "Rows paired by",
  wholeRows: "Rows compared whole",
  changeKey: "Change…",
  keyPick: "Pair rows by these columns:",
  keyApply: "Pair rows",
  keyAuto: "Find for me",
  keyBadge: "key",
  columnsTab: "Columns",
  changedTab: (n) => `Changed rows (${n.toLocaleString()})`,
  onlyLeftTab: (n) => `Only on the left (${n.toLocaleString()})`,
  onlyRightTab: (n) => `Only on the right (${n.toLocaleString()})`,
  sameRows: (n) => `${n.toLocaleString()} ${n === 1 ? "row" : "rows"} the same`,
  colName: "Column",
  colType: "Type",
  colMissing: "Missing",
  colMean: "Mean",
  colRange: "Least – greatest",
  colChanged: "Values changed",
  colChange: { added: "added", dropped: "dropped", retyped: "type changed", relabelled: "label changed" },
  noKey: "No columns pick out one row on both sides, so whole rows are compared, numbers exactly as stored: a row that changed shows as one only on the left and one only on the right. Choose columns to pair rows by.",
  keyRepeats: "Those columns do not pick out one row on both sides, so whole rows are compared, numbers exactly as stored. Choose others to pair rows by.",
  nothingPaired: "No row on the left met a row on the right. The columns pairing rows may be written differently on each side.",
  capped: (kept, total) => `The first ${kept.toLocaleString()} of ${total.toLocaleString()} are kept to show.`,
  dataSame: "The two datasets hold the same rows and values.",
  noRows: "None.",
  dataAtCommit: "Datasets are compared as they are now, not at a commit.",
};

const zh: Words = {
  title: "比较",
  command: "与…比较",
  pickTitle: (name) => `将 ${name} 与…比较`,
  likely: "它的其他版本",
  noLikely: "按名称在同一文件夹或备份文件夹中未找到其他版本。",
  similar: "相似名称",
  others: "其他文件",
  filter: "按名称查找文件",
  browse: "浏览…",
  identical: "完全相同",
  noneFound: "没有名称包含此内容的同类文件。",
  reading: "正在比较…",
  failed: (why) => `无法比较：${why}`,
  cloudOnly: (name) => `${name} 仅在云端：比较时会下载。`,
  download: "下载并比较",
  sideBySide: "并排",
  oneColumn: "单栏",
  ignoreSpace: "忽略空格",
  ignoreCase: "忽略大小写",
  hideComments: "隐藏注释",
  swap: "交换左右",
  changeFile: "与其他文件比较…",
  changeFiles: "选择其他文件…",
  twoTitle: "比较两个文件",
  hint: "比较脚本、LaTeX 源文件、Word 文档或数据集的两个版本",
  leftFile: "左侧",
  rightFile: "右侧",
  noneChosen: "未选择",
  compareButton: "比较",
  pickBoth: "请在两侧各选一个文件。",
  sameFile: "两侧是同一个文件。",
  notSameKind: "只能比较同类文件。",
  cannotCompare: "无法比较这类文件。",
  noFolders: "没有打开的项目：请浏览选择文件。",
  prev: "上一处更改",
  next: "下一处更改",
  of: (at, all) => `第 ${at} 处，共 ${all} 处`,
  counts: (c) =>
    [c.changed && `${c.changed} 处修改`, c.added && `${c.added} 处新增`, c.deleted && `${c.deleted} 处删除`, c.moved && `${c.moved} 处移动`].filter(Boolean).join(" · "),
  same: "两个文件内容相同。",
  showUnchanged: (n) => `显示 ${n.toLocaleString()} 处未更改`,
  showMore: (n) => `再显示 ${n.toLocaleString()} 项`,
  encoding: (name, encoding) => `${name} 不是 UTF-8 编码，已按 ${encoding} 读取。`,
  moved: "已移动",
  movedHint: "已移动：转到另一侧的位置",
  format: "仅粗体或斜体有变化",
  trackedLeft: "较旧的文件含修订记录；按当前内容显示，保留插入、略去删除。",
  trackedRight: "较新的文件含修订记录；按当前内容显示，保留插入、略去删除。",
  large: "文件较大：只比较整行和整段，不比较其中的词。",
  timeout: "比较耗时过长，部分更改显示为删除一段、新增一段。",
  modified: (when) => `修改于 ${when}`,
  cell: (t, r, c) => `表 ${t}，第 ${r} 行第 ${c} 列`,
  footnote: (n) => `脚注 ${n}`,
  endnote: (n) => `尾注 ${n}`,
  remark: (n) => `批注 ${n}`,
  history: "Git 历史",
  uncommitted: "未提交的改动",
  uncommittedHint: "当前文件与上次提交比较",
  notCommitted: "尚未提交到 Git。",
  showOlder: "显示更早的…",
  openVersion: "打开",
  openVersionHint: "以只读方式打开此提交时的文件",
  wasNamed: (path) => `当时为 ${path}`,
  version: "版本",
  versionNow: "当前（磁盘上的文件）",
  twoFiles: "两个文件",
  changesSince: "自…以来的改动",
  sinceTitle: "自某次提交以来的改动",
  since: "自",
  tags: "标签",
  recentCommits: "最近的提交",
  noRepo: "此项目没有 Git 仓库。",
  noChanges: "自那时以来项目中没有改动。",
  nothingThen: "（无）",
  changeLetter: { added: "A", modified: "M", deleted: "D", renamed: "R" },
  changeKind: { added: "新增", modified: "修改", deleted: "删除", renamed: "重命名" },
  numbers: "数值",
  exact: "精确",
  within: "容差",
  toleranceHint: "两个数之差不超过较大者的这一比例（两者都小于 1 时，不超过这一数值）即视为相同",
  badTolerance: "请输入数字，例如 1e-6。",
  asText: "按文本比较",
  rowsLine: (l, r) => `${l.toLocaleString()} 行 → ${r.toLocaleString()} 行`,
  rowCount: (n) => `${n.toLocaleString()} 行`,
  sheet: (name) => `工作表 ${name}`,
  pairedBy: "配对行所用的列：",
  wholeRows: "按整行比较",
  changeKey: "更改…",
  keyPick: "按这些列配对行：",
  keyApply: "配对行",
  keyAuto: "自动查找",
  keyBadge: "键",
  columnsTab: "列",
  changedTab: (n) => `有改动的行（${n.toLocaleString()}）`,
  onlyLeftTab: (n) => `仅在左侧（${n.toLocaleString()}）`,
  onlyRightTab: (n) => `仅在右侧（${n.toLocaleString()}）`,
  sameRows: (n) => `${n.toLocaleString()} 行相同`,
  colName: "列",
  colType: "类型",
  colMissing: "缺失",
  colMean: "均值",
  colRange: "最小 – 最大",
  colChanged: "改动的值",
  colChange: { added: "新增", dropped: "删除", retyped: "类型改变", relabelled: "标签改变" },
  noKey: "没有哪些列能在两侧都唯一确定一行，因此按整行比较，数值按存储值精确比较：改动过的行会显示为仅在左侧的一行和仅在右侧的一行。可选择用于配对行的列。",
  keyRepeats: "这些列不能在两侧都唯一确定一行，因此按整行比较，数值按存储值精确比较。请选择其他列来配对行。",
  nothingPaired: "左侧没有任何一行与右侧配对。用于配对的列在两侧的写法可能不同。",
  capped: (kept, total) => `共 ${total.toLocaleString()} 行，保留前 ${kept.toLocaleString()} 行用于显示。`,
  dataSame: "两个数据集的行和值相同。",
  noRows: "无。",
  dataAtCommit: "数据集只按当前版本比较，不能按提交比较。",
};

export function words(locale: string | undefined): Words {
  return locale?.startsWith("zh") ? zh : en;
}
