// The page's words, in the languages frds ships.

export interface Words {
  title: string;
  command: string;
  pickTitle(name: string): string;
  likely: string;
  noLikely: string;
  similar: string;
  similarHint: string;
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
  twoHint: string;
  hint: string;
  leftFile: string;
  rightFile: string;
  noneChosen: string;
  compareButton: string;
  pickBoth: string;
  sameFile: string;
  notSameKind: string;
  cannotCompare: string;
  up: string;
  filterFolder: string;
  projectFolders: string;
  noFolders: string;
  emptyFolder: string;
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
}

const en: Words = {
  title: "Compare",
  command: "Compare with…",
  pickTitle: (name) => `Compare ${name} with…`,
  likely: "Its other versions",
  noLikely: "No other versions found by name, beside it or in a backup folder.",
  similar: "Similar names",
  similarHint: "Named the same but for a tag such as initials or a country, so perhaps a version, perhaps another file.",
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
  twoHint: "Pick a file on each side: two versions of a script, a LaTeX source or a Word document.",
  hint: "Compare two versions of a script, a LaTeX source or a Word document",
  leftFile: "Left",
  rightFile: "Right",
  noneChosen: "none chosen",
  compareButton: "Compare",
  pickBoth: "Pick a file on each side.",
  sameFile: "That is the same file on both sides.",
  notSameKind: "Only files of the same kind can be compared.",
  cannotCompare: "This kind of file cannot be compared.",
  up: "Up a folder",
  filterFolder: "Filter this folder",
  projectFolders: "The project's folders",
  noFolders: "No project is open: browse for a file.",
  emptyFolder: "Nothing here.",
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
};

const zh: Words = {
  title: "比较",
  command: "与…比较",
  pickTitle: (name) => `将 ${name} 与…比较`,
  likely: "它的其他版本",
  noLikely: "按名称在同一文件夹或备份文件夹中未找到其他版本。",
  similar: "相似名称",
  similarHint: "除缩写或国家等标记外名称相同，可能是另一版本，也可能是另一文件。",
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
  twoHint: "在两侧各选一个文件：同一脚本、LaTeX 源文件或 Word 文档的两个版本。",
  hint: "比较脚本、LaTeX 源文件或 Word 文档的两个版本",
  leftFile: "左侧",
  rightFile: "右侧",
  noneChosen: "未选择",
  compareButton: "比较",
  pickBoth: "请在两侧各选一个文件。",
  sameFile: "两侧是同一个文件。",
  notSameKind: "只能比较同类文件。",
  cannotCompare: "无法比较这类文件。",
  up: "上一级文件夹",
  filterFolder: "筛选此文件夹",
  projectFolders: "项目的文件夹",
  noFolders: "没有打开的项目：请浏览选择文件。",
  emptyFolder: "此处为空。",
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
};

export function words(locale: string | undefined): Words {
  return locale?.startsWith("zh") ? zh : en;
}
