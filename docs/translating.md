# Translating frds

frds is in English and Simplified Chinese. The language follows the computer
unless it is chosen in Settings ▸ Appearance ▸ Language. Any Chinese locale
gets Simplified Chinese, the one Chinese translation so far.

## Where the words are

- **The window:** `src/i18n/`. `en/` holds the English messages, one file per
  area (`app`, `files`, `search`, `lineage`, `data`, `settings`, `common`).
  Each other language has a folder with the same files.
- **The Rust side:** `src-tauri/src/i18n.rs` covers the menu bar,
  notifications and error messages. Each entry there is
  `(key, English, Simplified Chinese)`.

Errors that come from Windows or DuckDB are shown as the system words them.

## Messages in the window

A message is a string, or a function of its arguments:

```ts
"search.results": (n: number) => `${n} result${n === 1 ? "" : "s"}`,
```

Use a function whenever a message has a number or a name in it. Then each
language can put the number where it belongs and word plurals its own way.
Don't build sentences from pieces in the code.

Look a message up with `t("search.results", n)`. The type checker makes every
language give every key, with the same arguments.

Rules:

- **Keys** are `area.camelCase`, such as `search.placeholder`.
- **Translate where text is shown, not where a constant is defined.** A table
  at the top of a file holds keys; the component calls `t()` when it renders.
- **Some English is code and must not be translated:**
  - filter words in the search box (`kind:`, `found:comments`, `def:`);
  - menu and command ids, CSS classes and `localStorage` keys;
  - the `cloud-only:` error marker;
  - file names and paths.
- **Numbers** go through `formatNumber`, and dates through `formatDate`.
- Changing the language redraws the window, so text worked out ahead of time
  is redone in the new language.

To check that nothing is left untranslated, run:

```
node scripts/i18n-check.mjs
```

It lists text in `src/` that is not looked up with `t()`. If a string is not
for people (a key, a selector), mark its line with `// i18n-ignore`.

## Simplified Chinese glossary

Use these words consistently. The style is plain and short, as in the
English. Use full-width punctuation in Chinese sentences (，。：；“”), and
keep code, file names, shortcuts and filter words as they are, with a space on
each side between Chinese and Latin text or numbers.

| English | 中文 |
|---|---|
| project | 项目 |
| project folder | 项目文件夹 |
| folder | 文件夹 |
| file | 文件 |
| dataset | 数据集 |
| script | 脚本 |
| paper | 论文 |
| text file | 文本文件 |
| notes (a file's note) | 备注 |
| tag | 标签 |
| variable | 变量 |
| column | 列 |
| row | 行 |
| label (of a variable) | 标签 |
| value | 值 |
| schema panel | 结构面板 |
| statistics | 统计 |
| search | 搜索 |
| smart folder | 智能文件夹 |
| result | 结果 |
| lineage | 数据血缘 |
| reads / writes | 读取 / 写入 |
| sets / changes / uses (a column) | 设置 / 修改 / 使用 |
| definition, defines | 定义 |
| function | 函数 |
| program (Stata) | 程序 |
| comment (in code) | 注释 |
| query | 查询 |
| filter | 筛选 |
| sort | 排序 |
| index (noun), indexing | 索引 |
| rescan | 重新扫描 |
| tab | 标签页 |
| pane | 窗格 |
| side bar | 侧边栏 |
| preview | 预览 |
| open / close | 打开 / 关闭 |
| settings | 设置 |
| plugin | 插件 |
| viewer | 查看器 |
| path variable | 路径变量 |
| cloud-only file | 仅在云端的文件 |
| download | 下载 |
| broken link | 失效链接 |
| orphan (dataset) | 孤立数据集 |
| duplicate | 重复 |
| job (a running program) | 任务 |
| theme | 主题 |
| light / dark | 浅色 / 深色 |
| follow the system | 跟随系统 |
