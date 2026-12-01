// Lists text in the interface code that is not looked up with t(), so that
// nothing is left in English when frds shows another language.
//
//     node scripts/i18n-check.mjs [files...]
//
// It reports JSX text, text in attributes people read (title, placeholder,
// label, alt, aria-label), `label:` and `hint:` values, and other string or
// template literals that read like words ("Open the file"). Text that is not
// for people (a CSS class, a key, a command name) can be marked with a
// comment `i18n-ignore` on its line. Exits with 1 when anything is found.

import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import ts from "typescript";

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const SRC = path.join(ROOT, "src");
const SKIP_DIRS = [path.join(SRC, "i18n")];
const READ_ATTRS = new Set(["title", "placeholder", "label", "alt", "aria-label", "hint"]);
const READ_PROPS = new Set(["label", "hint", "title", "text", "message", "placeholder"]);
// Not text for people: where strings are names, keys, selectors or styles.
const CODE_ATTRS = new Set(["className", "key", "id", "type", "value", "href", "src", "style", "role", "name", "htmlFor", "lang", "data-line", "data-hit"]);
const CODE_CALLS = new Set([
  "t", "invoke", "listen", "emit", "querySelector", "querySelectorAll", "closest", "getItem", "setItem", "removeItem",
  "addEventListener", "removeEventListener", "startsWith", "endsWith", "includes", "split", "replace", "join", "test",
  "match", "matchAll", "indexOf", "lastIndexOf", "createElement", "getPropertyValue", "setProperty", "toLocaleDateString",
  "toLocaleTimeString", "load", "save", "Error", "log", "warn", "error", "classList", "add", "remove", "toggle", "has", "get", "set",
  "keyOf", "pluginUrl", "openPage", "dispatch", "RegExp", "localeCompare", "Intl", "NumberFormat", "matchMedia",
]);
const WORDS = /[A-Za-z]{2,}[,.:;!?]?\s+[A-Za-z]{2,}/;
// A word next to a space in a template: `Search: ${q}`, `${n} rows`.
const TEMPLATE_WORD = /[A-Za-z]{3,}[,.:;!?]?\s|\s[A-Za-z]{3,}/;
const LETTERS = /[A-Za-z]{2,}/;
// One word, as a label is: "Datasets", "Open…".
const CAPITALISED = /^[A-Z][a-z]{2,}[a-z ]*…?$/;

function files(dir) {
  const out = [];
  for (const e of fs.readdirSync(dir, { withFileTypes: true })) {
    const p = path.join(dir, e.name);
    if (e.isDirectory()) {
      if (!SKIP_DIRS.includes(p)) out.push(...files(p));
    } else if (/\.(tsx?)$/.test(e.name) && !e.name.endsWith(".d.ts")) out.push(p);
  }
  return out;
}

function calleeName(call) {
  const e = call.expression;
  if (ts.isIdentifier(e)) return e.text;
  if (ts.isPropertyAccessExpression(e)) return e.name.text;
  return "";
}

/** Whether the string at `node` is code rather than text for people. */
function isCode(node) {
  for (let p = node.parent, child = node; p; child = p, p = p.parent) {
    if (ts.isImportDeclaration(p) || ts.isExportDeclaration(p) || ts.isLiteralTypeNode(p) || ts.isTypeNode(p)) return true;
    if (ts.isJsxAttribute(p)) return CODE_ATTRS.has(p.name.getText()) || p.name.getText().startsWith("data-");
    if (ts.isCallExpression(p) || ts.isNewExpression(p)) {
      if (CODE_CALLS.has(calleeName(p))) return true;
      return false;
    }
    if (ts.isElementAccessExpression(p) && p.argumentExpression === child) return true;
    if (ts.isPropertyAssignment(p) && p.name === child) return true;
    if (ts.isCaseClause(p) && p.expression === child) return true;
    if (ts.isBinaryExpression(p) && [ts.SyntaxKind.EqualsEqualsEqualsToken, ts.SyntaxKind.ExclamationEqualsEqualsToken].includes(p.operatorToken.kind))
      return true;
    // An expression in an attribute belongs to that attribute: keep looking up.
    if (ts.isJsxExpression(p) && !ts.isJsxAttribute(p.parent)) return false;
    if (ts.isVariableDeclaration(p) || ts.isReturnStatement(p) || ts.isBlock(p)) return false;
  }
  return false;
}

const found = [];
const targets = process.argv.slice(2).map((f) => path.resolve(f));
for (const file of targets.length ? targets : files(SRC)) {
  const text = fs.readFileSync(file, "utf8");
  const lines = text.split("\n");
  const sf = ts.createSourceFile(file, text, ts.ScriptTarget.Latest, true, file.endsWith("x") ? ts.ScriptKind.TSX : ts.ScriptKind.TS);
  const report = (node, what) => {
    const { line } = sf.getLineAndCharacterOfPosition(node.getStart(sf));
    if (/i18n-ignore/.test(lines[line]) || (line > 0 && /i18n-ignore-next/.test(lines[line - 1]))) return;
    found.push(`${path.relative(ROOT, file)}:${line + 1}: ${what}`);
  };
  const visit = (node) => {
    if (ts.isJsxText(node)) {
      const s = node.text.trim();
      if (LETTERS.test(s)) report(node, `text "${s.slice(0, 70)}"`);
    } else if (ts.isJsxAttribute(node) && node.initializer && ts.isStringLiteral(node.initializer)) {
      const name = node.name.getText();
      if (READ_ATTRS.has(name) && LETTERS.test(node.initializer.text)) report(node, `${name}="${node.initializer.text.slice(0, 70)}"`);
      return;
    } else if (ts.isPropertyAssignment(node) && READ_PROPS.has(node.name.getText()) && (ts.isStringLiteral(node.initializer) || ts.isNoSubstitutionTemplateLiteral(node.initializer))) {
      if (LETTERS.test(node.initializer.text)) report(node, `${node.name.getText()}: "${node.initializer.text.slice(0, 70)}"`);
      return;
    } else if ((ts.isStringLiteral(node) || ts.isNoSubstitutionTemplateLiteral(node)) && (WORDS.test(node.text) || CAPITALISED.test(node.text)) && !isCode(node)) {
      report(node, `"${node.text.slice(0, 70)}"`);
    } else if (ts.isTemplateExpression(node) && !isCode(node)) {
      const parts = [node.head.text, ...node.templateSpans.map((s) => s.literal.text)].join(" ");
      if (TEMPLATE_WORD.test(parts)) report(node, `\`${node.getText(sf).slice(1, 70)}\``);
    }
    ts.forEachChild(node, visit);
  };
  visit(sf);
}

for (const f of found) console.log(f);
console.log(`\n${found.length} untranslated string${found.length === 1 ? "" : "s"}`);
process.exit(found.length ? 1 : 0);
