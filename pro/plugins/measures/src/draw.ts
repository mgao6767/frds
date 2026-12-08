// A formula typeset: written as TeX from its tree and set by KaTeX, with
// each field named with what it is when pointed at.

import katex from "katex";
import katexCss from "katex/dist/katex.min.css?raw";
import type { Step, Table } from "./catalogue.ts";
import type { Cmp, Node } from "./formula.ts";
import { h } from "./ui.ts";

/** The words a formula is written with, as TeX takes them. */
export interface MathWords {
  /** x, or y where x is missing: the two as TeX, put into words. */
  orMissing(x: string, y: string): string;
  where: string;
  otherwise: string;
  if: string;
  /** "same", for a sum over the records with the same value of something. */
  same: string;
}

/** Plain words inside a formula. */
const text = (s: string) =>
  `\\text{${s.replace(/[\\{}$&#%_^~]/g, (c) => (c === "\\" ? "\\textbackslash{}" : c === "^" ? "\\textasciicircum{}" : c === "~" ? "\\textasciitilde{}" : `\\${c}`))}}`;
/** A field's or a step's name. */
const name = (s: string) => `\\mathit{${s.replace(/_/g, "\\_")}}`;
const OPS: Record<Cmp, string> = { ">": ">", ">=": "\\ge", "<": "<", "<=": "\\le", "==": "=", "!=": "\\ne" };

/**
 * A step as TeX. `period` is the letter for the period ("t"); a field with a
 * description in `table` says it when pointed at.
 */
export function tex(step: Step, table: Table, w: MathWords, period = "t"): string {
  const field = (n: string, lag: number) => {
    // A field of the table is marked with its name: what it is is put on it once set (drawStep).
    const shown = table.fields[n] ? `\\htmlClass{ms-tf}{\\htmlData{field=${n}}{${name(n)}}}` : name(n);
    return lag ? `${shown}_{${period}-${lag}}` : shown;
  };
  const wrap = (s: string, mine: number, prec: number) => (mine < prec ? `\\left(${s}\\right)` : s);
  // A condition said as it is, where it is a comparison; else that it is not zero.
  const condition = (n: Node) => (n.kind === "cmp" ? `${show(n.left)} ${OPS[n.op]} ${show(n.right)}` : `${show(n, 1)} \\ne 0`);
  const show = (n: Node, prec = 0): string => {
    switch (n.kind) {
      case "num":
        return n.text;
      case "col":
        return field(n.name, n.lag);
      case "neg":
        return wrap(`-${show(n.of, 3)}`, 3, prec);
      case "cmp":
        // One where it holds, zero where it does not.
        return `\\mathbf{1}\\left[${condition(n)}\\right]`;
      case "call": {
        const a = n.args;
        if (n.fn === "log") return `\\ln\\left(${show(a[0])}\\right)`;
        if (n.fn === "abs") return `\\left|${show(a[0])}\\right|`;
        if (n.fn === "floor") return `\\left\\lfloor ${show(a[0])} \\right\\rfloor`;
        if (n.fn === "min" || n.fn === "max") return `\\${n.fn}\\left(${show(a[0])},\\, ${show(a[1])}\\right)`;
        if (n.fn === "if") return `\\begin{cases} ${show(a[1])} & ${text(`${w.if} `)}${condition(a[0])} \\\\ ${show(a[2])} & ${text(w.otherwise)} \\end{cases}`;
        if (n.fn === "only") return `\\left(${show(a[0])}\\;${text(w.where)}\\;${condition(a[1])}\\right)`;
        return `\\left(${w.orMissing(show(a[0]), show(a[1]))}\\right)`;
      }
      case "bin": {
        // A fraction stands by itself: what is above and below needs no brackets.
        // Full size at every depth: a fraction within a fraction would else be set small.
        if (n.op === "/") return `\\dfrac{${show(n.left)}}{${show(n.right)}}`;
        const p = n.op === "*" ? 2 : 1;
        const sign = n.op === "*" ? "\\times" : n.op;
        return wrap(`${show(n.left, p)} ${sign} ${show(n.right, n.op === "-" ? p + 1 : p)}`, p, prec);
      }
    }
  };
  const made = `\\mathbf{${step.name.replace(/_/g, "\\_")}}`;
  // A sum within a group: what is summed, and over which records.
  if (step.within) return `${made} = \\sum_{${text(`${w.same} `)}${show(step.within)},\\ ${period}} ${show(step.tree, 2)}`;
  return `${made} = ${show(step.tree)}`;
}

/** KaTeX's stylesheet, once, with its fonts from the plugin's own folder. Its own element: Markdown's has rules of its own. */
function addStyle(assetUrl: (relative: string) => string) {
  if (document.getElementById("frds-measures-katex")) return;
  const fonts = assetUrl("katex-fonts/");
  // Only the woff2 fonts are shipped; every webview frds runs in reads them.
  const css = katexCss.replace(/,\s*url\(fonts\/[^)]+\.(?:woff|ttf)\) format\("(?:woff|truetype)"\)/g, "").replace(/url\(fonts\//g, `url(${fonts}`);
  const s = document.createElement("style");
  s.id = "frds-measures-katex";
  s.textContent = css;
  document.head.appendChild(s);
}

/** A step as an equation, typeset. The formula as written is kept on the element (`data-formula`). */
export function drawStep(step: Step, table: Table, w: MathWords, assetUrl: (relative: string) => string): HTMLElement {
  addStyle(assetUrl);
  const el = h("div", { class: "ms-eq", "data-formula": `${step.name} = ${step.expr}`, title: step.label ?? "" });
  // Set as display maths, but in a line of its own text: a long sum (an index of ten terms) then
  // breaks after a + or a = to fit the page, where display mode would run off its right edge.
  katex.render(`\\displaystyle ${tex(step, table, w)}`, el, {
    displayMode: false,
    throwOnError: false,
    output: "html",
    strict: false,
    // Only the two commands the formulas are written with: a field's name, and the class that marks it.
    trust: (context) => context.command === "\\htmlData" || context.command === "\\htmlClass",
  });
  // What each field is, said when it is pointed at.
  el.querySelectorAll<HTMLElement>("[data-field]").forEach((f) => (f.title = table.fields[f.dataset.field ?? ""] ?? ""));
  return el;
}
