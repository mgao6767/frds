// A formula drawn: divisions as fractions, an earlier period as a
// subscript, each field named with what it is when pointed at.

import type { Step, Table } from "./catalogue.ts";
import type { Node } from "./formula.ts";
import { h } from "./ui.ts";

type Parts = (HTMLElement | string)[];

/**
 * A step as an equation. `period`: the letter for the period ("t");
 * `orMissing(value)`: the words for "value where missing".
 */
export function drawStep(step: Step, table: Table, period: string, orMissing: (value: string) => string, words: { where: string; otherwise: string; over: string; samePeriod: string } = { where: "where", otherwise: "otherwise", over: "over the records with the same", samePeriod: "in the period" }): HTMLElement {
  const field = (name: string, lag: number) => h("span", { class: "ms-f", title: table.fields[name] ?? "" }, name, lag ? h("sub", null, `${period}−${lag}`) : null);
  const wrap = (parts: Parts, mine: number, prec: number): Parts => (mine < prec ? ["(", ...parts, ")"] : parts);
  const plain = (parts: Parts) => parts.map((v) => (typeof v === "string" ? v : v.textContent)).join("");
  const show = (n: Node, prec = 0): Parts => {
    switch (n.kind) {
      case "num":
        return [n.text];
      case "col":
        return [field(n.name, n.lag)];
      case "neg":
        return wrap(["−", ...show(n.of, 3)], 3, prec);
      case "call":
        if (n.fn === "log") return ["ln(", ...show(n.args[0]), ")"];
        if (n.fn === "abs") return ["|", ...show(n.args[0]), "|"];
        if (n.fn === "floor") return ["⌊", ...show(n.args[0]), "⌋"];
        if (n.fn === "min" || n.fn === "max") return [`${n.fn}(`, ...show(n.args[0]), ", ", ...show(n.args[1]), ")"];
        if (n.fn === "if") return [h("span", { class: "ms-or" }, "(", ...show(n.args[1]), h("small", null, ` ${words.where} `), ...show(n.args[0]), h("small", null, `, ${words.otherwise} `), ...show(n.args[2]), ")")];
        if (n.fn === "only") return [h("span", { class: "ms-or" }, "(", ...show(n.args[0]), h("small", null, ` ${words.where} `), ...show(n.args[1]), ")")];
        return [h("span", { class: "ms-or" }, "(", ...show(n.args[0]), h("small", null, ` ${orMissing(plain(show(n.args[1])))}`), ")")];
      case "cmp":
        // One where it holds, zero where it does not: Iverson's bracket.
        return ["[", ...show(n.left), ` ${{ ">": ">", ">=": "≥", "<": "<", "<=": "≤", "==": "=", "!=": "≠" }[n.op]} `, ...show(n.right), "]"];
      case "bin": {
        // A fraction stands by itself: what is above and below needs no brackets.
        if (n.op === "/") return [h("span", { class: "ms-frac" }, h("span", { class: "ms-top" }, ...show(n.left)), h("span", { class: "ms-bottom" }, ...show(n.right)))];
        const p = n.op === "*" ? 2 : 1;
        const sign = n.op === "*" ? " × " : n.op === "-" ? " − " : " + ";
        return wrap([...show(n.left, p), sign, ...show(n.right, n.op === "-" ? p + 1 : p)], p, prec);
      }
    }
  };
  const made = h("span", { class: "ms-f ms-made", title: step.label ?? "" }, step.name);
  // A sum within a group: what is summed, and over which records.
  if (step.within) return h("div", { class: "ms-eq" }, made, " = Σ ", ...show(step.tree, 2), h("small", null, ` ${words.over} `), ...show(step.within), h("small", null, ` ${words.samePeriod}`));
  return h("div", { class: "ms-eq" }, made, " = ", ...show(step.tree));
}
