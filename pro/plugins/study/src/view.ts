// A study's plan (study.toml), shown as what it does: the steps in order, each
// said in words, its formulas and regression typeset, where data come from and
// go (each path opens in frds), and whether the compiled script still matches
// each step. Nothing is checked against the data here: that is the plan
// tools' job, when steps are added and when the plan is compiled.

import katex from "katex";
import katexCss from "katex/dist/katex.min.css?raw";
import { parse as parseToml } from "smol-toml";
import type { FileRef, ViewerContext, ViewerHandle } from "../../../../src/plugins/types.ts";
import { tex } from "../../measures/src/draw.ts";
import { parse as parseFormula } from "../../measures/src/formula.ts";
import { STYLES } from "./styles.ts";
import { type Words, words } from "./words.ts";

type Step = Record<string, unknown> & { id: string; kind: string };
interface Plan {
  study: { name?: string; language?: string; script?: string };
  steps: Step[];
}

/** The plan in a TOML file, or null when the file is not a study's plan. */
export function readPlan(text: string): Plan | null {
  let t: Record<string, unknown>;
  try {
    t = parseToml(text) as Record<string, unknown>;
  } catch {
    return null;
  }
  const study = t.study;
  const steps = t.step;
  if (!study || typeof study !== "object" || !Array.isArray(steps)) return null;
  if (!steps.every((s) => s && typeof s === "object" && typeof (s as Step).id === "string" && typeof (s as Step).kind === "string")) return null;
  return { study: study as Plan["study"], steps: steps as Step[] };
}

/** The mark the compiler puts on a step's section (spike/study/engine.mjs `mark`). */
export function mark(step: Step): string {
  const s = JSON.stringify(step);
  let h = 0x811c9dc5;
  for (let i = 0; i < s.length; i++) h = Math.imul(h ^ s.charCodeAt(i), 0x01000193);
  return (h >>> 0).toString(16).padStart(8, "0");
}

/** Each section of a compiled script: its step's id and mark. */
export function sections(script: string): Map<string, string> {
  const out = new Map<string, string>();
  for (const m of script.matchAll(/^(?:\*|#) --- ([a-z][a-z0-9_]*) \(\w+\) \[([0-9a-f]{8})\] ---$/gm)) out.set(m[1], m[2]);
  return out;
}

// --- Small DOM help ----------------------------------------------------------

type Child = Node | string | null | undefined | false;
function h<K extends keyof HTMLElementTagNameMap>(tag: K, props: Record<string, unknown> | null, ...children: (Child | Child[])[]) {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(props ?? {})) {
    if (v === undefined || v === null || v === false) continue;
    if (k.startsWith("on") && typeof v === "function") (el as unknown as Record<string, unknown>)[k] = v;
    else if (k === "class") el.className = String(v);
    else el.setAttribute(k, String(v));
  }
  for (const c of children.flat()) if (c !== null && c !== undefined && c !== false) el.append(c);
  return el;
}
const col = (name: string) => h("code", { class: "sp-col" }, name);
const list = (items: string[], w: Words) =>
  items.flatMap((x, i) => [i === 0 ? null : i === items.length - 1 ? ` ${w.and} ` : ", ", col(x)]);

function addStyles(ctx: ViewerContext) {
  if (!document.getElementById("frds-study-styles")) {
    const s = document.createElement("style");
    s.id = "frds-study-styles";
    s.textContent = STYLES;
    document.head.append(s);
  }
  if (!document.getElementById("frds-study-katex")) {
    const fonts = ctx.assetUrl("katex-fonts/");
    const css = katexCss.replace(/,\s*url\(fonts\/[^)]+\.(?:woff|ttf)\) format\("(?:woff|truetype)"\)/g, "").replace(/url\(fonts\//g, `url(${fonts}`);
    const s = document.createElement("style");
    s.id = "frds-study-katex";
    s.textContent = css;
    document.head.append(s);
  }
}

function typeset(latex: string, title: string): HTMLElement {
  const el = h("div", { class: "sp-eq", title });
  katex.render(`\\displaystyle ${latex}`, el, { displayMode: false, throwOnError: false, output: "html", strict: false, trust: (c) => c.command === "\\htmlData" || c.command === "\\htmlClass" });
  return el;
}

const mathName = (s: string) => `\\mathit{${s.replace(/_/g, "\\_")}}`;
const textName = (s: string) => `\\text{${s.replace(/_/g, "\\_")}}`;

// --- Conditions, said as a list ----------------------------------------------

type Cond = { kind: "cmp"; text: Node[] } | { kind: "and" | "or"; parts: Cond[] };
const OP: Record<string, string> = { "==": "=", "!=": "≠", ">=": "≥", "<=": "≤", ">": ">", "<": "<" };

/** A restriction's condition, read for showing; null when it cannot be read (the plan tools say why). */
function readCond(text: string): Cond | null {
  const toks: { t: string; v: string }[] = [];
  const re = /\s*(?:(\d+(?:\.\d+)?)|'([^']*)'|"([^"]*)"|(==|!=|>=|<=|>|<|\(|\))|([A-Za-z_][A-Za-z0-9_]*))/y;
  let at = 0;
  while (at < text.length && !/^\s*$/.test(text.slice(at))) {
    re.lastIndex = at;
    const m = re.exec(text);
    if (!m) return null;
    at = re.lastIndex;
    if (m[1] !== undefined) toks.push({ t: "num", v: m[1] });
    else if (m[2] !== undefined || m[3] !== undefined) toks.push({ t: "str", v: m[2] ?? m[3] });
    else if (m[4]) toks.push({ t: "op", v: m[4] });
    else if (/^(and|or)$/i.test(m[5])) toks.push({ t: m[5].toLowerCase(), v: m[5] });
    else toks.push({ t: "col", v: m[5] });
  }
  let i = 0;
  const side = (k: { t: string; v: string } | undefined): Node | null =>
    !k ? null : k.t === "col" ? col(k.v) : k.t === "str" ? h("span", { class: "sp-str" }, `'${k.v}'`) : k.t === "num" ? document.createTextNode(k.v) : null;
  const atom = (): Cond | null => {
    if (toks[i]?.v === "(") {
      i++;
      const e = or();
      if (toks[i++]?.v !== ")") return null;
      return e;
    }
    const l = side(toks[i++]);
    const op = toks[i++];
    const r = side(toks[i++]);
    if (!l || !r || op?.t !== "op" || !OP[op.v]) return null;
    return { kind: "cmp", text: [l, h("span", { class: "sp-op" }, OP[op.v]), r] };
  };
  const join = (kind: "and" | "or", next: () => Cond | null) => (): Cond | null => {
    const parts = [next()];
    while (toks[i]?.t === kind) (i++, parts.push(next()));
    if (parts.some((p) => !p)) return null;
    return parts.length === 1 ? parts[0] : { kind, parts: parts as Cond[] };
  };
  const and = join("and", atom);
  const or = join("or", and);
  const tree = or();
  return tree && i === toks.length ? tree : null;
}

function showCond(c: Cond, w: Words): HTMLElement {
  if (c.kind === "cmp") return h("span", null, ...c.text);
  if (c.kind === "and") return h("ul", { class: "sp-conds" }, c.parts.map((p) => h("li", null, showCond(p, w))));
  return h("span", null, `${w.orAny}: `, h("ul", { class: "sp-conds" }, c.parts.map((p) => h("li", null, showCond(p, w)))));
}

// --- The view -------------------------------------------------------------------

export async function mountPlan(element: HTMLElement, file: FileRef, ctx: ViewerContext): Promise<ViewerHandle> {
  const text = await ctx.readText();
  const plan = readPlan(text);
  // Any other TOML file: frds shows it as text.
  if (!plan) throw new Error("not a study plan");
  addStyles(ctx);
  const w = words(ctx.locale);
  const dir = file.path.slice(0, Math.max(file.path.lastIndexOf("/"), file.path.lastIndexOf("\\")) + 1);
  const sep = file.path.includes("\\") ? "\\" : "/";
  const open = (relative: string) => ctx.openFile(dir + relative.split("/").join(sep));
  const fileLink = (relative: string) => h("a", { onclick: () => open(relative), title: relative }, relative);

  const lang = plan.study.language === "stata" ? "stata" : "python";
  const scriptPath = plan.study.script ? `${plan.study.script}.${lang === "stata" ? "do" : "py"}` : null;
  const script = scriptPath && ctx.readNearby ? await ctx.readNearby(scriptPath) : null;
  const compiled = script ? sections(script) : null;

  const root = h("div", { class: `sp${ctx.theme() === "dark" ? " dark" : ""}` });
  const unTheme = ctx.onThemeChange((t) => root.classList.toggle("dark", t === "dark"));
  const wrap = h("div", { class: "sp-wrap" });
  root.append(wrap);

  // --- Head: the study, where it compiles to, and whether the script is still the plan.
  const stateOf = (s: Step) => (!compiled ? null : !compiled.has(s.id) ? "missing" : compiled.get(s.id) === mark(s) ? "same" : "changed");
  const changed = plan.steps.filter((s) => stateOf(s) !== "same").length;
  const extra = compiled ? [...compiled.keys()].filter((id) => !plan.steps.some((s) => s.id === id)) : [];
  const status = !scriptPath
    ? null
    : !compiled
      ? h("div", { class: "sp-status warn" }, h("span", { class: "sp-dot" }), w.status.none(scriptPath))
      : h(
          "div",
          { class: `sp-status ${changed || extra.length ? "warn" : "ok"}` },
          h("span", { class: "sp-dot" }),
          h("span", null, changed ? w.status.changed(changed, scriptPath) : w.status.same(scriptPath), extra.length ? ` ${w.status.extra(extra.join(", "))}` : ""),
        );
  const planTab = h("button", { class: "on" }, w.plan);
  const textTab = h("button", null, w.text);
  wrap.append(
    h(
      "header",
      { class: "sp-head" },
      h("div", { class: "sp-kicker" }, w.kicker),
      h("h1", null, plan.study.name ?? file.name),
      h("div", { class: "sp-meta" }, w.steps(plan.steps.length), scriptPath ? ` · ${w.compiledTo(w.lang[lang])} ` : "", scriptPath ? fileLink(scriptPath) : ""),
      status,
      h("div", { class: "sp-note" }, w.verified),
      h("div", { class: "sp-tabs" }, planTab, textTab),
    ),
  );

  // --- The steps.
  const cards = new Map<string, HTMLElement>();
  const goTo = (id: string) => {
    const c = cards.get(id);
    if (!c) return;
    c.scrollIntoView({ block: "center", behavior: "smooth" });
    c.classList.add("flash");
    setTimeout(() => c.classList.remove("flash"), 900);
  };
  const stepLink = (id: unknown) => h("button", { class: "sp-link", onclick: () => goTo(String(id)) }, String(id));
  const roles = new Map<string, { entity?: string; time?: string }>();
  const steps = h("ol", { class: "sp-steps" });
  plan.steps.forEach((s, n) => {
    const kind = ["load", "restrict", "construct", "merge", "regress"].includes(s.kind) ? s.kind : "load";
    const inputs = s.kind === "merge" ? [s.left, s.right] : s.kind === "load" ? [] : [s.from];
    const r = s.kind === "load" ? ((s.roles as { entity?: string; time?: string }) ?? {}) : roles.get(String(s.kind === "merge" ? s.left : s.from)) ?? {};
    roles.set(s.id, r);
    const state = stateOf(s);
    const body = h("div", { class: "sp-body" });
    const p = (...c: Child[]) => body.append(h("p", null, ...c));
    switch (s.kind) {
      case "load":
        p(`${w.reads} `, fileLink(String(s.file)), ".");
        if (r.entity) body.append(h("div", { class: "sp-chips" }, h("span", { class: "sp-chip" }, h("b", null, "entity"), r.entity), r.time ? h("span", { class: "sp-chip" }, h("b", null, "time"), r.time) : null));
        if (r.entity) p(h("span", { class: "sp-from" }, w.rowIs(r.entity, r.time)));
        break;
      case "restrict": {
        if (s.keep !== undefined) {
          const c = readCond(String(s.keep));
          p(`${w.keeps}:`);
          body.append(c ? (c.kind === "and" ? showCond(c, w) : h("ul", { class: "sp-conds" }, h("li", null, showCond(c, w)))) : h("p", null, h("code", null, String(s.keep))));
        }
        const latest = s.latest as { by?: string } | undefined;
        if (latest?.by && r.entity && r.time) p(w.latest(r.entity, r.time, latest.by));
        break;
      }
      case "construct": {
        p(`${w.makes}:`);
        const math = h("div", { class: "sp-math" });
        for (const [name, formula] of Object.entries((s.define as Record<string, string>) ?? {})) {
          try {
            const step = { name, label: null, expr: String(formula), tree: parseFormula(String(formula)), within: null };
            const table = { fields: {} } as unknown as Parameters<typeof tex>[1];
            math.append(typeset(tex(step, table, { orMissing: (x, y) => `${x}\\;\\text{or}\\;${y}\\;\\text{if missing}`, where: "where", otherwise: "otherwise", if: "if", same: "same" }, "t"), `${name} = ${formula}`));
          } catch {
            math.append(h("div", null, h("code", null, `${name} = ${formula}`)));
          }
        }
        body.append(math);
        break;
      }
      case "merge": {
        const keys = (s.on as string[]) ?? [];
        const rel = w.relation[String(s.expect)]?.(String(s.left), String(s.right));
        p(stepLink(s.left), " ⋈ ", stepLink(s.right), ` ${w.on} `, ...list(keys, w), rel ? `: ${rel} (${s.expect}).` : ".");
        const keep = w.keep[String(s.keep)];
        if (keep) p(keep(String(s.left)));
        break;
      }
      case "regress": {
        const x = (s.x as string[]) ?? [];
        const fe = (s.fe as string[]) ?? [];
        const cl = (s.cluster as string[]) ?? [];
        const greek = ["\\alpha", "\\gamma", "\\delta", "\\eta", "\\lambda"];
        const rhs = [...x.map((v, i) => `\\beta_{${i + 1}}\\, ${mathName(v)}`), ...fe.map((f, i) => `${greek[i % greek.length]}_{${textName(f)}}`), "\\varepsilon"];
        p(`${w.model}:`);
        body.append(h("div", { class: "sp-math" }, typeset(`${mathName(String(s.y))} = ${rhs.join(" + ")}`, `${s.y} ~ ${x.join(" + ")}${fe.length ? ` | ${fe.join(" + ")}` : ""}`)));
        p(fe.length ? w.fe(fe.join(` ${w.and} `)) : w.noFe, "; ", cl.length ? w.cluster(cl.join(` ${w.and} `)) : w.noCluster, ".");
        if (s.table) p(`${w.table}: `, fileLink(String(s.table)));
        break;
      }
      default:
        body.append(h("pre", { class: "sp-text" }, JSON.stringify(s, null, 2)));
    }
    if (s.save) p(`${w.saves} `, fileLink(String(s.save)), ".");
    const card = h(
      "div",
      { class: "sp-card" },
      h(
        "div",
        { class: "sp-card-head" },
        h("span", { class: "sp-kind" }, w.kinds[kind] ?? s.kind),
        h("code", { class: "sp-id" }, s.id),
        inputs.length && s.kind !== "merge" ? h("span", { class: "sp-from" }, `${w.from} `, ...inputs.map(stepLink)) : null,
        state ? h("span", { class: `sp-state ${state}` }, w.state[state]) : null,
      ),
      body,
    );
    card.style.setProperty("--kind", `var(--k-${kind})`);
    cards.set(s.id, card);
    const num = h("span", { class: "sp-num" }, String(n + 1));
    num.style.setProperty("--kind", `var(--k-${kind})`);
    steps.append(h("li", { class: "sp-step" }, h("div", { class: "sp-rail" }, num), card));
  });
  const source = h("pre", { class: "sp-text", hidden: "" }, text);
  wrap.append(steps, source);
  const show = (asText: boolean) => {
    planTab.classList.toggle("on", !asText);
    textTab.classList.toggle("on", asText);
    steps.hidden = asText;
    source.hidden = !asText;
  };
  planTab.onclick = () => show(false);
  textTab.onclick = () => show(true);

  element.append(root);
  return {
    dispose: () => {
      unTheme();
      root.remove();
    },
  };
}
