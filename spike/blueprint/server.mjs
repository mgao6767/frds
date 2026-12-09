// The spike's MCP server: frds's study tools for an agent, over stdio.
//
//   node spike/blueprint/server.mjs --project <folder> [--log <file>]
//
// It reads the project's files and writes nothing there: the plan text and
// the compiled script are answered to the agent, which saves them. With
// --log, every call and its answer are appended to <file> (outside the
// project), to see afterwards how the agent went about it.

import { appendFileSync, existsSync, readdirSync, readFileSync, statSync } from "node:fs";
import { join, relative, resolve } from "node:path";
import { createInterface } from "node:readline";
import { Db } from "./db.mjs";
import { checkPlan, compilePlan, newPlan, OPS, PLAN_VERSION, planText, readPlan, shapeProblems } from "./engine.mjs";
import { SINCE } from "./expr.mjs";

const arg = (n) => {
  const i = process.argv.indexOf(`--${n}`);
  return i > 0 ? process.argv[i + 1] : null;
};
const project = resolve(arg("project") ?? process.cwd());
const logFile = arg("log");
const db = new Db();
const fmt = (n) => Number(n).toLocaleString("en-US");

const INSTRUCTIONS = `frds's blueprint tools: an empirical study as a declared blueprint that frds checks against the data and compiles into standard code.

Work in two phases.
1. Build. Learn the data with describe_project and describe_dataset, and ask suggest_steps what is usually done with a dataset frds recognises. Start a blueprint with start_blueprint, then build it only with add_step, change_step and remove_step: each checks the step against the data at once and answers with the whole blueprint as text. Do not write or edit the blueprint file yourself: save the text the tools answer, as it is, to the blueprint's path (blueprint.toml unless you chose another). Fix every step that fails before going on. The operations and their parameters: operations.
2. Run. When check_blueprint passes, compile_blueprint gives the script and the path to save it to. Save it there unchanged, and run it from the project's folder. Its assertions stop it if the data differ from what frds checked.
Free-form code is for what no operation and function covers; say so when you write any.

The blueprint language (version ${PLAN_VERSION}). Ten operations, each with one kind of effect: load (read a file), select (keep, drop or rename columns), filter (remove rows: a condition, repeated rows, or all but the first row of each group), derive (add or replace columns), aggregate (one row per group), join (side by side), append (stacked), reshape (long or wide), estimate (regressions, a table), table (descriptive statistics). Computation is in the expression language: row-wise functions, group functions (mean, median, sd, count, sum, min, max, winsor) over derive's by, and panel functions (lag, lead) over the data's entity and time. There is no other operation: what seems to need one is a function in derive, or several steps. Blueprints name their version ([study] version = ${PLAN_VERSION}); older blueprints are upgraded when read, keeping their meaning.

How a step is written (the protocol). A blueprint is read by a researcher who did not write it, and the compiled script by someone checking it, both with little effort. So every step is one operation, written the same way:
- op: the operation. One operation a step: do not fold several changes into one filter or derive when they have separate reasons.
- id: a short noun for the data the step makes (screened, firm_years, industry_sales), not a verb; it is the name later steps read it by.
- its inputs: from (left and right for a join, a list for an append), naming earlier steps.
- its parameters, as operations gives them.
- why: why the step is there and why this way, in the study's terms: what in the data or the study needs it (a field repeated on several rows, a screen the literature applies, the sample's definition, a problem it guards against), and why this operation rather than another (why the median and not the mean, why keep unmatched rows). Required: add_step refuses a step without it. Never what the step does: frds writes that itself (Operation), and flags a why that only describes the step. Look at the data before you write it: the check reports what each step changes.
- Every operation must change something. frds warns where a condition removes no row, a statistic is taken of values that never differ within a group (use same(x), which checks they do not, and say why the rows repeat), a column has one value everywhere, or a name is both a definition and a column. Change the step; or, if it is kept only to guard against a later extract (a duplicate drop that drops nothing today), declare guard = true and say so in why: the script then notes it changes nothing here, and frds warns if it ever does.
- reference (optional): the paper or convention the step follows, as a citation, e.g. "Fama and French (1993)". Only one you know to be right: leave it out rather than guess.
The compiled script gives each step a docstring of labelled fields: a title line (Step, op, id, mark), then Purpose (your why), Reference, From (a template), Operation (written by frds), Uses (definitions), Input and Output (with rows), Unit (what one row is, where frds found it so), Found (what a statistic discarded), Warning (what the review flagged and the blueprint left) and Asserts.`;

// --- What frds knows about datasets ----------------------------------------

const KNOWN = [
  {
    id: "compustat.funda",
    name: "Compustat Fundamentals Annual",
    has: ["gvkey", "fyear", "datadate", "indfmt", "datafmt", "popsrc", "consol"],
    roles: { entity: "gvkey", time: "fyear" },
    note: "One row per firm, fiscal year and reporting format. It is one row per firm and fiscal year only after the standard screens and, where a firm changed its fiscal year end, keeping the later record (by datadate).",
    suggest: (step) => [
      { step: { id: step, op: "load", file: null, roles: { entity: "gvkey", time: "fyear" } }, why: "The firm is gvkey and the period the fiscal year." },
      {
        step: { id: "screened", op: "filter", from: step, where: "indfmt == 'INDL' and datafmt == 'STD' and popsrc == 'D' and consol == 'C'", by: ["gvkey", "fyear"], first: "-datadate" },
        why: "The standard screens (industrial format, standardised, domestic, consolidated) and, for a firm that changed its fiscal year end, the later of its two records in one fiscal year. Without them a firm has several rows a year and a lag is not defined.",
      },
    ],
  },
  {
    id: "compustat.company",
    name: "a Compustat file of one row per firm (company or names)",
    has: ["gvkey"],
    hasNot: ["fyear", "datadate"],
    roles: { entity: "gvkey" },
    note: "One row per firm: what is fixed for a firm, such as its industry code. Joined onto a firm-year panel with relation = \"m:1\" on gvkey. Its columns are constant within a firm, so firm fixed effects absorb them.",
    suggest: (step) => [
      { step: { id: step, op: "load", file: null, roles: { entity: "gvkey" } }, why: "One row per firm, named by gvkey." },
      {
        step: { id: "nonfinancial", op: "filter", from: "<the join of the firm-years with this file>", where: "(sic < 4900 or sic > 4999) and (sic < 6000 or sic > 6999)" },
        why: "Papers on corporate finance usually leave out financial firms (SIC 6000-6999) and utilities (4900-4999), whose balance sheets and regulation differ. A restriction after the merge, on the industry code (sic) this file brings.",
      },
    ],
  },
];

const recognise = (cols) => KNOWN.find((k) => k.has.every((c) => cols.has(c)) && !(k.hasNot ?? []).some((c) => cols.has(c)));

const DATA = /\.(dta|csv|parquet)$/i;
function dataFiles(dir = project, out = []) {
  for (const n of readdirSync(dir)) {
    if (n.startsWith(".")) continue;
    const p = join(dir, n);
    if (statSync(p).isDirectory()) dataFiles(p, out);
    else if (DATA.test(n)) out.push(relative(project, p).replace(/\\/g, "/"));
  }
  return out;
}

async function look(file) {
  const path = resolve(project, file);
  if (relative(project, path).startsWith("..") || !existsSync(path)) throw new Error(`no file ${file} in the project`);
  await db.load("look", path);
  const types = await db.describe("look");
  const rows = Number(await db.one(`select count(*) from look`));
  return { types, rows };
}

// --- Plans in the making ----------------------------------------------------

const drafts = new Map(); // plan path -> plan

function draft(path = "blueprint.toml") {
  const p = drafts.get(path);
  if (!p) throw new Error(`no blueprint ${path} is being made: start_blueprint, or load_blueprint to go on with a saved one`);
  return p;
}

function saveNote(path, plan) {
  return `\n\nThe plan as it now is; save it to ${path} as it is:\n\n${planText(plan)}`;
}

async function stepResult(plan, id) {
  const { results } = await checkPlan(plan, db, project);
  const show = (r) => [`${r.id} (${r.op}): ${r.state}`, ...r.facts.map((f) => `  ${f}`), ...r.problems.map((p) => `  problem: ${p}`), ...r.warnings.map((w) => `  warning: ${w}`)].join("\n");
  const mine = results.find((r) => r.id === id);
  const others = results.filter((r) => r.id !== id && r.state !== "ok");
  return [mine ? show(mine) : null, ...(others.length ? ["", "Other steps not passing:", ...others.map(show)] : [])].filter((x) => x !== null).join("\n");
}

// --- Tools ------------------------------------------------------------------

const S = (props, required = []) => ({ type: "object", properties: props, required });
const str = (description) => ({ type: "string", description });

const TOOLS = {
  describe_project: {
    description: "The project's datasets (Stata, CSV, Parquet), with their size and what frds recognises each as.",
    schema: S({}),
    async run() {
      const lines = [];
      for (const f of dataFiles()) {
        try {
          const { types, rows } = await look(f);
          const k = recognise(new Set(types.keys()));
          lines.push(`${f}: ${fmt(rows)} rows, ${types.size} columns${k ? `; recognised as ${k.name}` : ""}`);
        } catch (e) {
          lines.push(`${f}: not readable (${e.message})`);
        }
      }
      return lines.length ? lines.join("\n") : "No datasets in the project.";
    },
  },

  describe_dataset: {
    description: "A dataset's columns with their types and how often each is missing, what frds recognises it as, the roles it proposes (entity, time), and whether it has one row per entity and time.",
    schema: S({ file: str("the file's path in the project") }, ["file"]),
    async run({ file }) {
      const { types, rows } = await look(file);
      const k = recognise(new Set(types.keys()));
      const out = [`${file}: ${fmt(rows)} rows`];
      if (k) out.push(`Recognised as ${k.name}. ${k.note}`);
      const roles = k?.roles ?? guessRoles(types);
      if (roles.entity) {
        const keys = [roles.entity, ...(roles.time ? [roles.time] : [])];
        const rep = Number(await db.one(`select count(*) from (select 1 from look group by ${keys.map((c) => `"${c}"`).join(", ")} having count(*) > 1)`));
        out.push(`Proposed roles: entity = ${roles.entity}${roles.time ? `, time = ${roles.time}` : ""}. ${rep ? `Not one row per ${keys.join(" × ")}: ${fmt(rep)} keys repeat.` : `One row per ${keys.join(" × ")}.`}`);
      }
      out.push("Columns:");
      for (const [c, t] of types) {
        const miss = Number(await db.one(`select count(*) filter (where "${c}" is null${/VARCHAR/.test(t) ? "" : ` or isnan("${c}"::double)`}) from look`).catch(() => 0));
        let range = "";
        if (/DATE|TIMESTAMP/.test(t)) {
          const [lo, hi, n] = (await db.rows(`select min("${c}")::date, max("${c}")::date, count(distinct "${c}") from look`))[0];
          range = n <= 1 ? `, the same date in every row (${lo}): check how it was read` : `, from ${lo} to ${hi}, ${fmt(n)} distinct`;
        }
        out.push(`  ${c} (${/VARCHAR/.test(t) ? "text" : /DATE|TIMESTAMP/.test(t) ? "date" : "number"})${miss ? `, missing in ${fmt(miss)} rows` : ""}${range}`);
      }
      return out.join("\n");
    },
  },

  suggest_steps: {
    description: "The steps usually taken with a dataset frds recognises (for Compustat's annual file: its standard screens and one record per firm and year), each with why. Suggestions only: add the ones you want with add_step.",
    schema: S({ file: str("the file's path in the project"), id: str("the id to give its load step") }, ["file"]),
    async run({ file, id }) {
      const { types } = await look(file);
      const k = recognise(new Set(types.keys()));
      if (!k) return `frds does not recognise ${file}, so has no standard steps for it. describe_dataset shows its columns.`;
      const name = id ?? file.split("/").pop().replace(DATA, "").toLowerCase().replace(/[^a-z0-9_]/g, "_");
      const steps = k.suggest(name).map((s) => (s.step.op === "load" ? { ...s, step: { ...s.step, file } } : s));
      return [`${file} is ${k.name}. ${k.note}`, "", ...steps.map((s) => `${s.why}\n${JSON.stringify(s.step)}`)].join("\n");
    },
  },

  operations: {
    description: `The operations a blueprint is made of (blueprint language version ${PLAN_VERSION}), each with its parameters and an example, and the functions of the expression language.`,
    schema: S({}),
    async run() {
      const ops = Object.entries(OPS).map(([k, t]) => `${k}: ${t.doc}\n  parameters: ${Object.entries(t.params).map(([p, d]) => `${p} (${d})`).join("; ")}; every step also takes why (required), reference, guard, and a data step save (a path to write its data to)\n  example: ${JSON.stringify(t.example)}`);
      return [...ops, `Functions: ${Object.keys(SINCE).join(", ")}.`].join("\n\n");
    },
  },

  start_blueprint: {
    description: "Start a blueprint. `script` is where the compiled script will go, without its extension (code/frds/study gives code/frds/study.do or .py).",
    schema: S({ name: str("the study's name"), language: { type: "string", enum: ["stata", "python"] }, script: str("path of the script, without extension"), path: str("the blueprint's path in the project, blueprint.toml by default") }, ["name", "language", "script"]),
    async run({ name, language, script, path = "blueprint.toml" }) {
      const plan = newPlan({ name, language, script });
      drafts.set(path, plan);
      return `Blueprint started.${saveNote(path, plan)}`;
    },
  },

  load_blueprint: {
    description: "Go on with a blueprint saved in the project: it is read and checked, and the step tools then change it.",
    schema: S({ path: str("the blueprint's path, blueprint.toml by default") }),
    async run({ path = "blueprint.toml" }) {
      const file = resolve(project, path);
      if (!existsSync(file)) throw new Error(`no ${path} in the project`);
      const { plan, problems, notes } = readPlan(readFileSync(file, "utf8"));
      drafts.set(path, plan);
      return `${path} read.${notes.length ? `\nUpgraded to version ${PLAN_VERSION} of the blueprint language (save the blueprint again to keep it so):\n${notes.join("\n")}` : ""}${problems.length ? `\nProblems:\n${problems.join("\n")}` : ""}`;
    },
  },

  add_step: {
    description: "Add a step to the blueprint (at the end, or after the step `after`), checked against the data at once. Answers with the step's check and the whole blueprint as text to save.",
    schema: S({ step: { type: "object", description: "the step: id, op and its parameters (see operations)" }, after: str("add it after this step"), path: str("the blueprint's path, blueprint.toml by default") }, ["step"]),
    async run({ step, after, path = "blueprint.toml" }) {
      const plan = draft(path);
      const at = after ? plan.steps.findIndex((s) => s.id === after) + 1 : plan.steps.length;
      if (after && at === 0) throw new Error(`no step ${after} in the blueprint`);
      const shape = shapeProblems(step, plan.steps.slice(0, at));
      if (typeof step.why !== "string" || !step.why.trim()) shape.push("every step says why it is there: give `why`, one sentence in the study's terms");
      if (shape.length) return { error: true, text: `The step was not added:\n${shape.map((p) => `  ${p}`).join("\n")}` };
      plan.steps.splice(at, 0, step);
      return `${await stepResult(plan, step.id)}${saveNote(path, plan)}`;
    },
  },

  change_step: {
    description: "Change a step's parameters: those in `set` are replaced (null removes one); the step is checked again, and the steps after it.",
    schema: S({ id: str("the step"), set: { type: "object", description: "parameters to replace" }, path: str("the blueprint's path, blueprint.toml by default") }, ["id", "set"]),
    async run({ id, set, path = "blueprint.toml" }) {
      const plan = draft(path);
      const i = plan.steps.findIndex((s) => s.id === id);
      if (i < 0) throw new Error(`no step ${id} in the blueprint`);
      const changed = { ...plan.steps[i] };
      for (const [k, v] of Object.entries(set)) v === null ? delete changed[k] : (changed[k] = v);
      const shape = shapeProblems(changed, plan.steps.slice(0, i));
      if (shape.length) return { error: true, text: `The step was not changed:\n${shape.map((p) => `  ${p}`).join("\n")}` };
      plan.steps[i] = changed;
      return `${await stepResult(plan, changed.id)}${saveNote(path, plan)}`;
    },
  },

  remove_step: {
    description: "Remove a step. Steps that read it stop passing until they are changed.",
    schema: S({ id: str("the step"), path: str("the blueprint's path, blueprint.toml by default") }, ["id"]),
    async run({ id, path = "blueprint.toml" }) {
      const plan = draft(path);
      const i = plan.steps.findIndex((s) => s.id === id);
      if (i < 0) throw new Error(`no step ${id} in the blueprint`);
      plan.steps.splice(i, 1);
      return `${id} removed.\n${await stepResult(plan, null)}${saveNote(path, plan)}`;
    },
  },

  check_blueprint: {
    description: "Check every step of the blueprint saved in the project (however it was written) against the data.",
    schema: S({ path: str("the blueprint's path, blueprint.toml by default") }),
    async run({ path = "blueprint.toml" }) {
      const file = resolve(project, path);
      if (!existsSync(file)) throw new Error(`no ${path} in the project: save the blueprint's text there first`);
      const { plan, problems } = readPlan(readFileSync(file, "utf8"));
      if (problems.length && !plan.steps.length) return { error: true, text: problems.join("\n") };
      const { results } = await checkPlan(plan, db, project);
      const lines = results.map((r) => [`${r.id} (${r.op}): ${r.state}`, ...r.facts.map((f) => `  ${f}`), ...r.problems.map((p) => `  problem: ${p}`), ...r.warnings.map((w) => `  warning: ${w}`)].join("\n"));
      const ok = results.every((r) => r.state === "ok") && !problems.length;
      return `${[...problems, ...lines].join("\n")}\n\n${ok ? "Every step passes." : "Not every step passes."}`;
    },
  },

  compile_blueprint: {
    description: "Compile the blueprint saved in the project into one script, after checking it: answers with the script and the path to save it to. Refuses while a step does not pass.",
    schema: S({ path: str("the blueprint's path, blueprint.toml by default"), language: { type: "string", enum: ["stata", "python"], description: "the blueprint's own language by default" } }),
    async run({ path = "blueprint.toml", language }) {
      const file = resolve(project, path);
      if (!existsSync(file)) throw new Error(`no ${path} in the project: save the blueprint's text there first`);
      const { plan, problems } = readPlan(readFileSync(file, "utf8"));
      if (problems.length) return { error: true, text: problems.join("\n") };
      const c = await compilePlan(plan, db, project, language);
      if (c.problems) return { error: true, text: `Not compiled: some steps do not pass.\n${c.problems.join("\n")}` };
      return `Save this to ${c.path} as it is, then run it from the project's folder:\n\n${c.text}`;
    },
  },
};

function guessRoles(types) {
  const cols = [...types.keys()].map((c) => c.toLowerCase());
  const pick = (names) => types.size && [...types.keys()].find((c) => names.includes(c.toLowerCase()));
  void cols;
  return { entity: pick(["gvkey", "permno", "permco", "firm", "firm_id", "id", "cusip"]), time: pick(["fyear", "year", "date", "datadate", "month"]) };
}

// --- MCP over stdio -----------------------------------------------------------

const send = (msg) => process.stdout.write(JSON.stringify(msg) + "\n");
const log = (x) => logFile && appendFileSync(logFile, JSON.stringify({ at: new Date().toISOString(), ...x }) + "\n");

let queue = Promise.resolve();
createInterface({ input: process.stdin }).on("line", (line) => {
  queue = queue.then(() => handle(line)).catch(() => {});
});
process.stdin.on("end", () => queue.then(() => (db.close(), process.exit(0))));

async function handle(line) {
  let msg;
  try {
    msg = JSON.parse(line);
  } catch {
    return;
  }
  const { id, method, params } = msg;
  if (id === undefined) return; // notifications
  if (method === "initialize") {
    return send({ jsonrpc: "2.0", id, result: { protocolVersion: params?.protocolVersion ?? "2025-06-18", capabilities: { tools: {} }, serverInfo: { name: "frds-blueprint", version: "0.0.1-spike" }, instructions: INSTRUCTIONS } });
  }
  if (method === "ping") return send({ jsonrpc: "2.0", id, result: {} });
  if (method === "tools/list") {
    return send({ jsonrpc: "2.0", id, result: { tools: Object.entries(TOOLS).map(([name, t]) => ({ name, description: t.description, inputSchema: t.schema })) } });
  }
  if (method === "tools/call") {
    const tool = TOOLS[params?.name];
    let text, isError = false;
    try {
      if (!tool) throw new Error(`no tool ${params?.name}`);
      const r = await tool.run(params.arguments ?? {});
      if (typeof r === "string") text = r;
      else ({ text, error: isError } = r);
    } catch (e) {
      text = e.message;
      isError = true;
    }
    log({ tool: params?.name, args: params?.arguments, isError, answer: text });
    return send({ jsonrpc: "2.0", id, result: { content: [{ type: "text", text }], isError } });
  }
  send({ jsonrpc: "2.0", id, error: { code: -32601, message: `no method ${method}` } });
}
