// Check frds Pro's book of measures (pro/measures): every page reads, has its
// sections in order, a variants table of the right shape whose keys are in
// its references, maths KaTeX can set, DOIs whose papers are known, and code
// that says which variant it follows. Made-up broken pages are refused. With
// --show <id> [lang], print a page's code.
//
//   node scripts/measures-check.mjs
//   node scripts/measures-check.mjs --show book_leverage stata

import { readdirSync, readFileSync } from "node:fs";
import { join, resolve } from "node:path";
import katex from "katex";
import { LANGS, mark, read } from "../pro/plugins/measures/src/catalogue.ts";

const root = resolve(import.meta.dirname, "..", "pro", "measures");

/** The book as it is on disk, with any made-up pages a check adds (by file name). */
export function book(more = {}) {
  const dir = join(root, "entries");
  const entries = Object.fromEntries(readdirSync(dir).filter((f) => f.endsWith(".md")).map((f) => [f, readFileSync(join(dir, f), "utf8")]));
  return read(readFileSync(join(root, "tables.toml"), "utf8"), { ...entries, ...more });
}

/** The maths of a piece of Markdown, outside code: display ($$…$$) and inline ($…$); and whether a dollar sign is left over. */
export function maths(md) {
  const out = [];
  const text = md.replace(/```[\s\S]*?```/g, "").replace(/`[^`\n]*`/g, "");
  const rest = text
    .replace(/\$\$([\s\S]+?)\$\$/g, (_, m) => (out.push(m), ""))
    .replace(/\$([^$\n]+?)\$/g, (_, m) => (out.push(m), ""));
  return { out, stray: rest.includes("$") };
}

if (import.meta.main) {
  const b = book();
  const show = process.argv.indexOf("--show");
  if (show > 0) {
    const e = b.entries.find((x) => x.id === process.argv[show + 1]);
    if (!e) throw new Error(`no entry ${process.argv[show + 1]}`);
    for (const l of process.argv[show + 2] ? [process.argv[show + 2]] : LANGS) if (e.code?.blocks[l]) console.log(`\n===== ${l}\n${e.code.blocks[l]}`);
  } else {
    const problems = [...b.problems];
    const papers = JSON.parse(readFileSync(join(root, "papers.json"), "utf8"));

    for (const e of b.entries) {
      const pieces = { Definition: e.definition, Notes: e.notes ?? "", "the variants table": e.variants.flatMap((v) => [...v.cells, v.where]).join("\n") };
      for (const [where, md] of Object.entries(pieces)) {
        const { out, stray } = maths(md);
        if (stray) problems.push(`${e.id}: a $ in ${where} that opens no maths (write \\$ for a dollar)`);
        for (const m of out) {
          try {
            katex.renderToString(m, { throwOnError: true, strict: false });
          } catch (err) {
            problems.push(`${e.id}: maths in ${where} KaTeX cannot set: ${String(err.message).split("\n")[0]}`);
          }
        }
      }
      for (const r of e.references) if (r.doi && !papers[r.doi.toLowerCase()]) problems.push(`${e.id}: the DOI ${r.doi} is not in papers.json (scripts/measures-papers.py)`);
    }

    // Broken pages are refused, each for what is wrong with it.
    const good = readFileSync(join(root, "entries", "book_leverage.md"), "utf8");
    const refused = (name, text, says) => {
      const made = book({ [`${name}.md`]: text.replace("id: book_leverage", `id: ${name}`) });
      if (!made.problems.some((p) => p.startsWith(`${name}.md`) && p.includes(says))) problems.push(`a page with ${name.replace(/_/g, " ")} should be refused ("${says}")`);
    };
    refused("no_definition", good.replace("## Definition", "## Defn"), "is not a section");
    refused("sections_out_of_order", good.replace(/## Notes[\s\S]*?(?=## Code)/, "").replace("## Variants in the literature", "## Notes\n\n- x\n\n## Variants in the literature").replace(/## Definition[\s\S]*?(?=## Notes)/, (d) => d).replace("## Notes", "## Code\n\nFollows: [common]\n\n### R\n\n```r\nx\n```\n\n## Notes"), "out of order");
    refused("bad_header", good.replace("| Source | Definition | Where |", "| Source | Formula | Where |"), "header");
    refused("unknown_key", good.replace("| [common] |", "| [nobody2020] |"), "not in the References");
    refused("unknown_code", good.replace("| [common] |", "| [code:nowhere] |"), "no published code");
    refused("bad_follows", good.replace("Follows: [common]", "Follows: [other]"), "not a variants row");
    refused("unknown_field", good.replace("fields: [dltt, dlc, ceq]", "fields: [dltt, dlc, nofield]"), "is not a field");
    refused("unknown_key_in_front", good.replace("summary:", "sumary:"), "front matter's keys");
    refused("a_short_row", good.replace("| [common] | As defined above | — |", "| [common] | As defined above |"), "cells");

    // A bar in maths does not split a cell; one outside it, escaped, does not either.
    const odd = book({ "bars.md": good.replace("id: book_leverage", "id: bars").replace("| [common] | As defined above | — |", "| [common] | $\\left|x\\right|$ and a \\| bar | — |") });
    const row = odd.entries.find((x) => x.id === "bars")?.variants[0];
    if (row?.cells[0] !== "$\\left|x\\right|$ and a | bar") problems.push(`a bar in maths, or escaped, should not split a cell (got ${JSON.stringify(row?.cells)})`);

    // The entries whose run on real data still holds, language by language, for the code as written now.
    const record = JSON.parse(readFileSync(join(root, "verified.json"), "utf8"));
    const held = b.entries.filter((x) => {
      const r = record[x.id];
      return r && r.ran.every((l) => x.code?.blocks[l] !== undefined && r.code[l] === mark(x.code.blocks[l]));
    });
    const stale = b.entries.filter((x) => record[x.id] && !held.includes(x)).map((x) => x.id);
    const rows = b.entries.flatMap((x) => x.variants);

    for (const p of problems) console.error(p);
    console.log(`${held.length} of ${b.entries.length} measures' code was run on real data as it is now${stale.length ? ` (changed since: ${stale.join(", ")})` : ""}`);
    console.log(`variants rows: ${rows.filter((r) => !r.key.startsWith("code:") && !r.key.startsWith("common")).length} from papers, ${rows.filter((r) => r.key.startsWith("common")).length} in common use, ${rows.filter((r) => r.key.startsWith("code:")).length} from published code`);
    console.log(`${b.entries.length} measures, ${b.tables.size} tables, ${problems.length} problems`);
    process.exit(problems.length ? 1 : 0);
  }
}
