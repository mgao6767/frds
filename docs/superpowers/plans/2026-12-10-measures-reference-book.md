# Measures as a reference book: implementation plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task by task.

**Goal:** Measures entries become Markdown pages (Definition, Variants in the literature, Notes, Code, References) that are read, checked and shown without the formula language.

**Architecture:**
1. A one-off script converts the TOML entries using today's reader, `tex()` and `write()`.
2. The plugin's reader parses Markdown sections.
3. The page renders them with `marked` and KaTeX.
4. The check script validates the files.
5. The harness runs code blocks.
6. Blueprint keeps its own copy of the formula parser and `tex()`.

**Tech stack:** TypeScript (Vite plugin), `marked`, `katex`, Node scripts.

**Spec:** `docs/superpowers/specs/2026-12-10-measures-reference-book-design.md`

## Global constraints
- Commits by `git -c user.name="Adrian Gao"`, with no AI attribution in commits or files.
- frds writes nothing to a project. The book only shows code to copy.
- No values from licensed data go into any file.
- Never run cargo fmt.

## Review focus
- **A `|` inside TeX in a table cell** (`\left|x\right|`) must not split the cell. Cells are split on unescaped `|` outside `$…$`.
- **A `$` inside code blocks** (Stata globals, R) must not be read as maths. Fenced code is taken out before maths is processed.
- **CRSP's upper-case column names in the harness.** Columns are lower-cased on load, because code blocks use lower-case names.
- **Recipes with placeholders** (`{data}` etc.) in their hand-written code. The conversion writes them as they are shown for no file in particular.
- **The verified record shows only while the block is byte-identical**, so line endings must be normalised to LF before hashing.

### Task 1: Blueprint owns the formula parser and `tex()`
- Move `formula.ts` into `pro/plugins/blueprint/src/formula.ts`, and the `tex()` part of `draw.ts` into `pro/plugins/blueprint/src/tex.ts`, typed on `{ fields: Record<string,string> }` and its own Step type.
- Point `view.ts` at them.
- Run `npx tsc --noEmit -p .`; Blueprint compiles.

### Task 2: Conversion (`scripts/measures-convert.mjs`, removed after merge)
- For each TOML entry, write `entries/<id>.md` in the spec's format. Write `verified.json` records per language as `{ <id>: { <lang>: { code: sha, on, date } } }`, only where the block equals `write(standard target)`.
- Check: 110 files written; the conversion reports 0 mismatches.

### Task 3: Reader (`catalogue.ts`) and checker (`scripts/measures-check.mjs`)
- `read(tables, entries)` parses front matter and sections into `Entry { id, name, area, table, fields, aliases, summary, choices, range, definition, variants: Row[], notes, code: { follows, blocks }, references, against-rows }`. Problems are listed per the spec.
- The check runs the reader, KaTeX-parses all maths, and checks DOIs against `papers.json`.
- It also checks that the reader reports each kind of broken file on made-up examples.
- Check: `node scripts/measures-check.mjs` reports 0 problems.

### Task 4: Page (`ui.ts`, `panel.ts`, `page.ts`, `book.ts`, `words.ts`, `styles.ts`)
- Render the Markdown sections with maths, the variants table, code tabs over the languages present, references, and the verification record per language.
- Remove `emit.ts`, `draw.ts` and `formula.ts` from Measures.
- Check: `npx tsc --noEmit`, and the plugin builds.

### Task 5: Harness and docs
- `verify.mjs` reads the code blocks and lower-cases the columns on load. Records are per language.
- Remove `loads.mjs`.
- Update `pro/measures/README.md`, `pro/README.md` and `docs/features.md`.
- Check: `node --check` on the harness. It isn't run on licensed data.
