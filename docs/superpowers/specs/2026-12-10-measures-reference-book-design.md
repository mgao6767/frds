# Measures as a reference book

Replaces the formula-language design of `2026-12-07-measures-design.md` for how entries are written and shown. The parts of that design not named here stay as they are: copy, not build; entries shipped inside the plugin; citations checked; no statistics from licensed data.

## Why

Measures tried to give *the* code for each measure, generated from one formula. A measure in the literature is a set of choices: the start value of a stock, the deflator, the lag, the screens. Different papers make different choices, so no single generated version can be right. Comparing the generated organisation capital code with the author's own SAS found two differences of exactly this kind.

The purpose changes. Measures becomes a reference book: an archive of how the literature defines each measure, written for people to read. Its value is a clear definition, the variants papers actually use with where each says so, the pitfalls, and code where we have it. Later, a language model will scan papers and propose additions. This version doesn't build that, but the format must suit it.

## Goals

- Pages that read well: real typeset maths, prose, tables.
- One page per measure, with each paper's choices in a "Variants in the literature" table on that page.
- Entry files that a person or a language model can write and edit directly, with a checker that catches a malformed edit.
- Keep what works today: the book by area with search, the dataset tab that lists what a file can make, the papers' metadata from Crossref, the comparisons with published code, and the record of code run on real data.

## Non-goals

- A language for measures, generated code, or a standard. The formula language and code generator are retired from Measures.
- Scanning papers with a language model (a later project). This version only makes the format ready for it.
- New measures. The 110 existing entries are converted; adding more is ordinary editing afterwards.

## Anti-goals

- Pages that read like a schema dump: field lists before the idea, code before the definition.
- A format so loose that a model's edit can silently break a page, or so strict that writing an entry by hand is a chore.
- Losing the provenance the current entries carry (sources, comparisons with JKP, Open Source AP and others, verification records).

## Approaches considered

1. **Markdown pages, no code.** The simplest option and a pure reference. But the entries' code is lost, and some users come for it.
2. **Markdown pages with optional code blocks (chosen).** Readable files with fixed sections, a variants table in a fixed shape that a checker can validate, and code as ordinary blocks per language, labelled with the variant it follows. The existing entries are converted once by a script.
3. **Markdown prose with the formula language kept for code generation.** This keeps the machinery that could never be right, and the files read worse.

## The entry file

One file per measure: `pro/measures/entries/<id>.md`. It has front matter, then fixed sections in a fixed order. Sections marked optional may be left out. The others are required.

```markdown
---
id: organisation_capital
name: Organisation capital
area: Investment
table: compustat.funda          # a table of tables.toml
fields: [xsga, at, fyear]       # the fields the definition uses
aliases: [oc, org_cap]
summary: SG&A spending accumulated as a stock, over assets.
choices: [Start, SG&A used, δ, Deflator, Scaled by]   # the variants table's middle columns
range: { min: 0, note: "when assets are positive" }   # optional
---

## Definition

Prose first: what the measure captures and why. Then the maths in TeX:

$$ OC_{it} = (1-\delta)\,OC_{i,t-1} + \frac{\text{SG\&A}_{it}}{\text{CPI}_t} $$

## Variants in the literature

| Source | Start | SG&A used | δ | Deflator | Scaled by | Where |
|---|---|---|---|---|---|---|
| [ep2013] | $\text{SG\&A}_1/(g+\delta)$ | SG&A | 15% | CPI | assets | Sec. II.A |
| [glq2021] | $4\,\text{SG\&A}_1(1-\delta)+\text{SG\&A}_1$ | SG&A − R&D − adv. | 15% | CPI | deflated assets | App. A |
| [code:jkp] | … | … | … | … | … | accounting_chars.sas (org_capital) |

## Notes            (optional)

- Missing SG&A: some papers set it to zero, others drop the year.

## Code             (optional)

Follows: [glq2021]

### Python
```python
…
```
### Stata
…

## References

- [ep2013] Eisfeldt, A. L., and D. Papanikolaou (2013). Organization Capital and the Cross-Section of Expected Returns. *Journal of Finance*. doi:10.1111/jofi.12034
- [glq2021] …
```

Rules:
- **Variants table.** The first column is a source key; the last is `Where`, the page, section, table or footnote, or for code the file and routine. The middle columns are exactly the front matter's `choices`, in order. A cell is short text or inline TeX; `—` means the source doesn't say. A key is either a paper key defined in References or `code:<id>`, a `[[code]]` of `tables.toml` (jkp, openap, cdn, bwz, bargeron). Today's `[[against]]` comparisons become `code:` rows, and their verdict (same, formula, differs) and note become a cell or a note.
- **A row with no paper** (a definition in common use) uses the key `[common]` for the main definition, or `[common-<variant id>]` for others, such as today's "Over last year's assets" variants. Its `Where` is `—`. The page shows these as "In common use" or "In common use: <variant name>", with the name given in a Notes line. Row keys are unique within a table. *(Builder's call.)*
- **Code** is optional. The section starts with `Follows: [key]`, naming the variant row the code implements. It then has one `###` subsection per language, with any of Python, Stata, R, SAS, SQL, each holding one fenced block. Code uses the table's own field names in lower case, as WRDS's Compustat files have them.
- **References** list every key used, in a fixed citation form, with a DOI only when confirmed. `papers.json` keeps the Crossref metadata by DOI.

## The checker

`scripts/measures-check.mjs` is rewritten to check the Markdown files. It fails on:
- missing or misordered required sections, or unknown front-matter keys;
- a variants table whose header isn't `Source`, the `choices` in order, then `Where`;
- a key used but not in References, or a `code:` id not in `tables.toml`;
- a field in `fields` that `tables.toml` doesn't list for the table;
- TeX that KaTeX can't parse, in the Definition, the table or the notes;
- a Code section without `Follows:`, or naming a key not in the table;
- a reference DOI that isn't in `papers.json`.

It runs in the existing test step, so a bad edit by hand or by a model fails before it ships.

## The plugin

- `book.ts` reads `entries/*.md` instead of `*.toml`: front matter via a small YAML reader (or `marked`'s front-matter handling) and sections split on `##` headings.
- The page renders the Markdown with `marked`, already a dependency, and the maths with KaTeX, also present. Inline `$…$` and display `$$…$$` are rendered; code blocks keep today's language tabs and Copy button.
- Page order: name and summary, Definition, Variants table, Notes, Code, References, then the verification record. The variants table scrolls sideways on narrow widths.
- **The dataset tab** still lists what a file can make. It matches on `table` and `fields` as `fit()` does now. It shows the code as written rather than rewritten for the file's column names, because generated code is gone. It says so when the file's names differ, for example CRSP's capitals.
- **Verification**: `verified.json` keeps a record per entry and language, stamped with a hash of that code block's text, and is shown only while the block is unchanged. The harness, `measures/verify/verify.mjs`, reads code blocks from the Markdown instead of generating them. Stata is still not run.
- **The contract for a code block**, which the harness relies on and the README states: it reads the table's frame, as named by `frame` in `tables.toml`; it applies the table's screens and de-duplication itself, as today's generated code does; and it creates a column named the entry's `id`. The harness enforces this when it runs; the checker doesn't inspect code. *(Builder's call.)*
- **Retired**: `emit.ts`, and the parts of `catalogue.ts` that parse formulas and steps. `formula.ts` and `draw.ts` are used by Blueprint (`plugins/blueprint/src/view.ts`), so they move to Blueprint's own folder and are not deleted.

## Converting the 110 entries

A one-off script, kept in `scripts/` until the conversion is merged, then removed:
- front matter from the TOML fields (`id`, `name`, `area`, `table`, `aliases`, `summary`, `range`); `fields` from the formula's columns;
- **Definition**: the summary as the opening prose, then the formula drawn as TeX by today's `tex()`, with each `[[step]]` as a "where" line;
- **Variants**: one `[common]` row for the main definition, one row per `[[variant]]`, and one `code:` row per `[[against]]`. Since the current entries don't record each paper's choices, `choices` starts as one column, `Definition`, holding each row's formula in TeX. Richer columns come entry by entry later;
- notes as Notes; sources as References, with keys made from the first author and year;
- **Code**: today's generated code for the standard table, in all five languages, labelled `Follows: [common]`. The six recipes keep their hand-written code.

**Verification records are carried over without new runs.** The conversion script checks that each converted block is byte-identical to emit's output for the standard table, which is the code that was run. It then writes a per-language record stamped with the block's hash. A record exists today only where every variant agreed, so the main definition's code is covered. A real-data rerun isn't part of acceptance. *(Builder's call.)*

After conversion, the checker passes on all 110 files, and every entry verified before still shows its record.

## Left to the builder

- The YAML reader: a minimal one, since the front matter is flat, or a small dependency.
- How keys are made when two sources share a first author and year (add a, b).
- The visual styling of the variants table and code tabs, within the current Measures styles.
- Updating `pro/measures/README.md`, `pro/README.md` and the Measures sentence in `docs/features.md` to describe the new format.
