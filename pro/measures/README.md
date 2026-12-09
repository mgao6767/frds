# The book of measures

The entries of frds Pro's Measures (`frds.pro.measures`): one file a measure
in `entries/`, the tables they are built from and the published code they
are read against in `tables.toml`, and the record of the entries whose code
was run on real data in `verified.json`.
The plugin (`../plugins/measures`) is built with these files inside it, so a
newer plugin brings a newer book without a new frds.

## An entry

A reference page: how the literature defines a measure, which papers and
published code use which version of it, and where each says so. One
Markdown file a measure, `entries/<id>.md`, with front matter and these
sections, in this order (Notes, Code and References may be left out):

````markdown
---
id: organisation_capital        # also the file's name
name: Organisation capital
area: Investment                # the heading it is listed under
table: compustat.funda          # a table of tables.toml
fields: [gvkey, fyear, xsga, at]  # the columns the definition uses
aliases: [oc, org_cap]          # names a project's own variable often has
summary: SG&A spending accumulated as a stock, over assets.
choices: [Start, SG&A used, δ, Scaled by]   # the variants table's middle columns
range: { min: 0, note: "when assets are positive" }   # optional
---

## Definition

What the measure captures, in prose; then the maths in TeX, $…$ in a line
and $$…$$ on its own.

## Variants in the literature

| Source | Start | SG&A used | δ | Scaled by | Where |
|---|---|---|---|---|---|
| [eisfeldt2013] | $\text{SG\&A}_1/(g+\delta)$ | SG&A | 15% | assets | Sec. II.A |
| [common] | … | … | … | … | — |
| [code:jkp] | … | … | … | … | accounting_chars.sas (org_capital) |

## Notes

- What to take care with.

## Code

Follows: [common]

### Stata

```stata
…
```

## References

- [eisfeldt2013] Eisfeldt and Papanikolaou (2013). Organization Capital and the Cross-Section of Expected Returns. *Journal of Finance*. doi:10.1111/jofi.12034
````

The variants table:

- Its header is `Source`, the front matter's `choices` in order, and `Where`.
- A row's source is a paper's key from the References; `[common]` for a
  definition in common use (`[common-<name>]` for a second one); or
  `[code:<id>]` for published code, a `[[code]]` of `tables.toml`, which may
  have a row for each of its files read.
- `Where` says where the source says so: a page, a section, a table, a
  footnote, or the file and routine of published code. `—` where it is not
  known.
- A cell is short Markdown, with maths in `$…$`. A `|` inside maths is
  kept; outside it, write `\|`.

The code, where a page gives it, is one fenced block a language (Stata,
SAS, R, Python, SQL; any of them), after a line naming the row it follows.
It names the table's fields as WRDS does, in lower case, and reads the
frame `tables.toml` names (`funda`, `msf`): it keeps the table's standard
records itself and makes a column named the entry's id. The harness relies
on this. A page shows the code as written: frds does not rewrite it for a
file's own column names.

The entries were converted from an earlier format, whose code was written
from a formula; their code blocks are that code, and their variants tables
start with one `Definition` column. Columns for the choices papers make
(the start value of a stock, the deflator, the lag) come entry by entry.

## Reading against published code

An entry is held against code a scholar has published, where there is
some: a code base that goes with a paper (Chen and Zimmermann's Open Source
Asset Pricing, Jensen, Kelly and Pedersen's replication of the factor
literature, Coles, Daniel and Naveen's delta and vega program) or a
journal's replication package. Each is a `[[code]]` in `tables.toml`, with
the commit or the date of the copy read, and has a `[code:<id>]` row in the
variants table of each entry it was read against, saying how it builds the
measure and naming the file.

Read the code itself, at the version named, and compare the denominator, the
lag and the handling of missing values before writing its row. Do not copy
the published code into an entry or a harness (Open Source Asset Pricing is
under the GPL, and several of the others state no licence).

## The papers

`papers.json` has, for each DOI the entries cite, what Crossref has of the
paper: the authors' full names, the volume, the issue and the pages. The page
sets a source out with them, and with the entry's own authors, year and
journal where a paper is not there. After adding a source with a DOI:

```
python scripts/measures-papers.py
```

asks Crossref for the DOIs not yet in the file (slowly, and under a client
name that says nothing of the project). `[[group]]` in `tables.toml` gathers
the areas under the headings the page lists down its side.

## Checking

```
node scripts/measures-check.mjs                       # every page reads and is well formed
node scripts/measures-check.mjs --show roa python     # a page's code
```

The check fails on a page whose sections are missing or out of order, whose
front matter has an unknown key, whose variants table has the wrong header
or a key not in its References or `tables.toml`, whose fields its table
lacks, whose maths KaTeX cannot set, whose code follows no row, or whose
DOI is not in `papers.json`. It runs in CI.

## Running on real data

```
node pro/measures/verify/verify.mjs --data <WRDS folder> --work <scratch folder> [--only id,id] [--write]
```

This runs every page's code blocks in SAS, R, Python and SQL (DuckDB) on a
few years of the real tables, with the columns named in lower case, and
compares the results row against row. The WRDS folder is opened read-only;
the columns needed are copied to the scratch folder and everything else
happens there. It prints whether the languages agree and nothing of the
data. With `--write`, the entries whose code agreed are recorded in
`verified.json`, with a mark of each language's block that was run: a block
changed afterwards no longer matches its mark, and the page stops saying
that language was run.

## Option delta and vega

ExecuComp's outstanding awards have not the four inputs these need. For the
run on real data, `verify/awards.mjs` and `verify/awards_inputs.py` build
them as Coles, Daniel and Naveen's program does: volatility from 60 months
of CRSP returns, dividend yield from Compustat, and Treasury yields
downloaded from FRED. Then:

```
python pro/measures/verify/values_delta_vega.py <scratch folder> <deltavega2023_for_posting.xlsx>
```

holds the results against the values those authors post
(https://sites.temple.edu/lnaveen/data/). The values cannot be equal, for
the reasons the script gives, so the test is of closeness, with its bounds
fixed in the script: a rank correlation of at least 0.95 and a median
difference of at most 10%. It prints whether each holds.

Stata is not run.

What the record means: the languages give the same values on real data. It
does not mean the values match a published table. Only option delta and
vega have been held against published values.

Not covered by the harness:

- Stata.
- A record with no period (a missing fiscal year).
- A sum within a group on a monthly table.

## What an entry must not have

- A citation or a DOI not checked against a source.
- Statistics computed from licensed data. `range` is for the bounds a
  definition leads one to expect (a share of assets is between 0 and 1).
- Code adapted from a project whose licence does not allow it.
- A verdict on published code that was not opened and read.
