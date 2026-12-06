# The book of measures

The entries of frds Pro's Measures (`frds.pro.measures`): one file a measure
in `entries/`, the tables they are built from and the published code they
are read against in `tables.toml`, and the record of the entries whose code
was run on real data in `verified.json`.
The plugin (`../plugins/measures`) is built with these files inside it, so a
newer plugin brings a newer book without a new frds.

## An entry

A measure with a formula:

```toml
id = "book_leverage"            # also the file's name and the variable made
name = "Book leverage"
area = "Capital structure"      # the heading it is listed under
table = "compustat.funda"       # a table of tables.toml
summary = "Debt as a share of debt plus the book value of common equity."
aliases = ["lev", "leverage"]   # names a project's own variable often has
formula = "debt / (debt + ceq)"
origin = "frds Python package, measures/book_leverage.py"
notes = ["Missing when either kind of debt or common equity is missing."]

[[step]]                        # variables made first, in order
name = "debt"
label = "Total debt"
expr = "dltt + dlc"

[[variant]]                     # other definitions in use, each with its own formula (and steps)
id = "lagged"
name = "Over last year's assets"
formula = "ib / lag(at)"

[[source]]                      # only papers checked to exist; a DOI only when confirmed
authors = "Gompers, Ishii and Metrick"
year = 2003
title = "Corporate Governance and Equity Prices"
journal = "Quarterly Journal of Economics"
doi = "10.1162/00335530360535162"

[range]                         # what the values are expected to be, from the definition
min = 0
max = 1
note = "when common equity is positive"

[[against]]                     # published code the definition was held against, line by line
code = "openap"                 # a [[code]] of tables.toml
file = "Signals/LegacyStataCode/Predictors/BookLeverage.do"
verdict = "formula"             # same, formula or differs
note = "Drops financial firms." # how it differs: needed unless the verdict is same
```

A formula names the table's fields (in lower case) and earlier steps, with
`+ - * /`, brackets, numbers, comparisons, and these functions:

| | |
|---|---|
| `lag(x)`, `lag(x, 2)` | `x` one period earlier, or two, for the same firm |
| `coalesce(x, y)` | `x`, or `y` where `x` is missing |
| `log(x)` | the natural logarithm |
| `abs(x)` | the absolute value |
| `x > y` (also `>=` `<` `<=` `==` `!=`) | 1 where it holds, 0 where it does not |
| `if(c, x, y)` | `x` where `c` is not zero, `y` where it is |
| `min(x, y)`, `max(x, y)` | the smaller, the larger |
| `only(x, c)` | `x` where `c` is not zero, missing elsewhere: a screen |
| `floor(x)` | the whole number below |

A step, or the formula itself, with `within` is a sum: of its expression over
the records that have the same value of `within` and are of the same period.
A firm's industry's sales are

```toml
[[step]]
name = "ind_sale"
expr = "sale"
within = "floor(sich / 10)"     # the three-digit SIC code
```

The sum is over the records kept (the standard records, one a firm and
period), missing where `within` is missing or where no record of the group
has a value. Sums come before the other steps and cannot look at an earlier
period themselves; a later step can look back at a sum (`lag(ind_sale)`).

The code in Stata, SAS, R, Python and SQL is written from the formula
(`../plugins/measures/src/emit.ts`), so the five say the same thing:

- A missing input gives a missing result.
- Division by zero gives a missing value, and so does the logarithm of zero or less.
- An earlier period is found by its period (the fiscal year less one, the
  month two before), not by counting rows back: missing only when the firm
  has no record of that period, whatever is missing between.
- Numbers are kept in double precision, which Stata has to be asked for.
- Where a table can have two records of a firm in one period (`latest` in
  `tables.toml`), the later is kept before looking back.
- A comparison with a missing side is missing, and so are `if()` of a
  missing condition and `min()` or `max()` of a missing value. The languages
  disagree here when left to themselves: a missing value is the largest
  number in Stata and the smallest in SAS, and Stata's and SAS's `min()` pass
  it by. Where a missing value should count as "no", the formula says so:
  `coalesce(dvc > 0, 0)`. "And" is a product of two comparisons, "or" their
  `max()`.

A measure that needs a loop or a regression is a **recipe**: `kind = "recipe"`, the fields it uses in `fields`, how it is
built in `how`, and its code in each language under `[code]`, with
`{field}` where a column is named (and `{data}` for the SAS dataset,
`{source}` for the SQL table). See `entries/momentum.toml`.

## Reading against published code

An entry's definition is held against code a scholar has published, where
there is some: a code base that goes with a paper (Chen and Zimmermann's
Open Source Asset Pricing, Jensen, Kelly and Pedersen's replication of the
factor literature, Coles, Daniel and Naveen's delta and vega program) or a
journal's replication package. Each is a `[[code]]` in `tables.toml`, with
the commit or the date of the copy read. An entry's `[[against]]` names the
file and says one of three things:

| | |
|---|---|
| `same` | That code builds the measure as the entry's standard formula does: the same terms, the same lags, the same treatment of missing values. |
| `formula` | The formula is the same. What differs is what the code does with missing data (many take a missing item as zero) or which records it keeps, and the note says which. |
| `differs` | The formula differs, and the note says how. Often the other code's way is a variant of the entry. |

Read the code itself, at the version named, and compare the denominator, the
lag and the handling of missing values before writing a verdict. Write the
entry's code from its formula; do not copy the published code into an entry
or a harness (Open Source Asset Pricing is under the GPL, and several of the
others state no licence). An entry with no `[[against]]` says on its page
that no published code was found.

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
node scripts/measures-check.mjs                       # every entry reads; code can be written from it
node scripts/measures-check.mjs --show roa python     # an entry's code
```

## Running on real data

```
node pro/measures/verify/verify.mjs --data <WRDS folder> --work <scratch folder> [--only id,id] [--write]
```

This runs every entry's code, in every variant, in SAS, R, Python and SQL
(DuckDB) on a few years of the real tables, and compares the results row
against row. The WRDS folder is opened read-only; the columns needed are
copied to the scratch folder and everything else happens there. It prints
whether the languages agree and nothing of the data. With `--write`, the
entries whose code agreed are recorded in `verified.json`, each with a mark
of the code that was run: an entry or a generator changed afterwards no
longer matches its mark, and the page says its code has not been run.

## Running the code that loads a file

```
node pro/measures/verify/loads.mjs --work <scratch folder>
```

The harness above loads the data itself, so it does not run the lines that
load a file of the user's. This one does, on made-up data, and needs no
licensed file: a panel named as Compustat's annual file is and one named as
CRSP's monthly file is, each as CSV, Parquet, Stata and SAS files, loaded by
the code as written for that file in SAS, R, Python and SQL, 13 ways a
measure. The data has what the code must get right: a year missing, two
records in one fiscal year, sales of zero, a firm's code with leading zeros,
a month missing, a return missing. A made-up measure looks two years back,
another makes every comparison and choice with a side missing and takes a
field with no value in any row, and another sums within an industry.

A panel of executives named as ExecuComp's annual compensation is, too: a
firm and year with no pay at all, one with fewer than five executives, one
with two chief executives and one with none, pay tied at the fifth place.

Run both after changing a generator or a recipe.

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

Stata is not run by either: its code comes from the same formula as the
others, and a recipe's Stata is written by hand.

What the record means: the languages give the same values on real data. It
does not mean the values match a published table. Only option delta and
vega have been held against published values.

Not covered by either harness:

- Stata, including its lines that load a CSV or a SAS file.
- A record with no period (a missing fiscal year).
- A sum within a group on a monthly table.
- SAS reading a Stata file in a recent format: the harness writes an old one
  (version 114), which SAS reads.

## What an entry must not have

- A citation or a DOI not checked against a source.
- Statistics computed from licensed data. `range` is for the bounds a
  definition leads one to expect (a share of assets is between 0 and 1).
- Code adapted from a project whose licence does not allow it.
- A verdict on published code that was not opened and read.
