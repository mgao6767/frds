---
id: book_leverage
name: Book leverage
area: Capital structure
table: compustat.funda
fields: [dltt, dlc, ceq]
aliases: [lev, leverage, book_lev, blev, bklev]
summary: Debt as a share of debt plus the book value of common equity.
choices: [Definition]
range: { min: 0, max: 1, note: "when common equity is positive" }
---

## Definition

$$
\mathbf{book\_leverage} = \dfrac{\mathit{debt}}{\mathit{debt} + \mathit{ceq}}
$$

where

- Total debt: $\mathbf{debt} = \mathit{dltt} + \mathit{dlc}$

## Variants in the literature

| Source | Definition | Where |
|---|---|---|
| [common] | As defined above | — |

## Notes

- Missing when either kind of debt or common equity is missing.
- Above 1, or negative, when common equity is negative.
- The definition is taken from frds Python package (framework branch), docs/measures/book_leverage.md.

## Code

Follows: [common]

### Stata

```stata
* Book leverage
* From Compustat Fundamentals Annual. Written by frds Measures.
* The standard records: industrial format, standardised, domestic, consolidated.
keep if indfmt == "INDL" & datafmt == "STD" & popsrc == "D" & consol == "C"
gen double debt = dltt + dlc
label variable debt "Total debt"
gen double book_leverage = debt / (debt + ceq)
label variable book_leverage "Book leverage"
```

### SAS

```sas
/* Book leverage */
/* From Compustat Fundamentals Annual. Written by frds Measures. */
/* The standard records: industrial format, standardised, domestic, consolidated. */
data funda;
  set funda;
  where indfmt = "INDL" and datafmt = "STD" and popsrc = "D" and consol = "C";
run;
data funda;
  set funda;
  debt = dltt + dlc;
  label debt = "Total debt";
  _d1 = debt + ceq;
  if _d1 then book_leverage = debt / _d1; else book_leverage = .;
  label book_leverage = "Book leverage";
  drop _:;
run;
```

### R

```r
# Book leverage
# From Compustat Fundamentals Annual. Written by frds Measures.
library(dplyr)
# The standard records: industrial format, standardised, domestic, consolidated.
df <- df |> filter(indfmt == "INDL", datafmt == "STD", popsrc == "D", consol == "C")

df <- df |>
  mutate(
    debt = dltt + dlc,
    book_leverage = debt / na_if(debt + ceq, 0)
  )
```

### Python

```python
# Book leverage
# From Compustat Fundamentals Annual. Written by frds Measures.
# The standard records: industrial format, standardised, domestic, consolidated.
df = df[(df["indfmt"] == "INDL") & (df["datafmt"] == "STD") & (df["popsrc"] == "D") & (df["consol"] == "C")].copy()

df["debt"] = df["dltt"] + df["dlc"]
df["book_leverage"] = df["debt"] / (df["debt"] + df["ceq"]).where(lambda s: s != 0)
```

### SQL

```sql
-- Book leverage
-- From Compustat Fundamentals Annual. Written by frds Measures.
-- The standard records: industrial format, standardised, domestic, consolidated.
with step1 as (
  select *, "dltt" + "dlc" as "debt"
  from funda
  where "indfmt" = 'INDL' and "datafmt" = 'STD' and "popsrc" = 'D' and "consol" = 'C'
)
select *, "debt" / nullif("debt" + "ceq", 0) as "book_leverage"
from step1
```
