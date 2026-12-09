---
id: interest_coverage
name: Interest coverage
area: Capital structure
table: compustat.funda
fields: [ebit, xint]
aliases: [ebit_int, coverage, times_interest_earned, icr]
summary: "Earnings before interest and taxes, over interest expense: how many times over the firm earns its interest."
choices: [Definition]
---

## Definition

$$
\mathbf{interest\_coverage} = \dfrac{\mathit{ebit}}{\mathit{xint}}
$$

## Variants in the literature

| Source | Definition | Where |
|---|---|---|
| [common] | As defined above: $\mathbf{interest\_coverage} = \frac{\mathit{ebit}}{\mathit{xint}}$ | — |
| [code:jkp] | The same formula: Earnings before interest and taxes fall back on operating income after depreciation where missing. | GlobalFactors/accounting_chars.sas (ebit_x, ebit_int) |

## Notes

- Missing for a firm with no interest expense, which is the safest of all: handle those before reading it as a measure of distress.

## Code

Follows: [common]

### Stata

```stata
* Interest coverage
* From Compustat Fundamentals Annual. Written by frds Measures.
* The standard records: industrial format, standardised, domestic, consolidated.
keep if indfmt == "INDL" & datafmt == "STD" & popsrc == "D" & consol == "C"
gen double interest_coverage = ebit / xint
label variable interest_coverage "Interest coverage"
```

### SAS

```sas
/* Interest coverage */
/* From Compustat Fundamentals Annual. Written by frds Measures. */
/* The standard records: industrial format, standardised, domestic, consolidated. */
data funda;
  set funda;
  where indfmt = "INDL" and datafmt = "STD" and popsrc = "D" and consol = "C";
run;
data funda;
  set funda;
  _d1 = xint;
  if _d1 then interest_coverage = ebit / _d1; else interest_coverage = .;
  label interest_coverage = "Interest coverage";
  drop _:;
run;
```

### R

```r
# Interest coverage
# From Compustat Fundamentals Annual. Written by frds Measures.
library(dplyr)
# The standard records: industrial format, standardised, domestic, consolidated.
df <- df |> filter(indfmt == "INDL", datafmt == "STD", popsrc == "D", consol == "C")

df <- df |>
  mutate(
    interest_coverage = ebit / na_if(xint, 0)
  )
```

### Python

```python
# Interest coverage
# From Compustat Fundamentals Annual. Written by frds Measures.
# The standard records: industrial format, standardised, domestic, consolidated.
df = df[(df["indfmt"] == "INDL") & (df["datafmt"] == "STD") & (df["popsrc"] == "D") & (df["consol"] == "C")].copy()

df["interest_coverage"] = df["ebit"] / df["xint"].where(lambda s: s != 0)
```

### SQL

```sql
-- Interest coverage
-- From Compustat Fundamentals Annual. Written by frds Measures.
-- The standard records: industrial format, standardised, domestic, consolidated.
select *, "ebit" / nullif("xint", 0) as "interest_coverage"
from funda
where "indfmt" = 'INDL' and "datafmt" = 'STD' and "popsrc" = 'D' and "consol" = 'C'
```
