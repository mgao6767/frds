---
id: capital_expenditure
name: Capital expenditure
area: Investment
table: compustat.funda
fields: [capx, at]
aliases: [capex, capx_at, capex_at, inv, investment]
summary: Capital expenditures as a share of total assets.
choices: [Definition]
range: { min: 0 }
---

## Definition

$$
\mathbf{capital\_expenditure} = \dfrac{\mathit{capx}}{\mathit{at}}
$$

## Variants in the literature

| Source | Definition | Where |
|---|---|---|
| [common] | As defined above: $\mathbf{capital\_expenditure} = \frac{\mathit{capx}}{\mathit{at}}$ | — |
| [common-lagged] | Over last year's assets: $\mathbf{capital\_expenditure\_lagg} = \frac{\mathit{capx}}{\mathit{at}_{t-1}}$ | — |
| [code:jkp] | The same formula: Assets fall back on a sum of their parts where missing. | GlobalFactors/accounting_chars.sas (capx_at) |

## Notes

- Papers on investment often divide by the assets, or the capital, of the year before: the variant.
- The definition is taken from frds Python package (framework branch), docs/measures/capital_expenditure.md.

## Code

Follows: [common]

### Stata

```stata
* Capital expenditure
* From Compustat Fundamentals Annual. Written by frds Measures.
* The standard records: industrial format, standardised, domestic, consolidated.
keep if indfmt == "INDL" & datafmt == "STD" & popsrc == "D" & consol == "C"
gen double capital_expenditure = capx / at
label variable capital_expenditure "Capital expenditure"
```

### SAS

```sas
/* Capital expenditure */
/* From Compustat Fundamentals Annual. Written by frds Measures. */
/* The standard records: industrial format, standardised, domestic, consolidated. */
data funda;
  set funda;
  where indfmt = "INDL" and datafmt = "STD" and popsrc = "D" and consol = "C";
run;
data funda;
  set funda;
  _d1 = at;
  if _d1 then capital_expenditure = capx / _d1; else capital_expenditure = .;
  label capital_expenditure = "Capital expenditure";
  drop _:;
run;
```

### R

```r
# Capital expenditure
# From Compustat Fundamentals Annual. Written by frds Measures.
library(dplyr)
# The standard records: industrial format, standardised, domestic, consolidated.
df <- df |> filter(indfmt == "INDL", datafmt == "STD", popsrc == "D", consol == "C")

df <- df |>
  mutate(
    capital_expenditure = capx / na_if(at, 0)
  )
```

### Python

```python
# Capital expenditure
# From Compustat Fundamentals Annual. Written by frds Measures.
# The standard records: industrial format, standardised, domestic, consolidated.
df = df[(df["indfmt"] == "INDL") & (df["datafmt"] == "STD") & (df["popsrc"] == "D") & (df["consol"] == "C")].copy()

df["capital_expenditure"] = df["capx"] / df["at"].where(lambda s: s != 0)
```

### SQL

```sql
-- Capital expenditure
-- From Compustat Fundamentals Annual. Written by frds Measures.
-- The standard records: industrial format, standardised, domestic, consolidated.
select *, "capx" / nullif("at", 0) as "capital_expenditure"
from funda
where "indfmt" = 'INDL' and "datafmt" = 'STD' and "popsrc" = 'D' and "consol" = 'C'
```
