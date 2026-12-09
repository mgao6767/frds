---
id: roe
name: Return on equity
area: Profitability
table: compustat.funda
fields: [ib, ceq]
aliases: [roe, return_on_equity]
summary: Income before extraordinary items as a share of common equity.
choices: [Definition]
---

## Definition

$$
\mathbf{roe} = \dfrac{\mathit{ib}}{\mathit{ceq}}
$$

## Variants in the literature

| Source | Definition | Where |
|---|---|---|
| [common] | As defined above: $\mathbf{roe} = \frac{\mathit{ib}}{\mathit{ceq}}$ | — |
| [code:openap] | Differs: Net income (ni) over common equity, where this entry takes income before extraordinary items. | Signals/LegacyStataCode/Predictors/RoE.do |
| [code:jkp] | Differs: Over book equity with deferred taxes and less preferred stock. | GlobalFactors/accounting_chars.sas (ni_be) |

## Notes

- Common equity can be negative, and near zero it makes the ratio very large: most papers drop or winsorise such firms.
- The definition is taken from frds Python package (framework branch), docs/measures/roe.md.

## Code

Follows: [common]

### Stata

```stata
* Return on equity
* From Compustat Fundamentals Annual. Written by frds Measures.
* The standard records: industrial format, standardised, domestic, consolidated.
keep if indfmt == "INDL" & datafmt == "STD" & popsrc == "D" & consol == "C"
gen double roe = ib / ceq
label variable roe "Return on equity"
```

### SAS

```sas
/* Return on equity */
/* From Compustat Fundamentals Annual. Written by frds Measures. */
/* The standard records: industrial format, standardised, domestic, consolidated. */
data funda;
  set funda;
  where indfmt = "INDL" and datafmt = "STD" and popsrc = "D" and consol = "C";
run;
data funda;
  set funda;
  _d1 = ceq;
  if _d1 then roe = ib / _d1; else roe = .;
  label roe = "Return on equity";
  drop _:;
run;
```

### R

```r
# Return on equity
# From Compustat Fundamentals Annual. Written by frds Measures.
library(dplyr)
# The standard records: industrial format, standardised, domestic, consolidated.
df <- df |> filter(indfmt == "INDL", datafmt == "STD", popsrc == "D", consol == "C")

df <- df |>
  mutate(
    roe = ib / na_if(ceq, 0)
  )
```

### Python

```python
# Return on equity
# From Compustat Fundamentals Annual. Written by frds Measures.
# The standard records: industrial format, standardised, domestic, consolidated.
df = df[(df["indfmt"] == "INDL") & (df["datafmt"] == "STD") & (df["popsrc"] == "D") & (df["consol"] == "C")].copy()

df["roe"] = df["ib"] / df["ceq"].where(lambda s: s != 0)
```

### SQL

```sql
-- Return on equity
-- From Compustat Fundamentals Annual. Written by frds Measures.
-- The standard records: industrial format, standardised, domestic, consolidated.
select *, "ib" / nullif("ceq", 0) as "roe"
from funda
where "indfmt" = 'INDL' and "datafmt" = 'STD' and "popsrc" = 'D' and "consol" = 'C'
```
