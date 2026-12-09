---
id: percent_accruals
name: Percent accruals
area: Earnings quality
table: compustat.funda
fields: [ib, oancf]
aliases: [pctacc, oaccruals_ni, pct_accruals]
summary: "Income before extraordinary items less operating cash flow, over the absolute value of that income: accruals as a share of earnings, not of assets."
choices: [Definition]
---

## Definition

$$
\mathbf{percent\_accruals} = \dfrac{\mathit{ib} - \mathit{oancf}}{\left|\mathit{ib}\right|}
$$

## Variants in the literature

| Source | Definition | Where |
|---|---|---|
| [common] | As defined above: $\mathbf{percent\_accruals} = \frac{\mathit{ib} - \mathit{oancf}}{\left|\mathit{ib}\right|}$ | — |
| [code:openap] | The same formula: Divides by 0.01 where income is zero; where operating cash flow is missing, takes accruals from the balance sheet. | Signals/LegacyStataCode/Predictors/PctAcc.do |
| [code:jkp] | Differs: Over the absolute value of net income (with extraordinary items), and falls back on balance sheet accruals. | GlobalFactors/accounting_chars.sas (oacc_x, oaccruals_ni) |

## Notes

- Missing where income is exactly zero, and where operating cash flow is missing (before 1988 for most firms).
- The code read against divides by 0.01 where income is zero, and falls back on balance sheet accruals where operating cash flow is missing.

## Code

Follows: [common]

### Stata

```stata
* Percent accruals
* From Compustat Fundamentals Annual. Written by frds Measures.
* The standard records: industrial format, standardised, domestic, consolidated.
keep if indfmt == "INDL" & datafmt == "STD" & popsrc == "D" & consol == "C"
gen double percent_accruals = (ib - oancf) / abs(ib)
label variable percent_accruals "Percent accruals"
```

### SAS

```sas
/* Percent accruals */
/* From Compustat Fundamentals Annual. Written by frds Measures. */
/* The standard records: industrial format, standardised, domestic, consolidated. */
data funda;
  set funda;
  where indfmt = "INDL" and datafmt = "STD" and popsrc = "D" and consol = "C";
run;
data funda;
  set funda;
  _d1 = abs(ib);
  if _d1 then percent_accruals = (ib - oancf) / _d1; else percent_accruals = .;
  label percent_accruals = "Percent accruals";
  drop _:;
run;
```

### R

```r
# Percent accruals
# From Compustat Fundamentals Annual. Written by frds Measures.
library(dplyr)
# The standard records: industrial format, standardised, domestic, consolidated.
df <- df |> filter(indfmt == "INDL", datafmt == "STD", popsrc == "D", consol == "C")

df <- df |>
  mutate(
    percent_accruals = (ib - oancf) / na_if(abs(ib), 0)
  )
```

### Python

```python
# Percent accruals
# From Compustat Fundamentals Annual. Written by frds Measures.
# The standard records: industrial format, standardised, domestic, consolidated.
df = df[(df["indfmt"] == "INDL") & (df["datafmt"] == "STD") & (df["popsrc"] == "D") & (df["consol"] == "C")].copy()

df["percent_accruals"] = (df["ib"] - df["oancf"]) / df["ib"].abs().where(lambda s: s != 0)
```

### SQL

```sql
-- Percent accruals
-- From Compustat Fundamentals Annual. Written by frds Measures.
-- The standard records: industrial format, standardised, domestic, consolidated.
select *, ("ib" - "oancf") / nullif(abs("ib"), 0) as "percent_accruals"
from funda
where "indfmt" = 'INDL' and "datafmt" = 'STD' and "popsrc" = 'D' and "consol" = 'C'
```

## References

- [hafzalla2011] Hafzalla, Lundholm and Van Winkle (2011). Percent Accruals. *The Accounting Review*. doi:10.2308/accr.00000011
