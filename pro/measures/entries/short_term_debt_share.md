---
id: short_term_debt_share
name: Short-term debt share
area: Capital structure
table: compustat.funda
fields: [dlc, dltt]
aliases: [debtst_debt, st_debt, debt_maturity]
summary: "Debt in current liabilities as a share of all debt: how much of the firm's debt falls due within a year."
choices: [Definition]
range: { min: 0, max: 1 }
---

## Definition

$$
\mathbf{short\_term\_debt\_share} = \dfrac{\mathit{dlc}}{\mathit{dltt} + \mathit{dlc}}
$$

## Variants in the literature

| Source | Definition | Where |
|---|---|---|
| [common] | As defined above: $\mathbf{short\_term\_debt\_share} = \frac{\mathit{dlc}}{\mathit{dltt} + \mathit{dlc}}$ | — |
| [code:jkp] | The same formula: Debt there is the sum of long-term and current debt that are there, so one may be missing. | GlobalFactors/accounting_chars.sas (debt_x, debtst_debt) |

## Notes

- Debt in current liabilities counts the part of long-term debt that falls due within the year.

## Code

Follows: [common]

### Stata

```stata
* Short-term debt share
* From Compustat Fundamentals Annual. Written by frds Measures.
* The standard records: industrial format, standardised, domestic, consolidated.
keep if indfmt == "INDL" & datafmt == "STD" & popsrc == "D" & consol == "C"
gen double short_term_debt_share = dlc / (dltt + dlc)
label variable short_term_debt_share "Short-term debt share"
```

### SAS

```sas
/* Short-term debt share */
/* From Compustat Fundamentals Annual. Written by frds Measures. */
/* The standard records: industrial format, standardised, domestic, consolidated. */
data funda;
  set funda;
  where indfmt = "INDL" and datafmt = "STD" and popsrc = "D" and consol = "C";
run;
data funda;
  set funda;
  _d1 = dltt + dlc;
  if _d1 then short_term_debt_share = dlc / _d1; else short_term_debt_share = .;
  label short_term_debt_share = "Short-term debt share";
  drop _:;
run;
```

### R

```r
# Short-term debt share
# From Compustat Fundamentals Annual. Written by frds Measures.
library(dplyr)
# The standard records: industrial format, standardised, domestic, consolidated.
df <- df |> filter(indfmt == "INDL", datafmt == "STD", popsrc == "D", consol == "C")

df <- df |>
  mutate(
    short_term_debt_share = dlc / na_if(dltt + dlc, 0)
  )
```

### Python

```python
# Short-term debt share
# From Compustat Fundamentals Annual. Written by frds Measures.
# The standard records: industrial format, standardised, domestic, consolidated.
df = df[(df["indfmt"] == "INDL") & (df["datafmt"] == "STD") & (df["popsrc"] == "D") & (df["consol"] == "C")].copy()

df["short_term_debt_share"] = df["dlc"] / (df["dltt"] + df["dlc"]).where(lambda s: s != 0)
```

### SQL

```sql
-- Short-term debt share
-- From Compustat Fundamentals Annual. Written by frds Measures.
-- The standard records: industrial format, standardised, domestic, consolidated.
select *, "dlc" / nullif("dltt" + "dlc", 0) as "short_term_debt_share"
from funda
where "indfmt" = 'INDL' and "datafmt" = 'STD' and "popsrc" = 'D' and "consol" = 'C'
```
