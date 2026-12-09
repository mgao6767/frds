---
id: debt_to_assets
name: Debt to assets
area: Capital structure
table: compustat.funda
fields: [dltt, dlc, at]
aliases: [debt_at, book_debt, lev_at]
summary: Long-term debt plus debt in current liabilities, as a share of total assets.
choices: [Definition]
range: { min: 0 }
---

## Definition

$$
\mathbf{debt\_to\_assets} = \dfrac{\mathit{dltt} + \mathit{dlc}}{\mathit{at}}
$$

## Variants in the literature

| Source | Definition | Where |
|---|---|---|
| [common] | As defined above: $\mathbf{debt\_to\_assets} = \frac{\mathit{dltt} + \mathit{dlc}}{\mathit{at}}$ | — |
| [code:jkp] | The same formula: Debt there is the sum of long-term and current debt that are there, so one may be missing. Assets fall back on a sum of their parts where missing. | GlobalFactors/accounting_chars.sas (debt_x, debt_at) |

## Code

Follows: [common]

### Stata

```stata
* Debt to assets
* From Compustat Fundamentals Annual. Written by frds Measures.
* The standard records: industrial format, standardised, domestic, consolidated.
keep if indfmt == "INDL" & datafmt == "STD" & popsrc == "D" & consol == "C"
gen double debt_to_assets = (dltt + dlc) / at
label variable debt_to_assets "Debt to assets"
```

### SAS

```sas
/* Debt to assets */
/* From Compustat Fundamentals Annual. Written by frds Measures. */
/* The standard records: industrial format, standardised, domestic, consolidated. */
data funda;
  set funda;
  where indfmt = "INDL" and datafmt = "STD" and popsrc = "D" and consol = "C";
run;
data funda;
  set funda;
  _d1 = at;
  if _d1 then debt_to_assets = (dltt + dlc) / _d1; else debt_to_assets = .;
  label debt_to_assets = "Debt to assets";
  drop _:;
run;
```

### R

```r
# Debt to assets
# From Compustat Fundamentals Annual. Written by frds Measures.
library(dplyr)
# The standard records: industrial format, standardised, domestic, consolidated.
df <- df |> filter(indfmt == "INDL", datafmt == "STD", popsrc == "D", consol == "C")

df <- df |>
  mutate(
    debt_to_assets = (dltt + dlc) / na_if(at, 0)
  )
```

### Python

```python
# Debt to assets
# From Compustat Fundamentals Annual. Written by frds Measures.
# The standard records: industrial format, standardised, domestic, consolidated.
df = df[(df["indfmt"] == "INDL") & (df["datafmt"] == "STD") & (df["popsrc"] == "D") & (df["consol"] == "C")].copy()

df["debt_to_assets"] = (df["dltt"] + df["dlc"]) / df["at"].where(lambda s: s != 0)
```

### SQL

```sql
-- Debt to assets
-- From Compustat Fundamentals Annual. Written by frds Measures.
-- The standard records: industrial format, standardised, domestic, consolidated.
select *, ("dltt" + "dlc") / nullif("at", 0) as "debt_to_assets"
from funda
where "indfmt" = 'INDL' and "datafmt" = 'STD' and "popsrc" = 'D' and "consol" = 'C'
```
