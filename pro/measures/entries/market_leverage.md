---
id: market_leverage
name: Market leverage
area: Capital structure
table: compustat.funda
fields: [dltt, dlc, prcc_f, csho]
aliases: [mlev, mktlev, market_lev, lev_mkt]
summary: Debt as a share of debt plus the market value of common equity.
choices: [Definition]
range: { min: 0, max: 1 }
---

## Definition

$$
\mathbf{market\_leverage} = \dfrac{\mathit{debt}}{\mathit{debt} + \mathit{mve}}
$$

where

- Total debt: $\mathbf{debt} = \mathit{dltt} + \mathit{dlc}$
- Market value of common equity: $\mathbf{mve} = \mathit{prcc\_f} \times \mathit{csho}$

## Variants in the literature

| Source | Definition | Where |
|---|---|---|
| [common] | As defined above | — |

## Notes

- The share price is the fiscal year's end, so equity is valued on the balance sheet's date.
- Shares are in millions and the price in dollars, so market equity is in millions like the debt.
- Missing when the price or the shares are, which is common for firms not listed in the year.

## Code

Follows: [common]

### Stata

```stata
* Market leverage
* From Compustat Fundamentals Annual. Written by frds Measures.
* The standard records: industrial format, standardised, domestic, consolidated.
keep if indfmt == "INDL" & datafmt == "STD" & popsrc == "D" & consol == "C"
gen double debt = dltt + dlc
label variable debt "Total debt"
gen double mve = prcc_f * csho
label variable mve "Market value of common equity"
gen double market_leverage = debt / (debt + mve)
label variable market_leverage "Market leverage"
```

### SAS

```sas
/* Market leverage */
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
  mve = prcc_f * csho;
  label mve = "Market value of common equity";
  _d1 = debt + mve;
  if _d1 then market_leverage = debt / _d1; else market_leverage = .;
  label market_leverage = "Market leverage";
  drop _:;
run;
```

### R

```r
# Market leverage
# From Compustat Fundamentals Annual. Written by frds Measures.
library(dplyr)
# The standard records: industrial format, standardised, domestic, consolidated.
df <- df |> filter(indfmt == "INDL", datafmt == "STD", popsrc == "D", consol == "C")

df <- df |>
  mutate(
    debt = dltt + dlc,
    mve = prcc_f * csho,
    market_leverage = debt / na_if(debt + mve, 0)
  )
```

### Python

```python
# Market leverage
# From Compustat Fundamentals Annual. Written by frds Measures.
# The standard records: industrial format, standardised, domestic, consolidated.
df = df[(df["indfmt"] == "INDL") & (df["datafmt"] == "STD") & (df["popsrc"] == "D") & (df["consol"] == "C")].copy()

df["debt"] = df["dltt"] + df["dlc"]
df["mve"] = df["prcc_f"] * df["csho"]
df["market_leverage"] = df["debt"] / (df["debt"] + df["mve"]).where(lambda s: s != 0)
```

### SQL

```sql
-- Market leverage
-- From Compustat Fundamentals Annual. Written by frds Measures.
-- The standard records: industrial format, standardised, domestic, consolidated.
with step1 as (
  select *, "dltt" + "dlc" as "debt"
  from funda
  where "indfmt" = 'INDL' and "datafmt" = 'STD' and "popsrc" = 'D' and "consol" = 'C'
),
     step2 as (
  select *, "prcc_f" * "csho" as "mve"
  from step1
)
select *, "debt" / nullif("debt" + "mve", 0) as "market_leverage"
from step2
```
