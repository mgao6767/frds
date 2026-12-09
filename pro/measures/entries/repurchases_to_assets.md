---
id: repurchases_to_assets
name: Repurchases to assets
area: Payout
table: compustat.funda
fields: [prstkc, at]
aliases: [eqbb_at, buybacks, repurchases]
summary: Stock bought back as a share of total assets.
choices: [Definition]
range: { min: 0 }
---

## Definition

$$
\mathbf{repurchases\_to\_assets} = \dfrac{\mathit{prstkc}}{\mathit{at}}
$$

## Variants in the literature

| Source | Definition | Where |
|---|---|---|
| [common] | As defined above: $\mathbf{repurchases\_to\_assets} = \frac{\mathit{prstkc}}{\mathit{at}}$ | — |
| [code:jkp] | The same formula: Assets fall back on a sum of their parts where missing. | GlobalFactors/accounting_chars.sas (eqbb_x, eqbb_at) |

## Notes

- Purchases of common and preferred stock, from the cash flow statement. It counts stock bought to cover employees' options, and redemptions of preferred stock.

## Code

Follows: [common]

### Stata

```stata
* Repurchases to assets
* From Compustat Fundamentals Annual. Written by frds Measures.
* The standard records: industrial format, standardised, domestic, consolidated.
keep if indfmt == "INDL" & datafmt == "STD" & popsrc == "D" & consol == "C"
gen double repurchases_to_assets = prstkc / at
label variable repurchases_to_assets "Repurchases to assets"
```

### SAS

```sas
/* Repurchases to assets */
/* From Compustat Fundamentals Annual. Written by frds Measures. */
/* The standard records: industrial format, standardised, domestic, consolidated. */
data funda;
  set funda;
  where indfmt = "INDL" and datafmt = "STD" and popsrc = "D" and consol = "C";
run;
data funda;
  set funda;
  _d1 = at;
  if _d1 then repurchases_to_assets = prstkc / _d1; else repurchases_to_assets = .;
  label repurchases_to_assets = "Repurchases to assets";
  drop _:;
run;
```

### R

```r
# Repurchases to assets
# From Compustat Fundamentals Annual. Written by frds Measures.
library(dplyr)
# The standard records: industrial format, standardised, domestic, consolidated.
df <- df |> filter(indfmt == "INDL", datafmt == "STD", popsrc == "D", consol == "C")

df <- df |>
  mutate(
    repurchases_to_assets = prstkc / na_if(at, 0)
  )
```

### Python

```python
# Repurchases to assets
# From Compustat Fundamentals Annual. Written by frds Measures.
# The standard records: industrial format, standardised, domestic, consolidated.
df = df[(df["indfmt"] == "INDL") & (df["datafmt"] == "STD") & (df["popsrc"] == "D") & (df["consol"] == "C")].copy()

df["repurchases_to_assets"] = df["prstkc"] / df["at"].where(lambda s: s != 0)
```

### SQL

```sql
-- Repurchases to assets
-- From Compustat Fundamentals Annual. Written by frds Measures.
-- The standard records: industrial format, standardised, domestic, consolidated.
select *, "prstkc" / nullif("at", 0) as "repurchases_to_assets"
from funda
where "indfmt" = 'INDL' and "datafmt" = 'STD' and "popsrc" = 'D' and "consol" = 'C'
```
