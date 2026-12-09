---
id: ebitda_margin
name: EBITDA margin
area: Profitability
table: compustat.funda
fields: [oibdp, sale]
aliases: [ebitda_sale, operating_margin_bd]
summary: Operating income before depreciation, as a share of sales.
choices: [Definition]
---

## Definition

$$
\mathbf{ebitda\_margin} = \dfrac{\mathit{oibdp}}{\mathit{sale}}
$$

## Variants in the literature

| Source | Definition | Where |
|---|---|---|
| [common] | As defined above: $\mathbf{ebitda\_margin} = \frac{\mathit{oibdp}}{\mathit{sale}}$ | — |
| [code:jkp] | The same formula: Takes Compustat's EBITDA item first, then operating income before depreciation. Sales fall back on revenue where missing. | GlobalFactors/accounting_chars.sas (ebitda_x, ebitda_sale) |

## Code

Follows: [common]

### Stata

```stata
* EBITDA margin
* From Compustat Fundamentals Annual. Written by frds Measures.
* The standard records: industrial format, standardised, domestic, consolidated.
keep if indfmt == "INDL" & datafmt == "STD" & popsrc == "D" & consol == "C"
gen double ebitda_margin = oibdp / sale
label variable ebitda_margin "EBITDA margin"
```

### SAS

```sas
/* EBITDA margin */
/* From Compustat Fundamentals Annual. Written by frds Measures. */
/* The standard records: industrial format, standardised, domestic, consolidated. */
data funda;
  set funda;
  where indfmt = "INDL" and datafmt = "STD" and popsrc = "D" and consol = "C";
run;
data funda;
  set funda;
  _d1 = sale;
  if _d1 then ebitda_margin = oibdp / _d1; else ebitda_margin = .;
  label ebitda_margin = "EBITDA margin";
  drop _:;
run;
```

### R

```r
# EBITDA margin
# From Compustat Fundamentals Annual. Written by frds Measures.
library(dplyr)
# The standard records: industrial format, standardised, domestic, consolidated.
df <- df |> filter(indfmt == "INDL", datafmt == "STD", popsrc == "D", consol == "C")

df <- df |>
  mutate(
    ebitda_margin = oibdp / na_if(sale, 0)
  )
```

### Python

```python
# EBITDA margin
# From Compustat Fundamentals Annual. Written by frds Measures.
# The standard records: industrial format, standardised, domestic, consolidated.
df = df[(df["indfmt"] == "INDL") & (df["datafmt"] == "STD") & (df["popsrc"] == "D") & (df["consol"] == "C")].copy()

df["ebitda_margin"] = df["oibdp"] / df["sale"].where(lambda s: s != 0)
```

### SQL

```sql
-- EBITDA margin
-- From Compustat Fundamentals Annual. Written by frds Measures.
-- The standard records: industrial format, standardised, domestic, consolidated.
select *, "oibdp" / nullif("sale", 0) as "ebitda_margin"
from funda
where "indfmt" = 'INDL' and "datafmt" = 'STD' and "popsrc" = 'D' and "consol" = 'C'
```
