---
id: dividends_to_assets
name: Dividends to assets
area: Payout
table: compustat.funda
fields: [dvt, at]
aliases: [div_at, dividends]
summary: Dividends as a share of total assets.
choices: [Definition]
range: { min: 0 }
---

## Definition

$$
\mathbf{dividends\_to\_assets} = \dfrac{\mathit{dvt}}{\mathit{at}}
$$

## Variants in the literature

| Source | Definition | Where |
|---|---|---|
| [common] | As defined above: $\mathbf{dividends\_to\_assets} = \frac{\mathit{dvt}}{\mathit{at}}$ | — |
| [code:jkp] | The same formula: Dividends fall back on cash dividends paid where missing. Assets fall back on a sum of their parts where missing. | GlobalFactors/accounting_chars.sas (div_x, div_at) |

## Code

Follows: [common]

### Stata

```stata
* Dividends to assets
* From Compustat Fundamentals Annual. Written by frds Measures.
* The standard records: industrial format, standardised, domestic, consolidated.
keep if indfmt == "INDL" & datafmt == "STD" & popsrc == "D" & consol == "C"
gen double dividends_to_assets = dvt / at
label variable dividends_to_assets "Dividends to assets"
```

### SAS

```sas
/* Dividends to assets */
/* From Compustat Fundamentals Annual. Written by frds Measures. */
/* The standard records: industrial format, standardised, domestic, consolidated. */
data funda;
  set funda;
  where indfmt = "INDL" and datafmt = "STD" and popsrc = "D" and consol = "C";
run;
data funda;
  set funda;
  _d1 = at;
  if _d1 then dividends_to_assets = dvt / _d1; else dividends_to_assets = .;
  label dividends_to_assets = "Dividends to assets";
  drop _:;
run;
```

### R

```r
# Dividends to assets
# From Compustat Fundamentals Annual. Written by frds Measures.
library(dplyr)
# The standard records: industrial format, standardised, domestic, consolidated.
df <- df |> filter(indfmt == "INDL", datafmt == "STD", popsrc == "D", consol == "C")

df <- df |>
  mutate(
    dividends_to_assets = dvt / na_if(at, 0)
  )
```

### Python

```python
# Dividends to assets
# From Compustat Fundamentals Annual. Written by frds Measures.
# The standard records: industrial format, standardised, domestic, consolidated.
df = df[(df["indfmt"] == "INDL") & (df["datafmt"] == "STD") & (df["popsrc"] == "D") & (df["consol"] == "C")].copy()

df["dividends_to_assets"] = df["dvt"] / df["at"].where(lambda s: s != 0)
```

### SQL

```sql
-- Dividends to assets
-- From Compustat Fundamentals Annual. Written by frds Measures.
-- The standard records: industrial format, standardised, domestic, consolidated.
select *, "dvt" / nullif("at", 0) as "dividends_to_assets"
from funda
where "indfmt" = 'INDL' and "datafmt" = 'STD' and "popsrc" = 'D' and "consol" = 'C'
```
