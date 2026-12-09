---
id: operating_margin
name: Operating margin
area: Profitability
table: compustat.funda
fields: [ebit, sale]
aliases: [ebit_sale, ebit_margin]
summary: Earnings before interest and taxes, as a share of sales.
choices: [Definition]
---

## Definition

$$
\mathbf{operating\_margin} = \dfrac{\mathit{ebit}}{\mathit{sale}}
$$

## Variants in the literature

| Source | Definition | Where |
|---|---|---|
| [common] | As defined above: $\mathbf{operating\_margin} = \frac{\mathit{ebit}}{\mathit{sale}}$ | — |
| [code:jkp] | The same formula: Falls back on operating income after depreciation where missing. Sales fall back on revenue where missing. | GlobalFactors/accounting_chars.sas (ebit_x, ebit_sale) |

## Code

Follows: [common]

### Stata

```stata
* Operating margin
* From Compustat Fundamentals Annual. Written by frds Measures.
* The standard records: industrial format, standardised, domestic, consolidated.
keep if indfmt == "INDL" & datafmt == "STD" & popsrc == "D" & consol == "C"
gen double operating_margin = ebit / sale
label variable operating_margin "Operating margin"
```

### SAS

```sas
/* Operating margin */
/* From Compustat Fundamentals Annual. Written by frds Measures. */
/* The standard records: industrial format, standardised, domestic, consolidated. */
data funda;
  set funda;
  where indfmt = "INDL" and datafmt = "STD" and popsrc = "D" and consol = "C";
run;
data funda;
  set funda;
  _d1 = sale;
  if _d1 then operating_margin = ebit / _d1; else operating_margin = .;
  label operating_margin = "Operating margin";
  drop _:;
run;
```

### R

```r
# Operating margin
# From Compustat Fundamentals Annual. Written by frds Measures.
library(dplyr)
# The standard records: industrial format, standardised, domestic, consolidated.
df <- df |> filter(indfmt == "INDL", datafmt == "STD", popsrc == "D", consol == "C")

df <- df |>
  mutate(
    operating_margin = ebit / na_if(sale, 0)
  )
```

### Python

```python
# Operating margin
# From Compustat Fundamentals Annual. Written by frds Measures.
# The standard records: industrial format, standardised, domestic, consolidated.
df = df[(df["indfmt"] == "INDL") & (df["datafmt"] == "STD") & (df["popsrc"] == "D") & (df["consol"] == "C")].copy()

df["operating_margin"] = df["ebit"] / df["sale"].where(lambda s: s != 0)
```

### SQL

```sql
-- Operating margin
-- From Compustat Fundamentals Annual. Written by frds Measures.
-- The standard records: industrial format, standardised, domestic, consolidated.
select *, "ebit" / nullif("sale", 0) as "operating_margin"
from funda
where "indfmt" = 'INDL' and "datafmt" = 'STD' and "popsrc" = 'D' and "consol" = 'C'
```
