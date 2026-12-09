---
id: gross_margin
name: Gross margin
area: Profitability
table: compustat.funda
fields: [sale, cogs]
aliases: [gp_sale, gross_profit_margin, gm]
summary: Sales less cost of goods sold, as a share of sales.
choices: [Definition]
range: { max: 1 }
---

## Definition

$$
\mathbf{gross\_margin} = \dfrac{\mathit{sale} - \mathit{cogs}}{\mathit{sale}}
$$

## Variants in the literature

| Source | Definition | Where |
|---|---|---|
| [common] | As defined above: $\mathbf{gross\_margin} = \frac{\mathit{sale} - \mathit{cogs}}{\mathit{sale}}$ | — |
| [code:jkp] | The same formula: Takes Compustat's gross profit item first. Sales fall back on revenue where missing. | GlobalFactors/accounting_chars.sas (gp_x, gp_sale) |

## Code

Follows: [common]

### Stata

```stata
* Gross margin
* From Compustat Fundamentals Annual. Written by frds Measures.
* The standard records: industrial format, standardised, domestic, consolidated.
keep if indfmt == "INDL" & datafmt == "STD" & popsrc == "D" & consol == "C"
gen double gross_margin = (sale - cogs) / sale
label variable gross_margin "Gross margin"
```

### SAS

```sas
/* Gross margin */
/* From Compustat Fundamentals Annual. Written by frds Measures. */
/* The standard records: industrial format, standardised, domestic, consolidated. */
data funda;
  set funda;
  where indfmt = "INDL" and datafmt = "STD" and popsrc = "D" and consol = "C";
run;
data funda;
  set funda;
  _d1 = sale;
  if _d1 then gross_margin = (sale - cogs) / _d1; else gross_margin = .;
  label gross_margin = "Gross margin";
  drop _:;
run;
```

### R

```r
# Gross margin
# From Compustat Fundamentals Annual. Written by frds Measures.
library(dplyr)
# The standard records: industrial format, standardised, domestic, consolidated.
df <- df |> filter(indfmt == "INDL", datafmt == "STD", popsrc == "D", consol == "C")

df <- df |>
  mutate(
    gross_margin = (sale - cogs) / na_if(sale, 0)
  )
```

### Python

```python
# Gross margin
# From Compustat Fundamentals Annual. Written by frds Measures.
# The standard records: industrial format, standardised, domestic, consolidated.
df = df[(df["indfmt"] == "INDL") & (df["datafmt"] == "STD") & (df["popsrc"] == "D") & (df["consol"] == "C")].copy()

df["gross_margin"] = (df["sale"] - df["cogs"]) / df["sale"].where(lambda s: s != 0)
```

### SQL

```sql
-- Gross margin
-- From Compustat Fundamentals Annual. Written by frds Measures.
-- The standard records: industrial format, standardised, domestic, consolidated.
select *, ("sale" - "cogs") / nullif("sale", 0) as "gross_margin"
from funda
where "indfmt" = 'INDL' and "datafmt" = 'STD' and "popsrc" = 'D' and "consol" = 'C'
```
