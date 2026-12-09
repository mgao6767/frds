---
id: net_profit_margin
name: Net profit margin
area: Profitability
table: compustat.funda
fields: [ni, sale]
aliases: [nix_sale, profit_margin, npm, pm]
summary: Net income as a share of sales.
choices: [Definition]
---

## Definition

$$
\mathbf{net\_profit\_margin} = \dfrac{\mathit{ni}}{\mathit{sale}}
$$

## Variants in the literature

| Source | Definition | Where |
|---|---|---|
| [common] | As defined above: $\mathbf{net\_profit\_margin} = \frac{\mathit{ni}}{\mathit{sale}}$ | — |
| [code:jkp] | The same formula: Sales fall back on revenue where missing. | GlobalFactors/accounting_chars.sas (nix_sale) |

## Code

Follows: [common]

### Stata

```stata
* Net profit margin
* From Compustat Fundamentals Annual. Written by frds Measures.
* The standard records: industrial format, standardised, domestic, consolidated.
keep if indfmt == "INDL" & datafmt == "STD" & popsrc == "D" & consol == "C"
gen double net_profit_margin = ni / sale
label variable net_profit_margin "Net profit margin"
```

### SAS

```sas
/* Net profit margin */
/* From Compustat Fundamentals Annual. Written by frds Measures. */
/* The standard records: industrial format, standardised, domestic, consolidated. */
data funda;
  set funda;
  where indfmt = "INDL" and datafmt = "STD" and popsrc = "D" and consol = "C";
run;
data funda;
  set funda;
  _d1 = sale;
  if _d1 then net_profit_margin = ni / _d1; else net_profit_margin = .;
  label net_profit_margin = "Net profit margin";
  drop _:;
run;
```

### R

```r
# Net profit margin
# From Compustat Fundamentals Annual. Written by frds Measures.
library(dplyr)
# The standard records: industrial format, standardised, domestic, consolidated.
df <- df |> filter(indfmt == "INDL", datafmt == "STD", popsrc == "D", consol == "C")

df <- df |>
  mutate(
    net_profit_margin = ni / na_if(sale, 0)
  )
```

### Python

```python
# Net profit margin
# From Compustat Fundamentals Annual. Written by frds Measures.
# The standard records: industrial format, standardised, domestic, consolidated.
df = df[(df["indfmt"] == "INDL") & (df["datafmt"] == "STD") & (df["popsrc"] == "D") & (df["consol"] == "C")].copy()

df["net_profit_margin"] = df["ni"] / df["sale"].where(lambda s: s != 0)
```

### SQL

```sql
-- Net profit margin
-- From Compustat Fundamentals Annual. Written by frds Measures.
-- The standard records: industrial format, standardised, domestic, consolidated.
select *, "ni" / nullif("sale", 0) as "net_profit_margin"
from funda
where "indfmt" = 'INDL' and "datafmt" = 'STD' and "popsrc" = 'D' and "consol" = 'C'
```
