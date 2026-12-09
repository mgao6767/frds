---
id: cash_flow_margin
name: Cash flow margin
area: Profitability
table: compustat.funda
fields: [oancf, sale]
aliases: [ocf_sale]
summary: Operating cash flow as a share of sales.
choices: [Definition]
---

## Definition

$$
\mathbf{cash\_flow\_margin} = \dfrac{\mathit{oancf}}{\mathit{sale}}
$$

## Variants in the literature

| Source | Definition | Where |
|---|---|---|
| [common] | As defined above: $\mathbf{cash\_flow\_margin} = \frac{\mathit{oancf}}{\mathit{sale}}$ | — |
| [code:jkp] | The same formula: Where operating cash flow is missing, takes income less accruals. Sales fall back on revenue where missing. | GlobalFactors/accounting_chars.sas (ocf_x, ocf_sale) |

## Notes

- Operating cash flow is from the cash flow statement, which most firms have from 1988.

## Code

Follows: [common]

### Stata

```stata
* Cash flow margin
* From Compustat Fundamentals Annual. Written by frds Measures.
* The standard records: industrial format, standardised, domestic, consolidated.
keep if indfmt == "INDL" & datafmt == "STD" & popsrc == "D" & consol == "C"
gen double cash_flow_margin = oancf / sale
label variable cash_flow_margin "Cash flow margin"
```

### SAS

```sas
/* Cash flow margin */
/* From Compustat Fundamentals Annual. Written by frds Measures. */
/* The standard records: industrial format, standardised, domestic, consolidated. */
data funda;
  set funda;
  where indfmt = "INDL" and datafmt = "STD" and popsrc = "D" and consol = "C";
run;
data funda;
  set funda;
  _d1 = sale;
  if _d1 then cash_flow_margin = oancf / _d1; else cash_flow_margin = .;
  label cash_flow_margin = "Cash flow margin";
  drop _:;
run;
```

### R

```r
# Cash flow margin
# From Compustat Fundamentals Annual. Written by frds Measures.
library(dplyr)
# The standard records: industrial format, standardised, domestic, consolidated.
df <- df |> filter(indfmt == "INDL", datafmt == "STD", popsrc == "D", consol == "C")

df <- df |>
  mutate(
    cash_flow_margin = oancf / na_if(sale, 0)
  )
```

### Python

```python
# Cash flow margin
# From Compustat Fundamentals Annual. Written by frds Measures.
# The standard records: industrial format, standardised, domestic, consolidated.
df = df[(df["indfmt"] == "INDL") & (df["datafmt"] == "STD") & (df["popsrc"] == "D") & (df["consol"] == "C")].copy()

df["cash_flow_margin"] = df["oancf"] / df["sale"].where(lambda s: s != 0)
```

### SQL

```sql
-- Cash flow margin
-- From Compustat Fundamentals Annual. Written by frds Measures.
-- The standard records: industrial format, standardised, domestic, consolidated.
select *, "oancf" / nullif("sale", 0) as "cash_flow_margin"
from funda
where "indfmt" = 'INDL' and "datafmt" = 'STD' and "popsrc" = 'D' and "consol" = 'C'
```
