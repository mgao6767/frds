---
id: sales_to_working_capital
name: Sales to working capital
area: Efficiency
table: compustat.funda
fields: [sale, act, lct]
aliases: [sale_nwc, wc_turnover]
summary: Sales over current assets less current liabilities.
choices: [Definition]
---

## Definition

$$
\mathbf{sales\_to\_working\_capital} = \dfrac{\mathit{sale}}{\mathit{act} - \mathit{lct}}
$$

## Variants in the literature

| Source | Definition | Where |
|---|---|---|
| [common] | As defined above: $\mathbf{sales\_to\_working\_capital} = \frac{\mathit{sale}}{\mathit{act} - \mathit{lct}}$ | — |
| [common-positive] | Where working capital is positive: $\mathbf{sales\_to\_working\_capital} = \left(\frac{\mathit{sale}}{\mathit{act} - \mathit{lct}}\;\text{where}\;\mathit{act} - \mathit{lct} > 0\right)$ | — |
| [code:jkp] | The same formula: Only where working capital is positive: the variant here. Sales fall back on revenue where missing. | GlobalFactors/accounting_chars.sas (nwc_x, sale_nwc) |

## Notes

- Negative where working capital is, where it has no meaning: the code read against keeps firms with positive working capital.

## Code

Follows: [common]

### Stata

```stata
* Sales to working capital
* From Compustat Fundamentals Annual. Written by frds Measures.
* The standard records: industrial format, standardised, domestic, consolidated.
keep if indfmt == "INDL" & datafmt == "STD" & popsrc == "D" & consol == "C"
gen double sales_to_working_capital = sale / (act - lct)
label variable sales_to_working_capital "Sales to working capital"
```

### SAS

```sas
/* Sales to working capital */
/* From Compustat Fundamentals Annual. Written by frds Measures. */
/* The standard records: industrial format, standardised, domestic, consolidated. */
data funda;
  set funda;
  where indfmt = "INDL" and datafmt = "STD" and popsrc = "D" and consol = "C";
run;
data funda;
  set funda;
  _d1 = act - lct;
  if _d1 then sales_to_working_capital = sale / _d1; else sales_to_working_capital = .;
  label sales_to_working_capital = "Sales to working capital";
  drop _:;
run;
```

### R

```r
# Sales to working capital
# From Compustat Fundamentals Annual. Written by frds Measures.
library(dplyr)
# The standard records: industrial format, standardised, domestic, consolidated.
df <- df |> filter(indfmt == "INDL", datafmt == "STD", popsrc == "D", consol == "C")

df <- df |>
  mutate(
    sales_to_working_capital = sale / na_if(act - lct, 0)
  )
```

### Python

```python
# Sales to working capital
# From Compustat Fundamentals Annual. Written by frds Measures.
# The standard records: industrial format, standardised, domestic, consolidated.
df = df[(df["indfmt"] == "INDL") & (df["datafmt"] == "STD") & (df["popsrc"] == "D") & (df["consol"] == "C")].copy()

df["sales_to_working_capital"] = df["sale"] / (df["act"] - df["lct"]).where(lambda s: s != 0)
```

### SQL

```sql
-- Sales to working capital
-- From Compustat Fundamentals Annual. Written by frds Measures.
-- The standard records: industrial format, standardised, domestic, consolidated.
select *, "sale" / nullif("act" - "lct", 0) as "sales_to_working_capital"
from funda
where "indfmt" = 'INDL' and "datafmt" = 'STD' and "popsrc" = 'D' and "consol" = 'C'
```
