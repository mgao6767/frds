---
id: free_cash_flow
name: Free cash flow
area: Profitability
table: compustat.funda
fields: [oancf, capx, at]
aliases: [fcf, fcf_at, fcf_sale]
summary: Operating cash flow less capital expenditures, as a share of total assets.
choices: [Definition]
---

## Definition

$$
\mathbf{free\_cash\_flow} = \dfrac{\mathit{oancf} - \mathit{capx}}{\mathit{at}}
$$

## Variants in the literature

| Source | Definition | Where |
|---|---|---|
| [common] | As defined above: $\mathbf{free\_cash\_flow} = \frac{\mathit{oancf} - \mathit{capx}}{\mathit{at}}$ | — |
| [common-sales] | Over sales: $\mathbf{free\_cash\_flow\_sales} = \frac{\mathit{oancf} - \mathit{capx}}{\mathit{sale}}$ | — |
| [code:jkp] | Differs: The same free cash flow, over sales: the variant here. Where operating cash flow is missing, takes income less accruals. | GlobalFactors/accounting_chars.sas (fcf_x, fcf_sale) |

## Notes

- Cash from operations after investment in fixed capital, before anything paid to or raised from investors.

## Code

Follows: [common]

### Stata

```stata
* Free cash flow
* From Compustat Fundamentals Annual. Written by frds Measures.
* The standard records: industrial format, standardised, domestic, consolidated.
keep if indfmt == "INDL" & datafmt == "STD" & popsrc == "D" & consol == "C"
gen double free_cash_flow = (oancf - capx) / at
label variable free_cash_flow "Free cash flow"
```

### SAS

```sas
/* Free cash flow */
/* From Compustat Fundamentals Annual. Written by frds Measures. */
/* The standard records: industrial format, standardised, domestic, consolidated. */
data funda;
  set funda;
  where indfmt = "INDL" and datafmt = "STD" and popsrc = "D" and consol = "C";
run;
data funda;
  set funda;
  _d1 = at;
  if _d1 then free_cash_flow = (oancf - capx) / _d1; else free_cash_flow = .;
  label free_cash_flow = "Free cash flow";
  drop _:;
run;
```

### R

```r
# Free cash flow
# From Compustat Fundamentals Annual. Written by frds Measures.
library(dplyr)
# The standard records: industrial format, standardised, domestic, consolidated.
df <- df |> filter(indfmt == "INDL", datafmt == "STD", popsrc == "D", consol == "C")

df <- df |>
  mutate(
    free_cash_flow = (oancf - capx) / na_if(at, 0)
  )
```

### Python

```python
# Free cash flow
# From Compustat Fundamentals Annual. Written by frds Measures.
# The standard records: industrial format, standardised, domestic, consolidated.
df = df[(df["indfmt"] == "INDL") & (df["datafmt"] == "STD") & (df["popsrc"] == "D") & (df["consol"] == "C")].copy()

df["free_cash_flow"] = (df["oancf"] - df["capx"]) / df["at"].where(lambda s: s != 0)
```

### SQL

```sql
-- Free cash flow
-- From Compustat Fundamentals Annual. Written by frds Measures.
-- The standard records: industrial format, standardised, domestic, consolidated.
select *, ("oancf" - "capx") / nullif("at", 0) as "free_cash_flow"
from funda
where "indfmt" = 'INDL' and "datafmt" = 'STD' and "popsrc" = 'D' and "consol" = 'C'
```
