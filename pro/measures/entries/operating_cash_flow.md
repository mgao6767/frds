---
id: operating_cash_flow
name: Operating cash flow
area: Profitability
table: compustat.funda
fields: [oancf, at]
aliases: [ocf_at, cfo, cfo_at]
summary: Operating cash flow as a share of total assets.
choices: [Definition]
---

## Definition

$$
\mathbf{operating\_cash\_flow} = \dfrac{\mathit{oancf}}{\mathit{at}}
$$

## Variants in the literature

| Source | Definition | Where |
|---|---|---|
| [common] | As defined above: $\mathbf{operating\_cash\_flow} = \frac{\mathit{oancf}}{\mathit{at}}$ | — |
| [code:jkp] | The same formula: Where operating cash flow is missing, takes income less accruals. Assets fall back on a sum of their parts where missing. | GlobalFactors/accounting_chars.sas (ocf_x, ocf_at) |

## Notes

- Operating cash flow is from the cash flow statement, which most firms have from 1988.

## Code

Follows: [common]

### Stata

```stata
* Operating cash flow
* From Compustat Fundamentals Annual. Written by frds Measures.
* The standard records: industrial format, standardised, domestic, consolidated.
keep if indfmt == "INDL" & datafmt == "STD" & popsrc == "D" & consol == "C"
gen double operating_cash_flow = oancf / at
label variable operating_cash_flow "Operating cash flow"
```

### SAS

```sas
/* Operating cash flow */
/* From Compustat Fundamentals Annual. Written by frds Measures. */
/* The standard records: industrial format, standardised, domestic, consolidated. */
data funda;
  set funda;
  where indfmt = "INDL" and datafmt = "STD" and popsrc = "D" and consol = "C";
run;
data funda;
  set funda;
  _d1 = at;
  if _d1 then operating_cash_flow = oancf / _d1; else operating_cash_flow = .;
  label operating_cash_flow = "Operating cash flow";
  drop _:;
run;
```

### R

```r
# Operating cash flow
# From Compustat Fundamentals Annual. Written by frds Measures.
library(dplyr)
# The standard records: industrial format, standardised, domestic, consolidated.
df <- df |> filter(indfmt == "INDL", datafmt == "STD", popsrc == "D", consol == "C")

df <- df |>
  mutate(
    operating_cash_flow = oancf / na_if(at, 0)
  )
```

### Python

```python
# Operating cash flow
# From Compustat Fundamentals Annual. Written by frds Measures.
# The standard records: industrial format, standardised, domestic, consolidated.
df = df[(df["indfmt"] == "INDL") & (df["datafmt"] == "STD") & (df["popsrc"] == "D") & (df["consol"] == "C")].copy()

df["operating_cash_flow"] = df["oancf"] / df["at"].where(lambda s: s != 0)
```

### SQL

```sql
-- Operating cash flow
-- From Compustat Fundamentals Annual. Written by frds Measures.
-- The standard records: industrial format, standardised, domestic, consolidated.
select *, "oancf" / nullif("at", 0) as "operating_cash_flow"
from funda
where "indfmt" = 'INDL' and "datafmt" = 'STD' and "popsrc" = 'D' and "consol" = 'C'
```
