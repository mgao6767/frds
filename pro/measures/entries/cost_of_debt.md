---
id: cost_of_debt
name: Interest rate on debt
area: Capital structure
table: compustat.funda
fields: [xint, dltt, dlc]
aliases: [int_debt, interest_rate, kd]
summary: Interest expense as a share of debt.
choices: [Definition]
---

## Definition

$$
\mathbf{cost\_of\_debt} = \dfrac{\mathit{xint}}{\mathit{dltt} + \mathit{dlc}}
$$

## Variants in the literature

| Source | Definition | Where |
|---|---|---|
| [common] | As defined above: $\mathbf{cost\_of\_debt} = \frac{\mathit{xint}}{\mathit{dltt} + \mathit{dlc}}$ | — |
| [common-average] | Over average debt: $\mathbf{cost\_of\_debt\_average} = \frac{\mathit{xint}}{\frac{\mathit{debt} + \mathit{debt}_{t-1}}{2}}$, where $\mathbf{debt} = \mathit{dltt} + \mathit{dlc}$ | — |
| [code:jkp] | The same formula: Debt there is the sum of long-term and current debt that are there, so one may be missing. | GlobalFactors/accounting_chars.sas (debt_x, int_debt) |

## Notes

- Interest is paid through the year on debt that changes through it: the variant divides by the average of the year's and last year's debt.

## Code

Follows: [common]

### Stata

```stata
* Interest rate on debt
* From Compustat Fundamentals Annual. Written by frds Measures.
* The standard records: industrial format, standardised, domestic, consolidated.
keep if indfmt == "INDL" & datafmt == "STD" & popsrc == "D" & consol == "C"
gen double cost_of_debt = xint / (dltt + dlc)
label variable cost_of_debt "Interest rate on debt"
```

### SAS

```sas
/* Interest rate on debt */
/* From Compustat Fundamentals Annual. Written by frds Measures. */
/* The standard records: industrial format, standardised, domestic, consolidated. */
data funda;
  set funda;
  where indfmt = "INDL" and datafmt = "STD" and popsrc = "D" and consol = "C";
run;
data funda;
  set funda;
  _d1 = dltt + dlc;
  if _d1 then cost_of_debt = xint / _d1; else cost_of_debt = .;
  label cost_of_debt = "Interest rate on debt";
  drop _:;
run;
```

### R

```r
# Interest rate on debt
# From Compustat Fundamentals Annual. Written by frds Measures.
library(dplyr)
# The standard records: industrial format, standardised, domestic, consolidated.
df <- df |> filter(indfmt == "INDL", datafmt == "STD", popsrc == "D", consol == "C")

df <- df |>
  mutate(
    cost_of_debt = xint / na_if(dltt + dlc, 0)
  )
```

### Python

```python
# Interest rate on debt
# From Compustat Fundamentals Annual. Written by frds Measures.
# The standard records: industrial format, standardised, domestic, consolidated.
df = df[(df["indfmt"] == "INDL") & (df["datafmt"] == "STD") & (df["popsrc"] == "D") & (df["consol"] == "C")].copy()

df["cost_of_debt"] = df["xint"] / (df["dltt"] + df["dlc"]).where(lambda s: s != 0)
```

### SQL

```sql
-- Interest rate on debt
-- From Compustat Fundamentals Annual. Written by frds Measures.
-- The standard records: industrial format, standardised, domestic, consolidated.
select *, "xint" / nullif("dltt" + "dlc", 0) as "cost_of_debt"
from funda
where "indfmt" = 'INDL' and "datafmt" = 'STD' and "popsrc" = 'D' and "consol" = 'C'
```
