---
id: ocf_to_debt
name: Operating cash flow to debt
area: Capital structure
table: compustat.funda
fields: [oancf, dltt, dlc]
aliases: [ocf_debt, cfo_debt]
summary: Operating cash flow over long-term debt plus debt in current liabilities.
choices: [Definition]
---

## Definition

$$
\mathbf{ocf\_to\_debt} = \dfrac{\mathit{oancf}}{\mathit{dltt} + \mathit{dlc}}
$$

## Variants in the literature

| Source | Definition | Where |
|---|---|---|
| [common] | As defined above: $\mathbf{ocf\_to\_debt} = \frac{\mathit{oancf}}{\mathit{dltt} + \mathit{dlc}}$ | — |
| [code:jkp] | The same formula: Where operating cash flow is missing, takes income less accruals. Debt there is the sum of long-term and current debt that are there, so one may be missing. | GlobalFactors/accounting_chars.sas (ocf_x, debt_x, ocf_debt) |

## Code

Follows: [common]

### Stata

```stata
* Operating cash flow to debt
* From Compustat Fundamentals Annual. Written by frds Measures.
* The standard records: industrial format, standardised, domestic, consolidated.
keep if indfmt == "INDL" & datafmt == "STD" & popsrc == "D" & consol == "C"
gen double ocf_to_debt = oancf / (dltt + dlc)
label variable ocf_to_debt "Operating cash flow to debt"
```

### SAS

```sas
/* Operating cash flow to debt */
/* From Compustat Fundamentals Annual. Written by frds Measures. */
/* The standard records: industrial format, standardised, domestic, consolidated. */
data funda;
  set funda;
  where indfmt = "INDL" and datafmt = "STD" and popsrc = "D" and consol = "C";
run;
data funda;
  set funda;
  _d1 = dltt + dlc;
  if _d1 then ocf_to_debt = oancf / _d1; else ocf_to_debt = .;
  label ocf_to_debt = "Operating cash flow to debt";
  drop _:;
run;
```

### R

```r
# Operating cash flow to debt
# From Compustat Fundamentals Annual. Written by frds Measures.
library(dplyr)
# The standard records: industrial format, standardised, domestic, consolidated.
df <- df |> filter(indfmt == "INDL", datafmt == "STD", popsrc == "D", consol == "C")

df <- df |>
  mutate(
    ocf_to_debt = oancf / na_if(dltt + dlc, 0)
  )
```

### Python

```python
# Operating cash flow to debt
# From Compustat Fundamentals Annual. Written by frds Measures.
# The standard records: industrial format, standardised, domestic, consolidated.
df = df[(df["indfmt"] == "INDL") & (df["datafmt"] == "STD") & (df["popsrc"] == "D") & (df["consol"] == "C")].copy()

df["ocf_to_debt"] = df["oancf"] / (df["dltt"] + df["dlc"]).where(lambda s: s != 0)
```

### SQL

```sql
-- Operating cash flow to debt
-- From Compustat Fundamentals Annual. Written by frds Measures.
-- The standard records: industrial format, standardised, domestic, consolidated.
select *, "oancf" / nullif("dltt" + "dlc", 0) as "ocf_to_debt"
from funda
where "indfmt" = 'INDL' and "datafmt" = 'STD' and "popsrc" = 'D' and "consol" = 'C'
```
