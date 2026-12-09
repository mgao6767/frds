---
id: cash_ratio
name: Cash ratio
area: Liquidity
table: compustat.funda
fields: [che, lct]
aliases: [cash_cl, cash_to_cl]
summary: Cash and short-term investments over current liabilities.
choices: [Definition]
range: { min: 0 }
---

## Definition

$$
\mathbf{cash\_ratio} = \dfrac{\mathit{che}}{\mathit{lct}}
$$

## Variants in the literature

| Source | Definition | Where |
|---|---|---|
| [common] | As defined above: $\mathbf{cash\_ratio} = \frac{\mathit{che}}{\mathit{lct}}$ | — |
| [code:jkp] | The same formula: Only where current liabilities are positive, which fall back on a sum of their parts where missing. | GlobalFactors/accounting_chars.sas (cash_cl) |

## Code

Follows: [common]

### Stata

```stata
* Cash ratio
* From Compustat Fundamentals Annual. Written by frds Measures.
* The standard records: industrial format, standardised, domestic, consolidated.
keep if indfmt == "INDL" & datafmt == "STD" & popsrc == "D" & consol == "C"
gen double cash_ratio = che / lct
label variable cash_ratio "Cash ratio"
```

### SAS

```sas
/* Cash ratio */
/* From Compustat Fundamentals Annual. Written by frds Measures. */
/* The standard records: industrial format, standardised, domestic, consolidated. */
data funda;
  set funda;
  where indfmt = "INDL" and datafmt = "STD" and popsrc = "D" and consol = "C";
run;
data funda;
  set funda;
  _d1 = lct;
  if _d1 then cash_ratio = che / _d1; else cash_ratio = .;
  label cash_ratio = "Cash ratio";
  drop _:;
run;
```

### R

```r
# Cash ratio
# From Compustat Fundamentals Annual. Written by frds Measures.
library(dplyr)
# The standard records: industrial format, standardised, domestic, consolidated.
df <- df |> filter(indfmt == "INDL", datafmt == "STD", popsrc == "D", consol == "C")

df <- df |>
  mutate(
    cash_ratio = che / na_if(lct, 0)
  )
```

### Python

```python
# Cash ratio
# From Compustat Fundamentals Annual. Written by frds Measures.
# The standard records: industrial format, standardised, domestic, consolidated.
df = df[(df["indfmt"] == "INDL") & (df["datafmt"] == "STD") & (df["popsrc"] == "D") & (df["consol"] == "C")].copy()

df["cash_ratio"] = df["che"] / df["lct"].where(lambda s: s != 0)
```

### SQL

```sql
-- Cash ratio
-- From Compustat Fundamentals Annual. Written by frds Measures.
-- The standard records: industrial format, standardised, domestic, consolidated.
select *, "che" / nullif("lct", 0) as "cash_ratio"
from funda
where "indfmt" = 'INDL' and "datafmt" = 'STD' and "popsrc" = 'D' and "consol" = 'C'
```
