---
id: cash_holdings
name: Cash holdings
area: Assets
table: compustat.funda
fields: [che, at]
aliases: [cash, cash_at, che_at, cashholdings, cash_ratio]
summary: Cash and short-term investments as a share of total assets.
choices: [Definition]
range: { min: 0, max: 1 }
---

## Definition

$$
\mathbf{cash\_holdings} = \dfrac{\mathit{che}}{\mathit{at}}
$$

## Variants in the literature

| Source | Definition | Where |
|---|---|---|
| [common] | As defined above: $\mathbf{cash\_holdings} = \frac{\mathit{che}}{\mathit{at}}$ | — |
| [common-net] | Over net assets: $\mathbf{cash\_holdings\_net} = \frac{\mathit{che}}{\mathit{at} - \mathit{che}}$ | — |
| [code:jkp] | The same formula: Assets fall back on a sum of their parts where missing; missing where assets are zero or less. | GlobalFactors/accounting_chars.sas (cash_at) |
| [code:openap] | Differs: From the quarterly file: cash over assets of the latest quarter. | Signals/LegacyStataCode/Predictors/Cash.do |

## Notes

- Some papers divide by net assets instead, assets less cash: the variant. It can be far above 1 for firms that hold mostly cash.

## Code

Follows: [common]

### Stata

```stata
* Cash holdings
* From Compustat Fundamentals Annual. Written by frds Measures.
* The standard records: industrial format, standardised, domestic, consolidated.
keep if indfmt == "INDL" & datafmt == "STD" & popsrc == "D" & consol == "C"
gen double cash_holdings = che / at
label variable cash_holdings "Cash holdings"
```

### SAS

```sas
/* Cash holdings */
/* From Compustat Fundamentals Annual. Written by frds Measures. */
/* The standard records: industrial format, standardised, domestic, consolidated. */
data funda;
  set funda;
  where indfmt = "INDL" and datafmt = "STD" and popsrc = "D" and consol = "C";
run;
data funda;
  set funda;
  _d1 = at;
  if _d1 then cash_holdings = che / _d1; else cash_holdings = .;
  label cash_holdings = "Cash holdings";
  drop _:;
run;
```

### R

```r
# Cash holdings
# From Compustat Fundamentals Annual. Written by frds Measures.
library(dplyr)
# The standard records: industrial format, standardised, domestic, consolidated.
df <- df |> filter(indfmt == "INDL", datafmt == "STD", popsrc == "D", consol == "C")

df <- df |>
  mutate(
    cash_holdings = che / na_if(at, 0)
  )
```

### Python

```python
# Cash holdings
# From Compustat Fundamentals Annual. Written by frds Measures.
# The standard records: industrial format, standardised, domestic, consolidated.
df = df[(df["indfmt"] == "INDL") & (df["datafmt"] == "STD") & (df["popsrc"] == "D") & (df["consol"] == "C")].copy()

df["cash_holdings"] = df["che"] / df["at"].where(lambda s: s != 0)
```

### SQL

```sql
-- Cash holdings
-- From Compustat Fundamentals Annual. Written by frds Measures.
-- The standard records: industrial format, standardised, domestic, consolidated.
select *, "che" / nullif("at", 0) as "cash_holdings"
from funda
where "indfmt" = 'INDL' and "datafmt" = 'STD' and "popsrc" = 'D' and "consol" = 'C'
```

## References

- [bates2009] Bates, Kahle and Stulz (2009). Why Do U.S. Firms Hold So Much More Cash than They Used To? *Journal of Finance*. doi:10.1111/j.1540-6261.2009.01492.x
