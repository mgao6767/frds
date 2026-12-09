---
id: equity_issuance
name: Equity issuance
area: Financing
table: compustat.funda
fields: [sstk, at]
aliases: [eqis_at, stock_issuance, seo]
summary: Stock sold as a share of total assets.
choices: [Definition]
range: { min: 0 }
---

## Definition

$$
\mathbf{equity\_issuance} = \dfrac{\mathit{sstk}}{\mathit{at}}
$$

## Variants in the literature

| Source | Definition | Where |
|---|---|---|
| [common] | As defined above: $\mathbf{equity\_issuance} = \frac{\mathit{sstk}}{\mathit{at}}$ | — |
| [code:jkp] | The same formula: Assets fall back on a sum of their parts where missing. | GlobalFactors/accounting_chars.sas (eqis_x, eqis_at) |

## Notes

- Sales of common and preferred stock, from the cash flow statement. It counts stock sold to employees who exercise options.

## Code

Follows: [common]

### Stata

```stata
* Equity issuance
* From Compustat Fundamentals Annual. Written by frds Measures.
* The standard records: industrial format, standardised, domestic, consolidated.
keep if indfmt == "INDL" & datafmt == "STD" & popsrc == "D" & consol == "C"
gen double equity_issuance = sstk / at
label variable equity_issuance "Equity issuance"
```

### SAS

```sas
/* Equity issuance */
/* From Compustat Fundamentals Annual. Written by frds Measures. */
/* The standard records: industrial format, standardised, domestic, consolidated. */
data funda;
  set funda;
  where indfmt = "INDL" and datafmt = "STD" and popsrc = "D" and consol = "C";
run;
data funda;
  set funda;
  _d1 = at;
  if _d1 then equity_issuance = sstk / _d1; else equity_issuance = .;
  label equity_issuance = "Equity issuance";
  drop _:;
run;
```

### R

```r
# Equity issuance
# From Compustat Fundamentals Annual. Written by frds Measures.
library(dplyr)
# The standard records: industrial format, standardised, domestic, consolidated.
df <- df |> filter(indfmt == "INDL", datafmt == "STD", popsrc == "D", consol == "C")

df <- df |>
  mutate(
    equity_issuance = sstk / na_if(at, 0)
  )
```

### Python

```python
# Equity issuance
# From Compustat Fundamentals Annual. Written by frds Measures.
# The standard records: industrial format, standardised, domestic, consolidated.
df = df[(df["indfmt"] == "INDL") & (df["datafmt"] == "STD") & (df["popsrc"] == "D") & (df["consol"] == "C")].copy()

df["equity_issuance"] = df["sstk"] / df["at"].where(lambda s: s != 0)
```

### SQL

```sql
-- Equity issuance
-- From Compustat Fundamentals Annual. Written by frds Measures.
-- The standard records: industrial format, standardised, domestic, consolidated.
select *, "sstk" / nullif("at", 0) as "equity_issuance"
from funda
where "indfmt" = 'INDL' and "datafmt" = 'STD' and "popsrc" = 'D' and "consol" = 'C'
```
