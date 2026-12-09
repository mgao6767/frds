---
id: dividend_yield
name: Dividend yield
area: Payout
table: compustat.funda
fields: [dvt, prcc_f, csho]
aliases: [div_me, dy, divyield]
summary: Dividends as a share of market equity.
choices: [Definition]
range: { min: 0 }
---

## Definition

$$
\mathbf{dividend\_yield} = \dfrac{\mathit{dvt}}{\mathit{prcc\_f} \times \mathit{csho}}
$$

## Variants in the literature

| Source | Definition | Where |
|---|---|---|
| [common] | As defined above: $\mathbf{dividend\_yield} = \frac{\mathit{dvt}}{\mathit{prcc\_f} \times \mathit{csho}}$ | — |
| [common-common] | Dividends on common stock only: $\mathbf{dividend\_yield\_common} = \frac{\mathit{dvc}}{\mathit{prcc\_f} \times \mathit{csho}}$ | — |
| [code:jkp] | The same formula: Market equity is CRSP's, of the whole company, in the month the accounts are taken to be public, not at the fiscal year's end. Dividends fall back on cash dividends paid where missing. | GlobalFactors/accounting_chars.sas (div_x, div_me) |
| [code:openap] | Differs: CRSP's distributions over twelve months, over the latest price. | Signals/LegacyStataCode/Placebos/DivYieldAnn.do |

## Notes

- Market equity is the fiscal year's closing price times shares outstanding, from Compustat.
- From the annual accounts. A yield from CRSP's distributions over the last twelve months and the latest price is another measure, and is the one in returns work.

## Code

Follows: [common]

### Stata

```stata
* Dividend yield
* From Compustat Fundamentals Annual. Written by frds Measures.
* The standard records: industrial format, standardised, domestic, consolidated.
keep if indfmt == "INDL" & datafmt == "STD" & popsrc == "D" & consol == "C"
gen double dividend_yield = dvt / (prcc_f * csho)
label variable dividend_yield "Dividend yield"
```

### SAS

```sas
/* Dividend yield */
/* From Compustat Fundamentals Annual. Written by frds Measures. */
/* The standard records: industrial format, standardised, domestic, consolidated. */
data funda;
  set funda;
  where indfmt = "INDL" and datafmt = "STD" and popsrc = "D" and consol = "C";
run;
data funda;
  set funda;
  _d1 = prcc_f * csho;
  if _d1 then dividend_yield = dvt / _d1; else dividend_yield = .;
  label dividend_yield = "Dividend yield";
  drop _:;
run;
```

### R

```r
# Dividend yield
# From Compustat Fundamentals Annual. Written by frds Measures.
library(dplyr)
# The standard records: industrial format, standardised, domestic, consolidated.
df <- df |> filter(indfmt == "INDL", datafmt == "STD", popsrc == "D", consol == "C")

df <- df |>
  mutate(
    dividend_yield = dvt / na_if(prcc_f * csho, 0)
  )
```

### Python

```python
# Dividend yield
# From Compustat Fundamentals Annual. Written by frds Measures.
# The standard records: industrial format, standardised, domestic, consolidated.
df = df[(df["indfmt"] == "INDL") & (df["datafmt"] == "STD") & (df["popsrc"] == "D") & (df["consol"] == "C")].copy()

df["dividend_yield"] = df["dvt"] / (df["prcc_f"] * df["csho"]).where(lambda s: s != 0)
```

### SQL

```sql
-- Dividend yield
-- From Compustat Fundamentals Annual. Written by frds Measures.
-- The standard records: industrial format, standardised, domestic, consolidated.
select *, "dvt" / nullif("prcc_f" * "csho", 0) as "dividend_yield"
from funda
where "indfmt" = 'INDL' and "datafmt" = 'STD' and "popsrc" = 'D' and "consol" = 'C'
```
