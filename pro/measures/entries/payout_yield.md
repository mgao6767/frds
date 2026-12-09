---
id: payout_yield
name: Payout yield
area: Payout
table: compustat.funda
fields: [dvt, prstkc, prcc_f, csho]
aliases: [eqpo_me, payoutyield, total_yield]
summary: Dividends plus stock bought back, as a share of market equity.
choices: [Definition]
range: { min: 0 }
---

## Definition

$$
\mathbf{payout\_yield} = \dfrac{\mathit{dvt} + \mathit{prstkc}}{\mathit{prcc\_f} \times \mathit{csho}}
$$

## Variants in the literature

| Source | Definition | Where |
|---|---|---|
| [common] | As defined above: $\mathbf{payout\_yield} = \frac{\mathit{dvt} + \mathit{prstkc}}{\mathit{prcc\_f} \times \mathit{csho}}$ | — |
| [common-common] | Dividends on common stock only: $\mathbf{payout\_yield\_common} = \frac{\mathit{dvc} + \mathit{prstkc}}{\mathit{prcc\_f} \times \mathit{csho}}$ | — |
| [code:jkp] | The same formula: Market equity is CRSP's, of the whole company, in the month the accounts are taken to be public, not at the fiscal year's end. | GlobalFactors/accounting_chars.sas (eqpo_x, eqpo_me) |
| [code:openap] | Differs: Dividends on common stock plus stock bought back plus the redemption value of preferred stock, over CRSP's market equity six months before; zero and negative values set to missing. | Signals/LegacyStataCode/Predictors/PayoutYield.do |

## Notes

- Market equity is the fiscal year's closing price times shares outstanding, from Compustat. The published codes take it from CRSP.

## Code

Follows: [common]

### Stata

```stata
* Payout yield
* From Compustat Fundamentals Annual. Written by frds Measures.
* The standard records: industrial format, standardised, domestic, consolidated.
keep if indfmt == "INDL" & datafmt == "STD" & popsrc == "D" & consol == "C"
gen double payout_yield = (dvt + prstkc) / (prcc_f * csho)
label variable payout_yield "Payout yield"
```

### SAS

```sas
/* Payout yield */
/* From Compustat Fundamentals Annual. Written by frds Measures. */
/* The standard records: industrial format, standardised, domestic, consolidated. */
data funda;
  set funda;
  where indfmt = "INDL" and datafmt = "STD" and popsrc = "D" and consol = "C";
run;
data funda;
  set funda;
  _d1 = prcc_f * csho;
  if _d1 then payout_yield = (dvt + prstkc) / _d1; else payout_yield = .;
  label payout_yield = "Payout yield";
  drop _:;
run;
```

### R

```r
# Payout yield
# From Compustat Fundamentals Annual. Written by frds Measures.
library(dplyr)
# The standard records: industrial format, standardised, domestic, consolidated.
df <- df |> filter(indfmt == "INDL", datafmt == "STD", popsrc == "D", consol == "C")

df <- df |>
  mutate(
    payout_yield = (dvt + prstkc) / na_if(prcc_f * csho, 0)
  )
```

### Python

```python
# Payout yield
# From Compustat Fundamentals Annual. Written by frds Measures.
# The standard records: industrial format, standardised, domestic, consolidated.
df = df[(df["indfmt"] == "INDL") & (df["datafmt"] == "STD") & (df["popsrc"] == "D") & (df["consol"] == "C")].copy()

df["payout_yield"] = (df["dvt"] + df["prstkc"]) / (df["prcc_f"] * df["csho"]).where(lambda s: s != 0)
```

### SQL

```sql
-- Payout yield
-- From Compustat Fundamentals Annual. Written by frds Measures.
-- The standard records: industrial format, standardised, domestic, consolidated.
select *, ("dvt" + "prstkc") / nullif("prcc_f" * "csho", 0) as "payout_yield"
from funda
where "indfmt" = 'INDL' and "datafmt" = 'STD' and "popsrc" = 'D' and "consol" = 'C'
```

## References

- [boudoukh2007] Boudoukh, Michaely, Richardson and Roberts (2007). On the Importance of Measuring Payout Yield: Implications for Empirical Asset Pricing. *Journal of Finance*. doi:10.1111/j.1540-6261.2007.01226.x
