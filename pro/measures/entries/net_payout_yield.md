---
id: net_payout_yield
name: Net payout yield
area: Payout
table: compustat.funda
fields: [dvc, prstkc, sstk, prcc_f, csho]
aliases: [eqnpo_me, netpayoutyield]
summary: Dividends on common stock plus stock bought back, less stock sold, as a share of market equity.
choices: [Definition]
---

## Definition

$$
\mathbf{net\_payout\_yield} = \dfrac{\mathit{dvc} + \mathit{prstkc} - \mathit{sstk}}{\mathit{prcc\_f} \times \mathit{csho}}
$$

## Variants in the literature

| Source | Definition | Where |
|---|---|---|
| [common] | As defined above: $\mathbf{net\_payout\_yield} = \frac{\mathit{dvc} + \mathit{prstkc} - \mathit{sstk}}{\mathit{prcc\_f} \times \mathit{csho}}$ | — |
| [code:openap] | The same formula: Market equity is CRSP's, six months before. Drops values of exactly zero, financial firms, and firms with common equity of zero or less. | Signals/LegacyStataCode/Predictors/NetPayoutYield.do |
| [code:jkp] | Differs: All dividends, not those on common stock only, over CRSP's market equity in the month the accounts are taken to be public. | GlobalFactors/accounting_chars.sas (eqnpo_x, eqnpo_me) |

## Notes

- Market equity is the fiscal year's closing price times shares outstanding, from Compustat. The published codes take it from CRSP.

## Code

Follows: [common]

### Stata

```stata
* Net payout yield
* From Compustat Fundamentals Annual. Written by frds Measures.
* The standard records: industrial format, standardised, domestic, consolidated.
keep if indfmt == "INDL" & datafmt == "STD" & popsrc == "D" & consol == "C"
gen double net_payout_yield = (dvc + prstkc - sstk) / (prcc_f * csho)
label variable net_payout_yield "Net payout yield"
```

### SAS

```sas
/* Net payout yield */
/* From Compustat Fundamentals Annual. Written by frds Measures. */
/* The standard records: industrial format, standardised, domestic, consolidated. */
data funda;
  set funda;
  where indfmt = "INDL" and datafmt = "STD" and popsrc = "D" and consol = "C";
run;
data funda;
  set funda;
  _d1 = prcc_f * csho;
  if _d1 then net_payout_yield = (dvc + prstkc - sstk) / _d1; else net_payout_yield = .;
  label net_payout_yield = "Net payout yield";
  drop _:;
run;
```

### R

```r
# Net payout yield
# From Compustat Fundamentals Annual. Written by frds Measures.
library(dplyr)
# The standard records: industrial format, standardised, domestic, consolidated.
df <- df |> filter(indfmt == "INDL", datafmt == "STD", popsrc == "D", consol == "C")

df <- df |>
  mutate(
    net_payout_yield = (dvc + prstkc - sstk) / na_if(prcc_f * csho, 0)
  )
```

### Python

```python
# Net payout yield
# From Compustat Fundamentals Annual. Written by frds Measures.
# The standard records: industrial format, standardised, domestic, consolidated.
df = df[(df["indfmt"] == "INDL") & (df["datafmt"] == "STD") & (df["popsrc"] == "D") & (df["consol"] == "C")].copy()

df["net_payout_yield"] = (df["dvc"] + df["prstkc"] - df["sstk"]) / (df["prcc_f"] * df["csho"]).where(lambda s: s != 0)
```

### SQL

```sql
-- Net payout yield
-- From Compustat Fundamentals Annual. Written by frds Measures.
-- The standard records: industrial format, standardised, domestic, consolidated.
select *, ("dvc" + "prstkc" - "sstk") / nullif("prcc_f" * "csho", 0) as "net_payout_yield"
from funda
where "indfmt" = 'INDL' and "datafmt" = 'STD' and "popsrc" = 'D' and "consol" = 'C'
```

## References

- [boudoukh2007] Boudoukh, Michaely, Richardson and Roberts (2007). On the Importance of Measuring Payout Yield: Implications for Empirical Asset Pricing. *Journal of Finance*. doi:10.1111/j.1540-6261.2007.01226.x
