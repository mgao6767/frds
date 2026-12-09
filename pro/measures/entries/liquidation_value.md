---
id: liquidation_value
name: Tangibility (expected liquidation value)
area: Assets
table: compustat.funda
fields: [che, rect, invt, ppegt, at]
aliases: [tang, tangibility, liq_value, debt_capacity]
summary: "What the firm's assets would be expected to fetch if sold off: cash in full, 71.5% of receivables, 54.7% of inventory and 53.5% of gross property, plant and equipment, as a share of total assets."
choices: [Definition]
---

## Definition

$$
\mathbf{liquidation\_value} = \dfrac{\mathit{che} + 0.715 \times \mathit{rect} + 0.547 \times \mathit{invt} + 0.535 \times \mathit{ppegt}}{\mathit{at}}
$$

## Variants in the literature

| Source | Definition | Where |
|---|---|---|
| [common] | As defined above: $\mathbf{liquidation\_value} = \frac{\mathit{che} + 0.715 \times \mathit{rect} + 0.547 \times \mathit{invt} + 0.535 \times \mathit{ppegt}}{\mathit{at}}$ | — |
| [code:jkp] | The same formula: Assets fall back on a sum of their parts where missing, and negative cash is taken as missing. | GlobalFactors/accounting_chars.sas (tangibility) |
| [code:openap] | The same formula: Keeps manufacturers (SIC 2000 to 3999). That code's data first takes as zero, where missing: cash, receivables and inventory. | Signals/LegacyStataCode/Predictors/tang.do |

## Notes

- The shares are Berger, Ofek and Swary's estimates of what each kind of asset fetches in a sale of discontinued operations.
- Not the share of fixed assets in total assets, which is the entry Asset tangibility.
- Papers that use it as debt capacity keep manufacturers only.

## Code

Follows: [common]

### Stata

```stata
* Tangibility (expected liquidation value)
* From Compustat Fundamentals Annual. Written by frds Measures.
* The standard records: industrial format, standardised, domestic, consolidated.
keep if indfmt == "INDL" & datafmt == "STD" & popsrc == "D" & consol == "C"
gen double liquidation_value = (che + 0.715 * rect + 0.547 * invt + 0.535 * ppegt) / at
label variable liquidation_value "Tangibility (expected liquidation value)"
```

### SAS

```sas
/* Tangibility (expected liquidation value) */
/* From Compustat Fundamentals Annual. Written by frds Measures. */
/* The standard records: industrial format, standardised, domestic, consolidated. */
data funda;
  set funda;
  where indfmt = "INDL" and datafmt = "STD" and popsrc = "D" and consol = "C";
run;
data funda;
  set funda;
  _d1 = at;
  if _d1 then liquidation_value = (che + 0.715 * rect + 0.547 * invt + 0.535 * ppegt) / _d1; else liquidation_value = .;
  label liquidation_value = "Tangibility (expected liquidation value)";
  drop _:;
run;
```

### R

```r
# Tangibility (expected liquidation value)
# From Compustat Fundamentals Annual. Written by frds Measures.
library(dplyr)
# The standard records: industrial format, standardised, domestic, consolidated.
df <- df |> filter(indfmt == "INDL", datafmt == "STD", popsrc == "D", consol == "C")

df <- df |>
  mutate(
    liquidation_value = (che + 0.715 * rect + 0.547 * invt + 0.535 * ppegt) / na_if(at, 0)
  )
```

### Python

```python
# Tangibility (expected liquidation value)
# From Compustat Fundamentals Annual. Written by frds Measures.
# The standard records: industrial format, standardised, domestic, consolidated.
df = df[(df["indfmt"] == "INDL") & (df["datafmt"] == "STD") & (df["popsrc"] == "D") & (df["consol"] == "C")].copy()

df["liquidation_value"] = (df["che"] + 0.715 * df["rect"] + 0.547 * df["invt"] + 0.535 * df["ppegt"]) / df["at"].where(lambda s: s != 0)
```

### SQL

```sql
-- Tangibility (expected liquidation value)
-- From Compustat Fundamentals Annual. Written by frds Measures.
-- The standard records: industrial format, standardised, domestic, consolidated.
select *, ("che" + 0.715 * "rect" + 0.547 * "invt" + 0.535 * "ppegt") / nullif("at", 0) as "liquidation_value"
from funda
where "indfmt" = 'INDL' and "datafmt" = 'STD' and "popsrc" = 'D' and "consol" = 'C'
```

## References

- [berger1996] Berger, Ofek and Swary (1996). Investor valuation of the abandonment option. *Journal of Financial Economics*. doi:10.1016/0304-405x(96)00877-x
- [almeida2007] Almeida and Campello (2007). Financial Constraints, Asset Tangibility, and Corporate Investment. *Review of Financial Studies*. doi:10.1093/rfs/hhm019
- [hahn2009] Hahn and Lee (2009). Financial Constraints, Debt Capacity, and the Cross-section of Stock Returns. *Journal of Finance*. doi:10.1111/j.1540-6261.2009.01452.x
