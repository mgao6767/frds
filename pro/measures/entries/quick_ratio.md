---
id: quick_ratio
name: Quick ratio
area: Liquidity
table: compustat.funda
fields: [act, invt, lct]
aliases: [quick, caliq_cl, acid_test]
summary: Current assets other than inventory, over current liabilities.
choices: [Definition]
range: { min: 0 }
---

## Definition

$$
\mathbf{quick\_ratio} = \dfrac{\mathit{act} - \mathit{invt}}{\mathit{lct}}
$$

## Variants in the literature

| Source | Definition | Where |
|---|---|---|
| [common] | As defined above: $\mathbf{quick\_ratio} = \frac{\mathit{act} - \mathit{invt}}{\mathit{lct}}$ | — |
| [code:openap] | The same formula: That code's data first takes as zero, where missing: current assets, inventory and current liabilities. | Signals/LegacyStataCode/Placebos/quick.do |
| [code:jkp] | The same formula: Falls back on cash plus receivables where current assets or inventory are missing; only where current liabilities are positive. | GlobalFactors/accounting_chars.sas (caliq_x, caliq_cl) |

## Code

Follows: [common]

### Stata

```stata
* Quick ratio
* From Compustat Fundamentals Annual. Written by frds Measures.
* The standard records: industrial format, standardised, domestic, consolidated.
keep if indfmt == "INDL" & datafmt == "STD" & popsrc == "D" & consol == "C"
gen double quick_ratio = (act - invt) / lct
label variable quick_ratio "Quick ratio"
```

### SAS

```sas
/* Quick ratio */
/* From Compustat Fundamentals Annual. Written by frds Measures. */
/* The standard records: industrial format, standardised, domestic, consolidated. */
data funda;
  set funda;
  where indfmt = "INDL" and datafmt = "STD" and popsrc = "D" and consol = "C";
run;
data funda;
  set funda;
  _d1 = lct;
  if _d1 then quick_ratio = (act - invt) / _d1; else quick_ratio = .;
  label quick_ratio = "Quick ratio";
  drop _:;
run;
```

### R

```r
# Quick ratio
# From Compustat Fundamentals Annual. Written by frds Measures.
library(dplyr)
# The standard records: industrial format, standardised, domestic, consolidated.
df <- df |> filter(indfmt == "INDL", datafmt == "STD", popsrc == "D", consol == "C")

df <- df |>
  mutate(
    quick_ratio = (act - invt) / na_if(lct, 0)
  )
```

### Python

```python
# Quick ratio
# From Compustat Fundamentals Annual. Written by frds Measures.
# The standard records: industrial format, standardised, domestic, consolidated.
df = df[(df["indfmt"] == "INDL") & (df["datafmt"] == "STD") & (df["popsrc"] == "D") & (df["consol"] == "C")].copy()

df["quick_ratio"] = (df["act"] - df["invt"]) / df["lct"].where(lambda s: s != 0)
```

### SQL

```sql
-- Quick ratio
-- From Compustat Fundamentals Annual. Written by frds Measures.
-- The standard records: industrial format, standardised, domestic, consolidated.
select *, ("act" - "invt") / nullif("lct", 0) as "quick_ratio"
from funda
where "indfmt" = 'INDL' and "datafmt" = 'STD' and "popsrc" = 'D' and "consol" = 'C'
```

## References

- [ou1989] Ou and Penman (1989). Financial statement analysis and the prediction of stock returns. *Journal of Accounting and Economics*. doi:10.1016/0165-4101(89)90017-7
