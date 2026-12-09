---
id: depreciation_rate
name: Depreciation rate
area: Assets
table: compustat.funda
fields: [dp, ppent]
aliases: [depr, dp_ppent]
summary: Depreciation and amortization as a share of net property, plant and equipment.
choices: [Definition]
range: { min: 0 }
---

## Definition

$$
\mathbf{depreciation\_rate} = \dfrac{\mathit{dp}}{\mathit{ppent}}
$$

## Variants in the literature

| Source | Definition | Where |
|---|---|---|
| [common] | As defined above: $\mathbf{depreciation\_rate} = \frac{\mathit{dp}}{\mathit{ppent}}$ | — |
| [code:openap] | The same formula: That code's data first takes as zero, where missing: depreciation. | Signals/LegacyStataCode/Placebos/depr.do |

## Code

Follows: [common]

### Stata

```stata
* Depreciation rate
* From Compustat Fundamentals Annual. Written by frds Measures.
* The standard records: industrial format, standardised, domestic, consolidated.
keep if indfmt == "INDL" & datafmt == "STD" & popsrc == "D" & consol == "C"
gen double depreciation_rate = dp / ppent
label variable depreciation_rate "Depreciation rate"
```

### SAS

```sas
/* Depreciation rate */
/* From Compustat Fundamentals Annual. Written by frds Measures. */
/* The standard records: industrial format, standardised, domestic, consolidated. */
data funda;
  set funda;
  where indfmt = "INDL" and datafmt = "STD" and popsrc = "D" and consol = "C";
run;
data funda;
  set funda;
  _d1 = ppent;
  if _d1 then depreciation_rate = dp / _d1; else depreciation_rate = .;
  label depreciation_rate = "Depreciation rate";
  drop _:;
run;
```

### R

```r
# Depreciation rate
# From Compustat Fundamentals Annual. Written by frds Measures.
library(dplyr)
# The standard records: industrial format, standardised, domestic, consolidated.
df <- df |> filter(indfmt == "INDL", datafmt == "STD", popsrc == "D", consol == "C")

df <- df |>
  mutate(
    depreciation_rate = dp / na_if(ppent, 0)
  )
```

### Python

```python
# Depreciation rate
# From Compustat Fundamentals Annual. Written by frds Measures.
# The standard records: industrial format, standardised, domestic, consolidated.
df = df[(df["indfmt"] == "INDL") & (df["datafmt"] == "STD") & (df["popsrc"] == "D") & (df["consol"] == "C")].copy()

df["depreciation_rate"] = df["dp"] / df["ppent"].where(lambda s: s != 0)
```

### SQL

```sql
-- Depreciation rate
-- From Compustat Fundamentals Annual. Written by frds Measures.
-- The standard records: industrial format, standardised, domestic, consolidated.
select *, "dp" / nullif("ppent", 0) as "depreciation_rate"
from funda
where "indfmt" = 'INDL' and "datafmt" = 'STD' and "popsrc" = 'D' and "consol" = 'C'
```

## References

- [holthausen1992] Holthausen and Larcker (1992). The prediction of stock returns using financial statement information. *Journal of Accounting and Economics*. doi:10.1016/0165-4101(92)90025-w
