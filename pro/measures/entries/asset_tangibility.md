---
id: asset_tangibility
name: Asset tangibility
area: Assets
table: compustat.funda
fields: [ppent, at]
aliases: [tang, tangibility, ppe_at, ppent_at]
summary: Net property, plant and equipment as a share of total assets.
choices: [Definition]
range: { min: 0, max: 1 }
---

## Definition

$$
\mathbf{asset\_tangibility} = \dfrac{\mathit{ppent}}{\mathit{at}}
$$

## Variants in the literature

| Source | Definition | Where |
|---|---|---|
| [common] | As defined above: $\mathbf{asset\_tangibility} = \frac{\mathit{ppent}}{\mathit{at}}$ | — |

## Notes

- The definition is taken from frds Python package (framework branch), docs/measures/asset_tangibility.md.

## Code

Follows: [common]

### Stata

```stata
* Asset tangibility
* From Compustat Fundamentals Annual. Written by frds Measures.
* The standard records: industrial format, standardised, domestic, consolidated.
keep if indfmt == "INDL" & datafmt == "STD" & popsrc == "D" & consol == "C"
gen double asset_tangibility = ppent / at
label variable asset_tangibility "Asset tangibility"
```

### SAS

```sas
/* Asset tangibility */
/* From Compustat Fundamentals Annual. Written by frds Measures. */
/* The standard records: industrial format, standardised, domestic, consolidated. */
data funda;
  set funda;
  where indfmt = "INDL" and datafmt = "STD" and popsrc = "D" and consol = "C";
run;
data funda;
  set funda;
  _d1 = at;
  if _d1 then asset_tangibility = ppent / _d1; else asset_tangibility = .;
  label asset_tangibility = "Asset tangibility";
  drop _:;
run;
```

### R

```r
# Asset tangibility
# From Compustat Fundamentals Annual. Written by frds Measures.
library(dplyr)
# The standard records: industrial format, standardised, domestic, consolidated.
df <- df |> filter(indfmt == "INDL", datafmt == "STD", popsrc == "D", consol == "C")

df <- df |>
  mutate(
    asset_tangibility = ppent / na_if(at, 0)
  )
```

### Python

```python
# Asset tangibility
# From Compustat Fundamentals Annual. Written by frds Measures.
# The standard records: industrial format, standardised, domestic, consolidated.
df = df[(df["indfmt"] == "INDL") & (df["datafmt"] == "STD") & (df["popsrc"] == "D") & (df["consol"] == "C")].copy()

df["asset_tangibility"] = df["ppent"] / df["at"].where(lambda s: s != 0)
```

### SQL

```sql
-- Asset tangibility
-- From Compustat Fundamentals Annual. Written by frds Measures.
-- The standard records: industrial format, standardised, domestic, consolidated.
select *, "ppent" / nullif("at", 0) as "asset_tangibility"
from funda
where "indfmt" = 'INDL' and "datafmt" = 'STD' and "popsrc" = 'D' and "consol" = 'C'
```
