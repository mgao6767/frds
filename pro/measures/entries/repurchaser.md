---
id: repurchaser
name: Share repurchaser
area: Payout
table: compustat.funda
fields: [prstkc]
aliases: [sharerepurchase, buyback_dummy, repurchase_dummy]
summary: One for a firm that bought back stock in the year, zero for one that did not.
choices: [Definition]
range: { min: 0, max: 1 }
---

## Definition

$$
\mathbf{repurchaser} = \mathbf{1}\left[\mathit{prstkc} > 0\right]
$$

## Variants in the literature

| Source | Definition | Where |
|---|---|---|
| [common] | As defined above: $\mathbf{repurchaser} = \mathbf{1}\left[\mathit{prstkc} > 0\right]$ | — |
| [common-zero] | Missing purchases as none: $\mathbf{repurchaser\_zero} = \left(\mathbf{1}\left[\mathit{prstkc} > 0\right]\;\text{or}\;0\;\text{if missing}\right)$ | — |
| [code:openap] | The same formula: That code's data first takes as zero, where missing: purchases of stock: the variant here. | Signals/LegacyStataCode/Predictors/ShareRepurchase.do |

## Notes

- Missing where purchases of stock are missing; the variant counts those as none.

## Code

Follows: [common]

### Stata

```stata
* Share repurchaser
* From Compustat Fundamentals Annual. Written by frds Measures.
* The standard records: industrial format, standardised, domestic, consolidated.
keep if indfmt == "INDL" & datafmt == "STD" & popsrc == "D" & consol == "C"
gen double repurchaser = cond(missing(prstkc, 0), ., prstkc > 0)
label variable repurchaser "Share repurchaser"
```

### SAS

```sas
/* Share repurchaser */
/* From Compustat Fundamentals Annual. Written by frds Measures. */
/* The standard records: industrial format, standardised, domestic, consolidated. */
data funda;
  set funda;
  where indfmt = "INDL" and datafmt = "STD" and popsrc = "D" and consol = "C";
run;
data funda;
  set funda;
  _a1 = prstkc;
  _b1 = 0;
  if missing(_a1) or missing(_b1) then _r1 = .; else _r1 = (_a1 > _b1);
  repurchaser = _r1;
  label repurchaser = "Share repurchaser";
  drop _:;
run;
```

### R

```r
# Share repurchaser
# From Compustat Fundamentals Annual. Written by frds Measures.
library(dplyr)
# The standard records: industrial format, standardised, domestic, consolidated.
df <- df |> filter(indfmt == "INDL", datafmt == "STD", popsrc == "D", consol == "C")

df <- df |>
  mutate(
    repurchaser = as.numeric(prstkc > 0)
  )
```

### Python

```python
# Share repurchaser
# From Compustat Fundamentals Annual. Written by frds Measures.
# The standard records: industrial format, standardised, domestic, consolidated.
df = df[(df["indfmt"] == "INDL") & (df["datafmt"] == "STD") & (df["popsrc"] == "D") & (df["consol"] == "C")].copy()

df["repurchaser"] = (df["prstkc"] - 0).pipe(lambda d: (d > 0).astype(float).where(d.notna()))
```

### SQL

```sql
-- Share repurchaser
-- From Compustat Fundamentals Annual. Written by frds Measures.
-- The standard records: industrial format, standardised, domestic, consolidated.
select *, cast("prstkc" > 0 as integer) as "repurchaser"
from funda
where "indfmt" = 'INDL' and "datafmt" = 'STD' and "popsrc" = 'D' and "consol" = 'C'
```
