---
id: operating_leverage
name: Operating leverage
area: Profitability
table: compustat.funda
fields: [cogs, xsga, at]
aliases: [opleverage, opex_at, ol]
summary: Operating costs, cost of goods sold plus selling and administrative expenses, as a share of total assets.
choices: [Definition]
range: { min: 0 }
---

## Definition

$$
\mathbf{operating\_leverage} = \dfrac{\mathit{cogs} + \left(\mathit{xsga}\;\text{or}\;0\;\text{if missing}\right)}{\mathit{at}}
$$

## Variants in the literature

| Source | Definition | Where |
|---|---|---|
| [common] | As defined above: $\mathbf{operating\_leverage} = \frac{\mathit{cogs} + \left(\mathit{xsga}\;\text{or}\;0\;\text{if missing}\right)}{\mathit{at}}$ | — |
| [code:openap] | The same | Signals/LegacyStataCode/Predictors/OPLeverage.do |
| [code:jkp] | Differs: Compustat's operating expenses (xopr) first, and the sum of the two costs where that is missing. | GlobalFactors/accounting_chars.sas (opex_x, opex_at) |

## Notes

- Missing selling and administrative expenses are taken as zero.

## Code

Follows: [common]

### Stata

```stata
* Operating leverage
* From Compustat Fundamentals Annual. Written by frds Measures.
* The standard records: industrial format, standardised, domestic, consolidated.
keep if indfmt == "INDL" & datafmt == "STD" & popsrc == "D" & consol == "C"
gen double operating_leverage = (cogs + cond(missing(xsga), 0, xsga)) / at
label variable operating_leverage "Operating leverage"
```

### SAS

```sas
/* Operating leverage */
/* From Compustat Fundamentals Annual. Written by frds Measures. */
/* The standard records: industrial format, standardised, domestic, consolidated. */
data funda;
  set funda;
  where indfmt = "INDL" and datafmt = "STD" and popsrc = "D" and consol = "C";
run;
data funda;
  set funda;
  _d1 = at;
  if _d1 then operating_leverage = (cogs + coalesce(xsga, 0)) / _d1; else operating_leverage = .;
  label operating_leverage = "Operating leverage";
  drop _:;
run;
```

### R

```r
# Operating leverage
# From Compustat Fundamentals Annual. Written by frds Measures.
library(dplyr)
# The standard records: industrial format, standardised, domestic, consolidated.
df <- df |> filter(indfmt == "INDL", datafmt == "STD", popsrc == "D", consol == "C")

df <- df |>
  mutate(
    operating_leverage = (cogs + coalesce(xsga, 0)) / na_if(at, 0)
  )
```

### Python

```python
# Operating leverage
# From Compustat Fundamentals Annual. Written by frds Measures.
# The standard records: industrial format, standardised, domestic, consolidated.
df = df[(df["indfmt"] == "INDL") & (df["datafmt"] == "STD") & (df["popsrc"] == "D") & (df["consol"] == "C")].copy()

df["operating_leverage"] = (df["cogs"] + df["xsga"].fillna(0)) / df["at"].where(lambda s: s != 0)
```

### SQL

```sql
-- Operating leverage
-- From Compustat Fundamentals Annual. Written by frds Measures.
-- The standard records: industrial format, standardised, domestic, consolidated.
select *, ("cogs" + coalesce("xsga", 0)) / nullif("at", 0) as "operating_leverage"
from funda
where "indfmt" = 'INDL' and "datafmt" = 'STD' and "popsrc" = 'D' and "consol" = 'C'
```

## References

- [novymarx2011] Novy-Marx (2011). Operating Leverage. *Review of Finance*. doi:10.1093/rof/rfq019
