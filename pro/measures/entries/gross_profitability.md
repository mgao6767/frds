---
id: gross_profitability
name: Gross profitability
area: Profitability
table: compustat.funda
fields: [revt, cogs, at]
aliases: [gp, gpa, gp_at, gprof, gross_profit]
summary: Revenue less the cost of goods sold, as a share of total assets.
choices: [Definition]
---

## Definition

$$
\mathbf{gross\_profitability} = \dfrac{\mathit{revt} - \mathit{cogs}}{\mathit{at}}
$$

## Variants in the literature

| Source | Definition | Where |
|---|---|---|
| [common] | As defined above: $\mathbf{gross\_profitability} = \frac{\mathit{revt} - \mathit{cogs}}{\mathit{at}}$ | — |
| [code:openap] | The same formula: Drops financial firms (SIC 6000 to 6999). | Signals/LegacyStataCode/Predictors/GP.do |
| [code:jkp] | The same formula: Takes Compustat's gross profit item first, and sales less cost of goods sold where it is missing. | GlobalFactors/accounting_chars.sas (gp_x, gp_at) |

## Code

Follows: [common]

### Stata

```stata
* Gross profitability
* From Compustat Fundamentals Annual. Written by frds Measures.
* The standard records: industrial format, standardised, domestic, consolidated.
keep if indfmt == "INDL" & datafmt == "STD" & popsrc == "D" & consol == "C"
gen double gross_profitability = (revt - cogs) / at
label variable gross_profitability "Gross profitability"
```

### SAS

```sas
/* Gross profitability */
/* From Compustat Fundamentals Annual. Written by frds Measures. */
/* The standard records: industrial format, standardised, domestic, consolidated. */
data funda;
  set funda;
  where indfmt = "INDL" and datafmt = "STD" and popsrc = "D" and consol = "C";
run;
data funda;
  set funda;
  _d1 = at;
  if _d1 then gross_profitability = (revt - cogs) / _d1; else gross_profitability = .;
  label gross_profitability = "Gross profitability";
  drop _:;
run;
```

### R

```r
# Gross profitability
# From Compustat Fundamentals Annual. Written by frds Measures.
library(dplyr)
# The standard records: industrial format, standardised, domestic, consolidated.
df <- df |> filter(indfmt == "INDL", datafmt == "STD", popsrc == "D", consol == "C")

df <- df |>
  mutate(
    gross_profitability = (revt - cogs) / na_if(at, 0)
  )
```

### Python

```python
# Gross profitability
# From Compustat Fundamentals Annual. Written by frds Measures.
# The standard records: industrial format, standardised, domestic, consolidated.
df = df[(df["indfmt"] == "INDL") & (df["datafmt"] == "STD") & (df["popsrc"] == "D") & (df["consol"] == "C")].copy()

df["gross_profitability"] = (df["revt"] - df["cogs"]) / df["at"].where(lambda s: s != 0)
```

### SQL

```sql
-- Gross profitability
-- From Compustat Fundamentals Annual. Written by frds Measures.
-- The standard records: industrial format, standardised, domestic, consolidated.
select *, ("revt" - "cogs") / nullif("at", 0) as "gross_profitability"
from funda
where "indfmt" = 'INDL' and "datafmt" = 'STD' and "popsrc" = 'D' and "consol" = 'C'
```

## References

- [novymarx2013] Novy-Marx (2013). The other side of value: The gross profitability premium. *Journal of Financial Economics*. doi:10.1016/j.jfineco.2013.01.003
