---
id: current_ratio
name: Current ratio
area: Liquidity
table: compustat.funda
fields: [act, lct]
aliases: [cr, curr_ratio, current_ratio, act_lct]
summary: Current assets over current liabilities.
choices: [Definition]
range: { min: 0 }
---

## Definition

$$
\mathbf{current\_ratio} = \dfrac{\mathit{act}}{\mathit{lct}}
$$

## Variants in the literature

| Source | Definition | Where |
|---|---|---|
| [common] | As defined above: $\mathbf{current\_ratio} = \frac{\mathit{act}}{\mathit{lct}}$ | — |
| [code:openap] | The same formula: Where current assets are missing takes cash, receivables and inventory, and where current liabilities are missing takes accounts payable. | Signals/LegacyStataCode/Placebos/ZZ1_currat_pchcurrat.do |
| [code:jkp] | The same formula: Falls back on sums of parts where the totals are missing; only where current liabilities are positive. | GlobalFactors/accounting_chars.sas (ca_cl) |

## Notes

- Banks and insurers do not split their balance sheets into current and other, so it is missing for them.

## Code

Follows: [common]

### Stata

```stata
* Current ratio
* From Compustat Fundamentals Annual. Written by frds Measures.
* The standard records: industrial format, standardised, domestic, consolidated.
keep if indfmt == "INDL" & datafmt == "STD" & popsrc == "D" & consol == "C"
gen double current_ratio = act / lct
label variable current_ratio "Current ratio"
```

### SAS

```sas
/* Current ratio */
/* From Compustat Fundamentals Annual. Written by frds Measures. */
/* The standard records: industrial format, standardised, domestic, consolidated. */
data funda;
  set funda;
  where indfmt = "INDL" and datafmt = "STD" and popsrc = "D" and consol = "C";
run;
data funda;
  set funda;
  _d1 = lct;
  if _d1 then current_ratio = act / _d1; else current_ratio = .;
  label current_ratio = "Current ratio";
  drop _:;
run;
```

### R

```r
# Current ratio
# From Compustat Fundamentals Annual. Written by frds Measures.
library(dplyr)
# The standard records: industrial format, standardised, domestic, consolidated.
df <- df |> filter(indfmt == "INDL", datafmt == "STD", popsrc == "D", consol == "C")

df <- df |>
  mutate(
    current_ratio = act / na_if(lct, 0)
  )
```

### Python

```python
# Current ratio
# From Compustat Fundamentals Annual. Written by frds Measures.
# The standard records: industrial format, standardised, domestic, consolidated.
df = df[(df["indfmt"] == "INDL") & (df["datafmt"] == "STD") & (df["popsrc"] == "D") & (df["consol"] == "C")].copy()

df["current_ratio"] = df["act"] / df["lct"].where(lambda s: s != 0)
```

### SQL

```sql
-- Current ratio
-- From Compustat Fundamentals Annual. Written by frds Measures.
-- The standard records: industrial format, standardised, domestic, consolidated.
select *, "act" / nullif("lct", 0) as "current_ratio"
from funda
where "indfmt" = 'INDL' and "datafmt" = 'STD' and "popsrc" = 'D' and "consol" = 'C'
```
