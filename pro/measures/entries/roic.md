---
id: roic
name: Return on invested capital
area: Profitability
table: compustat.funda
fields: [ebit, nopi, ceq, lt, che]
aliases: [return_on_capital, roc]
summary: Earnings before interest and taxes, less non-operating income, over common equity plus liabilities less cash.
choices: [Definition]
---

## Definition

$$
\mathbf{roic} = \dfrac{\mathit{ebit} - \mathit{nopi}}{\mathit{ceq} + \mathit{lt} - \mathit{che}}
$$

## Variants in the literature

| Source | Definition | Where |
|---|---|---|
| [common] | As defined above: $\mathbf{roic} = \frac{\mathit{ebit} - \mathit{nopi}}{\mathit{ceq} + \mathit{lt} - \mathit{che}}$ | — |
| [code:openap] | The same formula: That code's data first takes as zero, where missing: non-operating income and cash. | Signals/LegacyStataCode/Placebos/roic.do |
| [code:jkp] | Differs: Net income plus interest, over book enterprise value. | GlobalFactors/accounting_chars.sas (fi_x, bev_x, fi_bev) |

## Notes

- The definition is taken from published code it is read against, which credits a working paper of Brown and Rowe (2007).

## Code

Follows: [common]

### Stata

```stata
* Return on invested capital
* From Compustat Fundamentals Annual. Written by frds Measures.
* The standard records: industrial format, standardised, domestic, consolidated.
keep if indfmt == "INDL" & datafmt == "STD" & popsrc == "D" & consol == "C"
gen double roic = (ebit - nopi) / (ceq + lt - che)
label variable roic "Return on invested capital"
```

### SAS

```sas
/* Return on invested capital */
/* From Compustat Fundamentals Annual. Written by frds Measures. */
/* The standard records: industrial format, standardised, domestic, consolidated. */
data funda;
  set funda;
  where indfmt = "INDL" and datafmt = "STD" and popsrc = "D" and consol = "C";
run;
data funda;
  set funda;
  _d1 = ceq + lt - che;
  if _d1 then roic = (ebit - nopi) / _d1; else roic = .;
  label roic = "Return on invested capital";
  drop _:;
run;
```

### R

```r
# Return on invested capital
# From Compustat Fundamentals Annual. Written by frds Measures.
library(dplyr)
# The standard records: industrial format, standardised, domestic, consolidated.
df <- df |> filter(indfmt == "INDL", datafmt == "STD", popsrc == "D", consol == "C")

df <- df |>
  mutate(
    roic = (ebit - nopi) / na_if(ceq + lt - che, 0)
  )
```

### Python

```python
# Return on invested capital
# From Compustat Fundamentals Annual. Written by frds Measures.
# The standard records: industrial format, standardised, domestic, consolidated.
df = df[(df["indfmt"] == "INDL") & (df["datafmt"] == "STD") & (df["popsrc"] == "D") & (df["consol"] == "C")].copy()

df["roic"] = (df["ebit"] - df["nopi"]) / (df["ceq"] + df["lt"] - df["che"]).where(lambda s: s != 0)
```

### SQL

```sql
-- Return on invested capital
-- From Compustat Fundamentals Annual. Written by frds Measures.
-- The standard records: industrial format, standardised, domestic, consolidated.
select *, ("ebit" - "nopi") / nullif("ceq" + "lt" - "che", 0) as "roic"
from funda
where "indfmt" = 'INDL' and "datafmt" = 'STD' and "popsrc" = 'D' and "consol" = 'C'
```
