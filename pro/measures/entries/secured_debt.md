---
id: secured_debt
name: Secured debt share
area: Capital structure
table: compustat.funda
fields: [dm, dltt, dlc]
aliases: [secured, secured_share]
summary: Mortgages and other secured debt, as a share of all debt.
choices: [Definition]
range: { min: 0 }
---

## Definition

$$
\mathbf{secured\_debt} = \dfrac{\mathit{dm}}{\mathit{dltt} + \mathit{dlc}}
$$

## Variants in the literature

| Source | Definition | Where |
|---|---|---|
| [common] | As defined above: $\mathbf{secured\_debt} = \frac{\mathit{dm}}{\mathit{dltt} + \mathit{dlc}}$ | — |
| [code:openap] | The same formula: Sets the measure to zero where long-term debt is missing or zero, or current debt is missing. That code's data first takes missing secured debt as zero. | Signals/LegacyStataCode/Placebos/secured.do |

## Notes

- The definition is taken from published code it is read against, which credits Valta (2016, Journal of Financial and Quantitative Analysis).

## Code

Follows: [common]

### Stata

```stata
* Secured debt share
* From Compustat Fundamentals Annual. Written by frds Measures.
* The standard records: industrial format, standardised, domestic, consolidated.
keep if indfmt == "INDL" & datafmt == "STD" & popsrc == "D" & consol == "C"
gen double secured_debt = dm / (dltt + dlc)
label variable secured_debt "Secured debt share"
```

### SAS

```sas
/* Secured debt share */
/* From Compustat Fundamentals Annual. Written by frds Measures. */
/* The standard records: industrial format, standardised, domestic, consolidated. */
data funda;
  set funda;
  where indfmt = "INDL" and datafmt = "STD" and popsrc = "D" and consol = "C";
run;
data funda;
  set funda;
  _d1 = dltt + dlc;
  if _d1 then secured_debt = dm / _d1; else secured_debt = .;
  label secured_debt = "Secured debt share";
  drop _:;
run;
```

### R

```r
# Secured debt share
# From Compustat Fundamentals Annual. Written by frds Measures.
library(dplyr)
# The standard records: industrial format, standardised, domestic, consolidated.
df <- df |> filter(indfmt == "INDL", datafmt == "STD", popsrc == "D", consol == "C")

df <- df |>
  mutate(
    secured_debt = dm / na_if(dltt + dlc, 0)
  )
```

### Python

```python
# Secured debt share
# From Compustat Fundamentals Annual. Written by frds Measures.
# The standard records: industrial format, standardised, domestic, consolidated.
df = df[(df["indfmt"] == "INDL") & (df["datafmt"] == "STD") & (df["popsrc"] == "D") & (df["consol"] == "C")].copy()

df["secured_debt"] = df["dm"] / (df["dltt"] + df["dlc"]).where(lambda s: s != 0)
```

### SQL

```sql
-- Secured debt share
-- From Compustat Fundamentals Annual. Written by frds Measures.
-- The standard records: industrial format, standardised, domestic, consolidated.
select *, "dm" / nullif("dltt" + "dlc", 0) as "secured_debt"
from funda
where "indfmt" = 'INDL' and "datafmt" = 'STD' and "popsrc" = 'D' and "consol" = 'C'
```
