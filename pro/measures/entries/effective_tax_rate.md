---
id: effective_tax_rate
name: Effective tax rate
area: Taxes
table: compustat.funda
fields: [txt, pi]
aliases: [etr, tax_pi, gaap_etr]
summary: Income taxes as a share of pretax income.
choices: [Definition]
---

## Definition

$$
\mathbf{effective\_tax\_rate} = \dfrac{\mathit{txt}}{\mathit{pi}}
$$

## Variants in the literature

| Source | Definition | Where |
|---|---|---|
| [common] | As defined above: $\mathbf{effective\_tax\_rate} = \frac{\mathit{txt}}{\mathit{pi}}$ | — |
| [common-positive] | Where pretax income is positive: $\mathbf{effective\_tax\_rate\_posit} = \left(\frac{\mathit{txt}}{\mathit{pi}}\;\text{where}\;\mathit{pi} > 0\right)$ | — |
| [code:jkp] | The same formula: Only where pretax income is positive: the variant here. Pretax income falls back on its parts where missing. | GlobalFactors/accounting_chars.sas (pi_x, tax_pi) |

## Notes

- Has no meaning where pretax income is zero or negative: papers keep firms with positive pretax income, as the code read against does, and often bound the rate between 0 and 1.
- The tax expense in the accounts. Cash taxes paid (txpd) over pretax income is the cash rate.

## Code

Follows: [common]

### Stata

```stata
* Effective tax rate
* From Compustat Fundamentals Annual. Written by frds Measures.
* The standard records: industrial format, standardised, domestic, consolidated.
keep if indfmt == "INDL" & datafmt == "STD" & popsrc == "D" & consol == "C"
gen double effective_tax_rate = txt / pi
label variable effective_tax_rate "Effective tax rate"
```

### SAS

```sas
/* Effective tax rate */
/* From Compustat Fundamentals Annual. Written by frds Measures. */
/* The standard records: industrial format, standardised, domestic, consolidated. */
data funda;
  set funda;
  where indfmt = "INDL" and datafmt = "STD" and popsrc = "D" and consol = "C";
run;
data funda;
  set funda;
  _d1 = pi;
  if _d1 then effective_tax_rate = txt / _d1; else effective_tax_rate = .;
  label effective_tax_rate = "Effective tax rate";
  drop _:;
run;
```

### R

```r
# Effective tax rate
# From Compustat Fundamentals Annual. Written by frds Measures.
library(dplyr)
# The standard records: industrial format, standardised, domestic, consolidated.
df <- df |> filter(indfmt == "INDL", datafmt == "STD", popsrc == "D", consol == "C")

df <- df |>
  mutate(
    effective_tax_rate = txt / na_if(pi, 0)
  )
```

### Python

```python
# Effective tax rate
# From Compustat Fundamentals Annual. Written by frds Measures.
# The standard records: industrial format, standardised, domestic, consolidated.
df = df[(df["indfmt"] == "INDL") & (df["datafmt"] == "STD") & (df["popsrc"] == "D") & (df["consol"] == "C")].copy()

df["effective_tax_rate"] = df["txt"] / df["pi"].where(lambda s: s != 0)
```

### SQL

```sql
-- Effective tax rate
-- From Compustat Fundamentals Annual. Written by frds Measures.
-- The standard records: industrial format, standardised, domestic, consolidated.
select *, "txt" / nullif("pi", 0) as "effective_tax_rate"
from funda
where "indfmt" = 'INDL' and "datafmt" = 'STD' and "popsrc" = 'D' and "consol" = 'C'
```
