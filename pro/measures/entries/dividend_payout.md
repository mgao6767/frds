---
id: dividend_payout
name: Dividend payout ratio
area: Payout
table: compustat.funda
fields: [dvt, ni]
aliases: [payout, div_ni, payout_ratio, dpr]
summary: Dividends as a share of net income.
choices: [Definition]
---

## Definition

$$
\mathbf{dividend\_payout} = \dfrac{\mathit{dvt}}{\mathit{ni}}
$$

## Variants in the literature

| Source | Definition | Where |
|---|---|---|
| [common] | As defined above: $\mathbf{dividend\_payout} = \frac{\mathit{dvt}}{\mathit{ni}}$ | — |
| [common-positive] | Where income is positive: $\mathbf{dividend\_payout\_positive} = \left(\frac{\mathit{dvt}}{\mathit{ni}}\;\text{where}\;\mathit{ni} > 0\right)$ | — |
| [code:jkp] | The same formula: Only where net income is positive: the variant here. Dividends fall back on cash dividends paid where missing. | GlobalFactors/accounting_chars.sas (div_x, div_ni) |

## Notes

- Has no meaning where income is zero or negative: papers keep firms with positive income, as the code read against does.
- Dividends are all dividends declared, on common and preferred stock.

## Code

Follows: [common]

### Stata

```stata
* Dividend payout ratio
* From Compustat Fundamentals Annual. Written by frds Measures.
* The standard records: industrial format, standardised, domestic, consolidated.
keep if indfmt == "INDL" & datafmt == "STD" & popsrc == "D" & consol == "C"
gen double dividend_payout = dvt / ni
label variable dividend_payout "Dividend payout ratio"
```

### SAS

```sas
/* Dividend payout ratio */
/* From Compustat Fundamentals Annual. Written by frds Measures. */
/* The standard records: industrial format, standardised, domestic, consolidated. */
data funda;
  set funda;
  where indfmt = "INDL" and datafmt = "STD" and popsrc = "D" and consol = "C";
run;
data funda;
  set funda;
  _d1 = ni;
  if _d1 then dividend_payout = dvt / _d1; else dividend_payout = .;
  label dividend_payout = "Dividend payout ratio";
  drop _:;
run;
```

### R

```r
# Dividend payout ratio
# From Compustat Fundamentals Annual. Written by frds Measures.
library(dplyr)
# The standard records: industrial format, standardised, domestic, consolidated.
df <- df |> filter(indfmt == "INDL", datafmt == "STD", popsrc == "D", consol == "C")

df <- df |>
  mutate(
    dividend_payout = dvt / na_if(ni, 0)
  )
```

### Python

```python
# Dividend payout ratio
# From Compustat Fundamentals Annual. Written by frds Measures.
# The standard records: industrial format, standardised, domestic, consolidated.
df = df[(df["indfmt"] == "INDL") & (df["datafmt"] == "STD") & (df["popsrc"] == "D") & (df["consol"] == "C")].copy()

df["dividend_payout"] = df["dvt"] / df["ni"].where(lambda s: s != 0)
```

### SQL

```sql
-- Dividend payout ratio
-- From Compustat Fundamentals Annual. Written by frds Measures.
-- The standard records: industrial format, standardised, domestic, consolidated.
select *, "dvt" / nullif("ni", 0) as "dividend_payout"
from funda
where "indfmt" = 'INDL' and "datafmt" = 'STD' and "popsrc" = 'D' and "consol" = 'C'
```
