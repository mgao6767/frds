---
id: advertising_intensity
name: Advertising intensity
area: Investment
table: compustat.funda
fields: [xad, sale]
aliases: [adv_sale, xad_sale, advertising]
summary: Advertising expense as a share of sales.
choices: [Definition]
range: { min: 0 }
---

## Definition

$$
\mathbf{advertising\_intensity} = \dfrac{\mathit{xad}}{\mathit{sale}}
$$

## Variants in the literature

| Source | Definition | Where |
|---|---|---|
| [common] | As defined above: $\mathbf{advertising\_intensity} = \frac{\mathit{xad}}{\mathit{sale}}$ | — |
| [common-zero] | Missing advertising as zero: $\mathbf{advertising\_intensity\_ze} = \frac{\left(\mathit{xad}\;\text{or}\;0\;\text{if missing}\right)}{\mathit{sale}}$ | — |
| [code:jkp] | The same formula: Sales fall back on revenue where missing. | GlobalFactors/accounting_chars.sas (adv_sale) |

## Notes

- Advertising is missing for most firms, which need not report it apart: the variant takes those as zero.

## Code

Follows: [common]

### Stata

```stata
* Advertising intensity
* From Compustat Fundamentals Annual. Written by frds Measures.
* The standard records: industrial format, standardised, domestic, consolidated.
keep if indfmt == "INDL" & datafmt == "STD" & popsrc == "D" & consol == "C"
gen double advertising_intensity = xad / sale
label variable advertising_intensity "Advertising intensity"
```

### SAS

```sas
/* Advertising intensity */
/* From Compustat Fundamentals Annual. Written by frds Measures. */
/* The standard records: industrial format, standardised, domestic, consolidated. */
data funda;
  set funda;
  where indfmt = "INDL" and datafmt = "STD" and popsrc = "D" and consol = "C";
run;
data funda;
  set funda;
  _d1 = sale;
  if _d1 then advertising_intensity = xad / _d1; else advertising_intensity = .;
  label advertising_intensity = "Advertising intensity";
  drop _:;
run;
```

### R

```r
# Advertising intensity
# From Compustat Fundamentals Annual. Written by frds Measures.
library(dplyr)
# The standard records: industrial format, standardised, domestic, consolidated.
df <- df |> filter(indfmt == "INDL", datafmt == "STD", popsrc == "D", consol == "C")

df <- df |>
  mutate(
    advertising_intensity = xad / na_if(sale, 0)
  )
```

### Python

```python
# Advertising intensity
# From Compustat Fundamentals Annual. Written by frds Measures.
# The standard records: industrial format, standardised, domestic, consolidated.
df = df[(df["indfmt"] == "INDL") & (df["datafmt"] == "STD") & (df["popsrc"] == "D") & (df["consol"] == "C")].copy()

df["advertising_intensity"] = df["xad"] / df["sale"].where(lambda s: s != 0)
```

### SQL

```sql
-- Advertising intensity
-- From Compustat Fundamentals Annual. Written by frds Measures.
-- The standard records: industrial format, standardised, domestic, consolidated.
select *, "xad" / nullif("sale", 0) as "advertising_intensity"
from funda
where "indfmt" = 'INDL' and "datafmt" = 'STD' and "popsrc" = 'D' and "consol" = 'C'
```
