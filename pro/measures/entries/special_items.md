---
id: special_items
name: Special items
area: Earnings quality
table: compustat.funda
fields: [spi, at]
aliases: [spi_at, nonrecurring]
summary: "Special items as a share of total assets: the unusual or non-recurring gains and losses in income."
choices: [Definition]
---

## Definition

$$
\mathbf{special\_items} = \dfrac{\mathit{spi}}{\mathit{at}}
$$

## Variants in the literature

| Source | Definition | Where |
|---|---|---|
| [common] | As defined above: $\mathbf{special\_items} = \frac{\mathit{spi}}{\mathit{at}}$ | — |
| [code:jkp] | The same formula: Assets fall back on a sum of their parts where missing. | GlobalFactors/accounting_chars.sas (spi_at) |

## Notes

- Negative for a loss, as most are: restructuring charges, write-downs, impairments.

## Code

Follows: [common]

### Stata

```stata
* Special items
* From Compustat Fundamentals Annual. Written by frds Measures.
* The standard records: industrial format, standardised, domestic, consolidated.
keep if indfmt == "INDL" & datafmt == "STD" & popsrc == "D" & consol == "C"
gen double special_items = spi / at
label variable special_items "Special items"
```

### SAS

```sas
/* Special items */
/* From Compustat Fundamentals Annual. Written by frds Measures. */
/* The standard records: industrial format, standardised, domestic, consolidated. */
data funda;
  set funda;
  where indfmt = "INDL" and datafmt = "STD" and popsrc = "D" and consol = "C";
run;
data funda;
  set funda;
  _d1 = at;
  if _d1 then special_items = spi / _d1; else special_items = .;
  label special_items = "Special items";
  drop _:;
run;
```

### R

```r
# Special items
# From Compustat Fundamentals Annual. Written by frds Measures.
library(dplyr)
# The standard records: industrial format, standardised, domestic, consolidated.
df <- df |> filter(indfmt == "INDL", datafmt == "STD", popsrc == "D", consol == "C")

df <- df |>
  mutate(
    special_items = spi / na_if(at, 0)
  )
```

### Python

```python
# Special items
# From Compustat Fundamentals Annual. Written by frds Measures.
# The standard records: industrial format, standardised, domestic, consolidated.
df = df[(df["indfmt"] == "INDL") & (df["datafmt"] == "STD") & (df["popsrc"] == "D") & (df["consol"] == "C")].copy()

df["special_items"] = df["spi"] / df["at"].where(lambda s: s != 0)
```

### SQL

```sql
-- Special items
-- From Compustat Fundamentals Annual. Written by frds Measures.
-- The standard records: industrial format, standardised, domestic, consolidated.
select *, "spi" / nullif("at", 0) as "special_items"
from funda
where "indfmt" = 'INDL' and "datafmt" = 'STD' and "popsrc" = 'D' and "consol" = 'C'
```
