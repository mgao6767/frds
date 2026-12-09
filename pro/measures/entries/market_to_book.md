---
id: market_to_book
name: Market to book
area: Valuation
table: compustat.funda
fields: [prcc_f, csho, ceq]
aliases: [mtb, mb, m2b, mktbk, market_to_book, pb]
summary: The market value of common equity over its book value.
choices: [Definition]
---

## Definition

$$
\mathbf{market\_to\_book} = \dfrac{\mathit{prcc\_f} \times \mathit{csho}}{\mathit{ceq}}
$$

## Variants in the literature

| Source | Definition | Where |
|---|---|---|
| [common] | As defined above: $\mathbf{market\_to\_book} = \frac{\mathit{prcc\_f} \times \mathit{csho}}{\mathit{ceq}}$ | — |

## Notes

- Negative when book equity is negative: most papers drop such firms.
- This is the ratio for equity. The ratio for assets is Tobin's Q.
- The definition is taken from frds Python package (framework branch), docs/measures/market_to_book.md.

## Code

Follows: [common]

### Stata

```stata
* Market to book
* From Compustat Fundamentals Annual. Written by frds Measures.
* The standard records: industrial format, standardised, domestic, consolidated.
keep if indfmt == "INDL" & datafmt == "STD" & popsrc == "D" & consol == "C"
gen double market_to_book = prcc_f * csho / ceq
label variable market_to_book "Market to book"
```

### SAS

```sas
/* Market to book */
/* From Compustat Fundamentals Annual. Written by frds Measures. */
/* The standard records: industrial format, standardised, domestic, consolidated. */
data funda;
  set funda;
  where indfmt = "INDL" and datafmt = "STD" and popsrc = "D" and consol = "C";
run;
data funda;
  set funda;
  _d1 = ceq;
  if _d1 then market_to_book = prcc_f * csho / _d1; else market_to_book = .;
  label market_to_book = "Market to book";
  drop _:;
run;
```

### R

```r
# Market to book
# From Compustat Fundamentals Annual. Written by frds Measures.
library(dplyr)
# The standard records: industrial format, standardised, domestic, consolidated.
df <- df |> filter(indfmt == "INDL", datafmt == "STD", popsrc == "D", consol == "C")

df <- df |>
  mutate(
    market_to_book = prcc_f * csho / na_if(ceq, 0)
  )
```

### Python

```python
# Market to book
# From Compustat Fundamentals Annual. Written by frds Measures.
# The standard records: industrial format, standardised, domestic, consolidated.
df = df[(df["indfmt"] == "INDL") & (df["datafmt"] == "STD") & (df["popsrc"] == "D") & (df["consol"] == "C")].copy()

df["market_to_book"] = df["prcc_f"] * df["csho"] / df["ceq"].where(lambda s: s != 0)
```

### SQL

```sql
-- Market to book
-- From Compustat Fundamentals Annual. Written by frds Measures.
-- The standard records: industrial format, standardised, domestic, consolidated.
select *, "prcc_f" * "csho" / nullif("ceq", 0) as "market_to_book"
from funda
where "indfmt" = 'INDL' and "datafmt" = 'STD' and "popsrc" = 'D' and "consol" = 'C'
```
