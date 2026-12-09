---
id: sales_to_receivables
name: Sales to receivables
area: Efficiency
table: compustat.funda
fields: [sale, rect]
aliases: [salerec, rec_turn]
summary: Sales over receivables.
choices: [Definition]
range: { min: 0 }
---

## Definition

$$
\mathbf{sales\_to\_receivables} = \dfrac{\mathit{sale}}{\mathit{rect}}
$$

## Variants in the literature

| Source | Definition | Where |
|---|---|---|
| [common] | As defined above: $\mathbf{sales\_to\_receivables} = \frac{\mathit{sale}}{\mathit{rect}}$ | — |
| [code:openap] | The same formula: That code's data first takes as zero, where missing: receivables. | Signals/LegacyStataCode/Placebos/salerec.do |
| [code:jkp] | Differs: Over the average of the two years' receivables. | GlobalFactors/accounting_chars.sas (rec_turnover) |

## Code

Follows: [common]

### Stata

```stata
* Sales to receivables
* From Compustat Fundamentals Annual. Written by frds Measures.
* The standard records: industrial format, standardised, domestic, consolidated.
keep if indfmt == "INDL" & datafmt == "STD" & popsrc == "D" & consol == "C"
gen double sales_to_receivables = sale / rect
label variable sales_to_receivables "Sales to receivables"
```

### SAS

```sas
/* Sales to receivables */
/* From Compustat Fundamentals Annual. Written by frds Measures. */
/* The standard records: industrial format, standardised, domestic, consolidated. */
data funda;
  set funda;
  where indfmt = "INDL" and datafmt = "STD" and popsrc = "D" and consol = "C";
run;
data funda;
  set funda;
  _d1 = rect;
  if _d1 then sales_to_receivables = sale / _d1; else sales_to_receivables = .;
  label sales_to_receivables = "Sales to receivables";
  drop _:;
run;
```

### R

```r
# Sales to receivables
# From Compustat Fundamentals Annual. Written by frds Measures.
library(dplyr)
# The standard records: industrial format, standardised, domestic, consolidated.
df <- df |> filter(indfmt == "INDL", datafmt == "STD", popsrc == "D", consol == "C")

df <- df |>
  mutate(
    sales_to_receivables = sale / na_if(rect, 0)
  )
```

### Python

```python
# Sales to receivables
# From Compustat Fundamentals Annual. Written by frds Measures.
# The standard records: industrial format, standardised, domestic, consolidated.
df = df[(df["indfmt"] == "INDL") & (df["datafmt"] == "STD") & (df["popsrc"] == "D") & (df["consol"] == "C")].copy()

df["sales_to_receivables"] = df["sale"] / df["rect"].where(lambda s: s != 0)
```

### SQL

```sql
-- Sales to receivables
-- From Compustat Fundamentals Annual. Written by frds Measures.
-- The standard records: industrial format, standardised, domestic, consolidated.
select *, "sale" / nullif("rect", 0) as "sales_to_receivables"
from funda
where "indfmt" = 'INDL' and "datafmt" = 'STD' and "popsrc" = 'D' and "consol" = 'C'
```

## References

- [ou1989] Ou and Penman (1989). Financial statement analysis and the prediction of stock returns. *Journal of Accounting and Economics*. doi:10.1016/0165-4101(89)90017-7
