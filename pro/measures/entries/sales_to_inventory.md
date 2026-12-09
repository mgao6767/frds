---
id: sales_to_inventory
name: Sales to inventory
area: Efficiency
table: compustat.funda
fields: [sale, invt]
aliases: [saleinv, inv_turn_sale]
summary: Sales over inventory.
choices: [Definition]
range: { min: 0 }
---

## Definition

$$
\mathbf{sales\_to\_inventory} = \dfrac{\mathit{sale}}{\mathit{invt}}
$$

## Variants in the literature

| Source | Definition | Where |
|---|---|---|
| [common] | As defined above: $\mathbf{sales\_to\_inventory} = \frac{\mathit{sale}}{\mathit{invt}}$ | — |
| [code:openap] | The same formula: That code's data first takes as zero, where missing: inventory. | Signals/LegacyStataCode/Placebos/saleinv.do |

## Notes

- Missing for firms with no inventory. Inventory turnover in accounting texts is cost of goods sold over average inventory, which is another measure.

## Code

Follows: [common]

### Stata

```stata
* Sales to inventory
* From Compustat Fundamentals Annual. Written by frds Measures.
* The standard records: industrial format, standardised, domestic, consolidated.
keep if indfmt == "INDL" & datafmt == "STD" & popsrc == "D" & consol == "C"
gen double sales_to_inventory = sale / invt
label variable sales_to_inventory "Sales to inventory"
```

### SAS

```sas
/* Sales to inventory */
/* From Compustat Fundamentals Annual. Written by frds Measures. */
/* The standard records: industrial format, standardised, domestic, consolidated. */
data funda;
  set funda;
  where indfmt = "INDL" and datafmt = "STD" and popsrc = "D" and consol = "C";
run;
data funda;
  set funda;
  _d1 = invt;
  if _d1 then sales_to_inventory = sale / _d1; else sales_to_inventory = .;
  label sales_to_inventory = "Sales to inventory";
  drop _:;
run;
```

### R

```r
# Sales to inventory
# From Compustat Fundamentals Annual. Written by frds Measures.
library(dplyr)
# The standard records: industrial format, standardised, domestic, consolidated.
df <- df |> filter(indfmt == "INDL", datafmt == "STD", popsrc == "D", consol == "C")

df <- df |>
  mutate(
    sales_to_inventory = sale / na_if(invt, 0)
  )
```

### Python

```python
# Sales to inventory
# From Compustat Fundamentals Annual. Written by frds Measures.
# The standard records: industrial format, standardised, domestic, consolidated.
df = df[(df["indfmt"] == "INDL") & (df["datafmt"] == "STD") & (df["popsrc"] == "D") & (df["consol"] == "C")].copy()

df["sales_to_inventory"] = df["sale"] / df["invt"].where(lambda s: s != 0)
```

### SQL

```sql
-- Sales to inventory
-- From Compustat Fundamentals Annual. Written by frds Measures.
-- The standard records: industrial format, standardised, domestic, consolidated.
select *, "sale" / nullif("invt", 0) as "sales_to_inventory"
from funda
where "indfmt" = 'INDL' and "datafmt" = 'STD' and "popsrc" = 'D' and "consol" = 'C'
```

## References

- [ou1989] Ou and Penman (1989). Financial statement analysis and the prediction of stock returns. *Journal of Accounting and Economics*. doi:10.1016/0165-4101(89)90017-7
