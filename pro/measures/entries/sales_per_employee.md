---
id: sales_per_employee
name: Sales per employee
area: Efficiency
table: compustat.funda
fields: [sale, emp]
aliases: [sale_emp, labor_productivity]
summary: Sales over the number of employees, in thousands of dollars a head.
choices: [Definition]
range: { min: 0 }
---

## Definition

$$
\mathbf{sales\_per\_employee} = \dfrac{\mathit{sale}}{\mathit{emp}}
$$

## Variants in the literature

| Source | Definition | Where |
|---|---|---|
| [common] | As defined above: $\mathbf{sales\_per\_employee} = \frac{\mathit{sale}}{\mathit{emp}}$ | — |
| [code:jkp] | The same formula: Sales fall back on revenue where missing. | GlobalFactors/accounting_chars.sas (sale_emp) |
| [code:openap] | Differs: The year's growth in this ratio. | Signals/LegacyStataCode/Placebos/LaborforceEfficiency.do |

## Notes

- Sales are in millions and employees in thousands, so the ratio is in thousands of dollars.

## Code

Follows: [common]

### Stata

```stata
* Sales per employee
* From Compustat Fundamentals Annual. Written by frds Measures.
* The standard records: industrial format, standardised, domestic, consolidated.
keep if indfmt == "INDL" & datafmt == "STD" & popsrc == "D" & consol == "C"
gen double sales_per_employee = sale / emp
label variable sales_per_employee "Sales per employee"
```

### SAS

```sas
/* Sales per employee */
/* From Compustat Fundamentals Annual. Written by frds Measures. */
/* The standard records: industrial format, standardised, domestic, consolidated. */
data funda;
  set funda;
  where indfmt = "INDL" and datafmt = "STD" and popsrc = "D" and consol = "C";
run;
data funda;
  set funda;
  _d1 = emp;
  if _d1 then sales_per_employee = sale / _d1; else sales_per_employee = .;
  label sales_per_employee = "Sales per employee";
  drop _:;
run;
```

### R

```r
# Sales per employee
# From Compustat Fundamentals Annual. Written by frds Measures.
library(dplyr)
# The standard records: industrial format, standardised, domestic, consolidated.
df <- df |> filter(indfmt == "INDL", datafmt == "STD", popsrc == "D", consol == "C")

df <- df |>
  mutate(
    sales_per_employee = sale / na_if(emp, 0)
  )
```

### Python

```python
# Sales per employee
# From Compustat Fundamentals Annual. Written by frds Measures.
# The standard records: industrial format, standardised, domestic, consolidated.
df = df[(df["indfmt"] == "INDL") & (df["datafmt"] == "STD") & (df["popsrc"] == "D") & (df["consol"] == "C")].copy()

df["sales_per_employee"] = df["sale"] / df["emp"].where(lambda s: s != 0)
```

### SQL

```sql
-- Sales per employee
-- From Compustat Fundamentals Annual. Written by frds Measures.
-- The standard records: industrial format, standardised, domestic, consolidated.
select *, "sale" / nullif("emp", 0) as "sales_per_employee"
from funda
where "indfmt" = 'INDL' and "datafmt" = 'STD' and "popsrc" = 'D' and "consol" = 'C'
```
