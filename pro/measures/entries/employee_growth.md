---
id: employee_growth
name: Employee growth
area: Growth
table: compustat.funda
fields: [emp, gvkey, fyear]
aliases: [hire, emp_gr1, hiring_rate, hn]
summary: "The year's change in the number of employees, over the average of the two years: the hiring rate."
choices: [Definition]
range: { min: -2, max: 2 }
---

## Definition

$$
\mathbf{employee\_growth} = \dfrac{\mathit{emp} - \mathit{emp}_{t-1}}{\dfrac{\mathit{emp} + \mathit{emp}_{t-1}}{2}}
$$

## Variants in the literature

| Source | Definition | Where |
|---|---|---|
| [common] | As defined above: $\mathbf{employee\_growth} = \frac{\mathit{emp} - \mathit{emp}_{t-1}}{\frac{\mathit{emp} + \mathit{emp}_{t-1}}{2}}$ | — |
| [code:openap] | The same formula: Sets the measure to zero where either year's employees are missing, and to missing before 1965. | Signals/LegacyStataCode/Predictors/hire.do |
| [code:jkp] | The same formula: Sets the measure to missing where it is exactly zero. | GlobalFactors/accounting_chars.sas (emp_gr1) |

## Notes

- Missing when either year's employees are missing. The published codes differ here: one takes it as zero then, the other takes a growth of exactly zero as missing.

## Code

Follows: [common]

### Stata

```stata
* Employee growth
* From Compustat Fundamentals Annual. Written by frds Measures.
* The standard records: industrial format, standardised, domestic, consolidated.
keep if indfmt == "INDL" & datafmt == "STD" & popsrc == "D" & consol == "C"
* A firm that changed its fiscal year end has two records in one fiscal year: the later is kept.
bysort gvkey fyear (datadate): keep if _n == _N
egen long _firm = group(gvkey)
xtset _firm fyear
gen double employee_growth = (emp - L.emp) / ((emp + L.emp) / 2)
label variable employee_growth "Employee growth"
drop _firm
```

### SAS

```sas
/* Employee growth */
/* From Compustat Fundamentals Annual. Written by frds Measures. */
/* The standard records: industrial format, standardised, domestic, consolidated. */
data funda;
  set funda;
  where indfmt = "INDL" and datafmt = "STD" and popsrc = "D" and consol = "C";
run;
/* A firm that changed its fiscal year end has two records in one fiscal year: the later is kept. */
proc sort data=funda;
  by gvkey fyear datadate;
run;
data funda;
  set funda;
  by gvkey fyear;
  if last.fyear;
run;
data funda;
  set funda;
  _e1 = lag(gvkey);
  _t1 = lag(fyear);
  _l1_emp = lag(emp);
  if _e1 ne gvkey or _t1 ne fyear - 1 then _l1_emp = .;
  _d1 = (emp + _l1_emp) / 2;
  if _d1 then employee_growth = (emp - _l1_emp) / _d1; else employee_growth = .;
  label employee_growth = "Employee growth";
  drop _:;
run;
```

### R

```r
# Employee growth
# From Compustat Fundamentals Annual. Written by frds Measures.
library(dplyr)
# The standard records: industrial format, standardised, domestic, consolidated.
df <- df |> filter(indfmt == "INDL", datafmt == "STD", popsrc == "D", consol == "C")

# The value n years earlier; missing when that year is not there.
prev <- function(x, t, n = 1) x[match(t - n, t)]
# A firm that changed its fiscal year end has two records in one fiscal year: the later is kept.
df <- df |>
  group_by(gvkey, fyear) |>
  slice_max(datadate, n = 1, with_ties = FALSE) |>
  ungroup()
df <- df |>
  group_by(gvkey) |>
  mutate(
    employee_growth = (emp - prev(emp, fyear)) / na_if((emp + prev(emp, fyear)) / 2, 0)
  ) |>
  ungroup()
```

### Python

```python
# Employee growth
# From Compustat Fundamentals Annual. Written by frds Measures.
import pandas as pd
# The standard records: industrial format, standardised, domestic, consolidated.
df = df[(df["indfmt"] == "INDL") & (df["datafmt"] == "STD") & (df["popsrc"] == "D") & (df["consol"] == "C")].copy()

# A firm that changed its fiscal year end has two records in one fiscal year: the later is kept.
df = df.sort_values("datadate").drop_duplicates(["gvkey", "fyear"], keep="last")
firm = df["gvkey"]
period = df["fyear"]

def prev(column, n=1):
    """The column n years earlier; missing when that year is not there."""
    values = pd.Series(df[column].to_numpy(), index=pd.MultiIndex.from_arrays([firm, period]))
    return pd.Series(values.reindex(pd.MultiIndex.from_arrays([firm, period - n])).to_numpy(), index=df.index)

df["employee_growth"] = (df["emp"] - prev("emp")) / ((df["emp"] + prev("emp")) / 2).where(lambda s: s != 0)
```

### SQL

```sql
-- Employee growth
-- From Compustat Fundamentals Annual. Written by frds Measures.
-- The standard records: industrial format, standardised, domestic, consolidated.
with records as (
  select *
  from funda
  where "indfmt" = 'INDL' and "datafmt" = 'STD' and "popsrc" = 'D' and "consol" = 'C'
  qualify row_number() over (partition by "gvkey", "fyear" order by "datadate" desc) = 1
)
select *, ("emp" - first_value("emp") over back1) / nullif(("emp" + first_value("emp") over back1) / 2, 0) as "employee_growth"
from records
window back1 as (partition by "gvkey" order by "fyear" range between 1 preceding and 1 preceding)
```

## References

- [belo2014] Belo, Lin and Bazdresch (2014). Labor Hiring, Investment, and Stock Return Predictability in the Cross Section. *Journal of Political Economy*. doi:10.1086/674549
