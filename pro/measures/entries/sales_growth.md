---
id: sales_growth
name: Sales growth
area: Growth
table: compustat.funda
fields: [sale, gvkey, fyear]
aliases: [sgr, salesgr, sale_growth, sg]
summary: The change in sales from the fiscal year before, as a share of that year's sales.
choices: [Definition]
range: { min: -1, note: "when sales are not negative" }
---

## Definition

$$
\mathbf{sales\_growth} = \dfrac{\mathit{sale}}{\mathit{sale}_{t-1}} - 1
$$

## Variants in the literature

| Source | Definition | Where |
|---|---|---|
| [common] | As defined above: $\mathbf{sales\_growth} = \frac{\mathit{sale}}{\mathit{sale}_{t-1}} - 1$ | — |
| [code:openap] | The same | Signals/LegacyStataCode/Placebos/sgr.do |
| [code:jkp] | The same formula: Missing where last year's sales are zero or less; sales fall back on revenue where missing. | GlobalFactors/accounting_chars.sas (sale_gr1), char_macros.sas (var_growth) |

## Notes

- The year before is the fiscal year less one, not the row above: missing when the firm has no record for that year.
- Missing when last year's sales were zero.

## Code

Follows: [common]

### Stata

```stata
* Sales growth
* From Compustat Fundamentals Annual. Written by frds Measures.
* The standard records: industrial format, standardised, domestic, consolidated.
keep if indfmt == "INDL" & datafmt == "STD" & popsrc == "D" & consol == "C"
* A firm that changed its fiscal year end has two records in one fiscal year: the later is kept.
bysort gvkey fyear (datadate): keep if _n == _N
egen long _firm = group(gvkey)
xtset _firm fyear
gen double sales_growth = sale / L.sale - 1
label variable sales_growth "Sales growth"
drop _firm
```

### SAS

```sas
/* Sales growth */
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
  _l1_sale = lag(sale);
  if _e1 ne gvkey or _t1 ne fyear - 1 then _l1_sale = .;
  _d1 = _l1_sale;
  if _d1 then _q1 = sale / _d1; else _q1 = .;
  sales_growth = _q1 - 1;
  label sales_growth = "Sales growth";
  drop _:;
run;
```

### R

```r
# Sales growth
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
    sales_growth = sale / na_if(prev(sale, fyear), 0) - 1
  ) |>
  ungroup()
```

### Python

```python
# Sales growth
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

df["sales_growth"] = df["sale"] / prev("sale").where(lambda s: s != 0) - 1
```

### SQL

```sql
-- Sales growth
-- From Compustat Fundamentals Annual. Written by frds Measures.
-- The standard records: industrial format, standardised, domestic, consolidated.
with records as (
  select *
  from funda
  where "indfmt" = 'INDL' and "datafmt" = 'STD' and "popsrc" = 'D' and "consol" = 'C'
  qualify row_number() over (partition by "gvkey", "fyear" order by "datadate" desc) = 1
)
select *, "sale" / nullif(first_value("sale") over back1, 0) - 1 as "sales_growth"
from records
window back1 as (partition by "gvkey" order by "fyear" range between 1 preceding and 1 preceding)
```
