---
id: days_receivables
name: Days of receivables
area: Efficiency
table: compustat.funda
fields: [rect, sale, gvkey, fyear]
aliases: [rec_days, dso, days_sales_outstanding]
summary: "The days of sales not yet paid for: average receivables over sales, times 365."
choices: [Definition]
range: { min: 0 }
---

## Definition

$$
\mathbf{days\_receivables} = \dfrac{\dfrac{\mathit{rect} + \mathit{rect}_{t-1}}{2}}{\mathit{sale}} \times 365
$$

## Variants in the literature

| Source | Definition | Where |
|---|---|---|
| [common] | As defined above: $\mathbf{days\_receivables} = \frac{\frac{\mathit{rect} + \mathit{rect}_{t-1}}{2}}{\mathit{sale}} \times 365$ | — |
| [code:jkp] | The same formula: Averages the years that are there, so it has a value where last year's item is missing; missing in a firm's first year. Sales fall back on revenue where missing. | GlobalFactors/accounting_chars.sas (rec_days) |

## Code

Follows: [common]

### Stata

```stata
* Days of receivables
* From Compustat Fundamentals Annual. Written by frds Measures.
* The standard records: industrial format, standardised, domestic, consolidated.
keep if indfmt == "INDL" & datafmt == "STD" & popsrc == "D" & consol == "C"
* A firm that changed its fiscal year end has two records in one fiscal year: the later is kept.
bysort gvkey fyear (datadate): keep if _n == _N
egen long _firm = group(gvkey)
xtset _firm fyear
gen double days_receivables = (rect + L.rect) / 2 / sale * 365
label variable days_receivables "Days of receivables"
drop _firm
```

### SAS

```sas
/* Days of receivables */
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
  _l1_rect = lag(rect);
  if _e1 ne gvkey or _t1 ne fyear - 1 then _l1_rect = .;
  _d1 = sale;
  if _d1 then _q1 = (rect + _l1_rect) / 2 / _d1; else _q1 = .;
  days_receivables = _q1 * 365;
  label days_receivables = "Days of receivables";
  drop _:;
run;
```

### R

```r
# Days of receivables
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
    days_receivables = (rect + prev(rect, fyear)) / 2 / na_if(sale, 0) * 365
  ) |>
  ungroup()
```

### Python

```python
# Days of receivables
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

df["days_receivables"] = (df["rect"] + prev("rect")) / 2 / df["sale"].where(lambda s: s != 0) * 365
```

### SQL

```sql
-- Days of receivables
-- From Compustat Fundamentals Annual. Written by frds Measures.
-- The standard records: industrial format, standardised, domestic, consolidated.
with records as (
  select *
  from funda
  where "indfmt" = 'INDL' and "datafmt" = 'STD' and "popsrc" = 'D' and "consol" = 'C'
  qualify row_number() over (partition by "gvkey", "fyear" order by "datadate" desc) = 1
)
select *, ("rect" + first_value("rect") over back1) / 2 / nullif("sale", 0) * 365 as "days_receivables"
from records
window back1 as (partition by "gvkey" order by "fyear" range between 1 preceding and 1 preceding)
```
