---
id: cash_conversion_cycle
name: Cash conversion cycle
area: Efficiency
table: compustat.funda
fields: [invt, cogs, rect, sale, ap, gvkey, fyear]
aliases: [cash_conversion, ccc]
summary: "Days of inventory plus days of receivables, less days of payables: the days between paying suppliers and being paid by customers."
choices: [Definition]
---

## Definition

$$
\mathbf{cash\_conversion\_cycle} = \mathit{inv\_days} + \mathit{rec\_days} - \mathit{ap\_days}
$$

where

- Days of inventory: $\mathbf{inv\_days} = \frac{\frac{\mathit{invt} + \mathit{invt}_{t-1}}{2}}{\mathit{cogs}} \times 365$
- Days of receivables: $\mathbf{rec\_days} = \frac{\frac{\mathit{rect} + \mathit{rect}_{t-1}}{2}}{\mathit{sale}} \times 365$
- Days of payables: $\mathbf{ap\_days} = \frac{\frac{\mathit{ap} + \mathit{ap}_{t-1}}{2}}{\mathit{cogs}} \times 365$

## Variants in the literature

| Source | Definition | Where |
|---|---|---|
| [common] | As defined above | — |
| [code:jkp] | The same formula: Sets negative values to missing. Averages the years that are there, so it has a value where last year's item is missing; missing in a firm's first year. | GlobalFactors/accounting_chars.sas (cash_conversion) |

## Notes

- Negative for a firm paid by its customers before it pays its suppliers. The code read against sets negative values to missing.

## Code

Follows: [common]

### Stata

```stata
* Cash conversion cycle
* From Compustat Fundamentals Annual. Written by frds Measures.
* The standard records: industrial format, standardised, domestic, consolidated.
keep if indfmt == "INDL" & datafmt == "STD" & popsrc == "D" & consol == "C"
* A firm that changed its fiscal year end has two records in one fiscal year: the later is kept.
bysort gvkey fyear (datadate): keep if _n == _N
egen long _firm = group(gvkey)
xtset _firm fyear
gen double inv_days = (invt + L.invt) / 2 / cogs * 365
label variable inv_days "Days of inventory"
gen double rec_days = (rect + L.rect) / 2 / sale * 365
label variable rec_days "Days of receivables"
gen double ap_days = (ap + L.ap) / 2 / cogs * 365
label variable ap_days "Days of payables"
gen double cash_conversion_cycle = inv_days + rec_days - ap_days
label variable cash_conversion_cycle "Cash conversion cycle"
drop _firm
```

### SAS

```sas
/* Cash conversion cycle */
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
  _l1_invt = lag(invt);
  if _e1 ne gvkey or _t1 ne fyear - 1 then _l1_invt = .;
  _d1 = cogs;
  if _d1 then _q1 = (invt + _l1_invt) / 2 / _d1; else _q1 = .;
  inv_days = _q1 * 365;
  label inv_days = "Days of inventory";
  _l1_rect = lag(rect);
  if _e1 ne gvkey or _t1 ne fyear - 1 then _l1_rect = .;
  _d2 = sale;
  if _d2 then _q2 = (rect + _l1_rect) / 2 / _d2; else _q2 = .;
  rec_days = _q2 * 365;
  label rec_days = "Days of receivables";
  _l1_ap = lag(ap);
  if _e1 ne gvkey or _t1 ne fyear - 1 then _l1_ap = .;
  _d3 = cogs;
  if _d3 then _q3 = (ap + _l1_ap) / 2 / _d3; else _q3 = .;
  ap_days = _q3 * 365;
  label ap_days = "Days of payables";
  cash_conversion_cycle = inv_days + rec_days - ap_days;
  label cash_conversion_cycle = "Cash conversion cycle";
  drop _:;
run;
```

### R

```r
# Cash conversion cycle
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
    inv_days = (invt + prev(invt, fyear)) / 2 / na_if(cogs, 0) * 365,
    rec_days = (rect + prev(rect, fyear)) / 2 / na_if(sale, 0) * 365,
    ap_days = (ap + prev(ap, fyear)) / 2 / na_if(cogs, 0) * 365,
    cash_conversion_cycle = inv_days + rec_days - ap_days
  ) |>
  ungroup()
```

### Python

```python
# Cash conversion cycle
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

df["inv_days"] = (df["invt"] + prev("invt")) / 2 / df["cogs"].where(lambda s: s != 0) * 365
df["rec_days"] = (df["rect"] + prev("rect")) / 2 / df["sale"].where(lambda s: s != 0) * 365
df["ap_days"] = (df["ap"] + prev("ap")) / 2 / df["cogs"].where(lambda s: s != 0) * 365
df["cash_conversion_cycle"] = df["inv_days"] + df["rec_days"] - df["ap_days"]
```

### SQL

```sql
-- Cash conversion cycle
-- From Compustat Fundamentals Annual. Written by frds Measures.
-- The standard records: industrial format, standardised, domestic, consolidated.
with records as (
  select *
  from funda
  where "indfmt" = 'INDL' and "datafmt" = 'STD' and "popsrc" = 'D' and "consol" = 'C'
  qualify row_number() over (partition by "gvkey", "fyear" order by "datadate" desc) = 1
),
     step1 as (
  select *, ("invt" + first_value("invt") over back1) / 2 / nullif("cogs", 0) * 365 as "inv_days"
  from records
  window back1 as (partition by "gvkey" order by "fyear" range between 1 preceding and 1 preceding)
),
     step2 as (
  select *, ("rect" + first_value("rect") over back1) / 2 / nullif("sale", 0) * 365 as "rec_days"
  from step1
  window back1 as (partition by "gvkey" order by "fyear" range between 1 preceding and 1 preceding)
),
     step3 as (
  select *, ("ap" + first_value("ap") over back1) / 2 / nullif("cogs", 0) * 365 as "ap_days"
  from step2
  window back1 as (partition by "gvkey" order by "fyear" range between 1 preceding and 1 preceding)
)
select *, "inv_days" + "rec_days" - "ap_days" as "cash_conversion_cycle"
from step3
```
