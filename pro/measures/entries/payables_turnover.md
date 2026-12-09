---
id: payables_turnover
name: Payables turnover
area: Efficiency
table: compustat.funda
fields: [cogs, invt, ap, gvkey, fyear]
aliases: [ap_turnover]
summary: Purchases, as cost of goods sold plus the change in inventory, over the average of the year's and last year's accounts payable.
choices: [Definition]
---

## Definition

$$
\mathbf{payables\_turnover} = \dfrac{\mathit{cogs} + \mathit{invt} - \mathit{invt}_{t-1}}{\dfrac{\mathit{ap} + \mathit{ap}_{t-1}}{2}}
$$

## Variants in the literature

| Source | Definition | Where |
|---|---|---|
| [common] | As defined above: $\mathbf{payables\_turnover} = \frac{\mathit{cogs} + \mathit{invt} - \mathit{invt}_{t-1}}{\frac{\mathit{ap} + \mathit{ap}_{t-1}}{2}}$ | — |
| [code:jkp] | The same formula: Averages the years that are there, so it has a value where last year's item is missing; missing in a firm's first year. | GlobalFactors/accounting_chars.sas (ap_turnover) |

## Code

Follows: [common]

### Stata

```stata
* Payables turnover
* From Compustat Fundamentals Annual. Written by frds Measures.
* The standard records: industrial format, standardised, domestic, consolidated.
keep if indfmt == "INDL" & datafmt == "STD" & popsrc == "D" & consol == "C"
* A firm that changed its fiscal year end has two records in one fiscal year: the later is kept.
bysort gvkey fyear (datadate): keep if _n == _N
egen long _firm = group(gvkey)
xtset _firm fyear
gen double payables_turnover = (cogs + invt - L.invt) / ((ap + L.ap) / 2)
label variable payables_turnover "Payables turnover"
drop _firm
```

### SAS

```sas
/* Payables turnover */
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
  _l1_ap = lag(ap);
  if _e1 ne gvkey or _t1 ne fyear - 1 then _l1_ap = .;
  _d1 = (ap + _l1_ap) / 2;
  if _d1 then payables_turnover = (cogs + invt - _l1_invt) / _d1; else payables_turnover = .;
  label payables_turnover = "Payables turnover";
  drop _:;
run;
```

### R

```r
# Payables turnover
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
    payables_turnover = (cogs + invt - prev(invt, fyear)) / na_if((ap + prev(ap, fyear)) / 2, 0)
  ) |>
  ungroup()
```

### Python

```python
# Payables turnover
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

df["payables_turnover"] = (df["cogs"] + df["invt"] - prev("invt")) / ((df["ap"] + prev("ap")) / 2).where(lambda s: s != 0)
```

### SQL

```sql
-- Payables turnover
-- From Compustat Fundamentals Annual. Written by frds Measures.
-- The standard records: industrial format, standardised, domestic, consolidated.
with records as (
  select *
  from funda
  where "indfmt" = 'INDL' and "datafmt" = 'STD' and "popsrc" = 'D' and "consol" = 'C'
  qualify row_number() over (partition by "gvkey", "fyear" order by "datadate" desc) = 1
)
select *, ("cogs" + "invt" - first_value("invt") over back1) / nullif(("ap" + first_value("ap") over back1) / 2, 0) as "payables_turnover"
from records
window back1 as (partition by "gvkey" order by "fyear" range between 1 preceding and 1 preceding)
```
