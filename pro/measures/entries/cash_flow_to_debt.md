---
id: cash_flow_to_debt
name: Cash flow to debt
area: Liquidity
table: compustat.funda
fields: [ib, dp, lt, gvkey, fyear]
aliases: [cashdebt, cf_debt]
summary: Income before extraordinary items plus depreciation, over the average of the two years' total liabilities.
choices: [Definition]
---

## Definition

$$
\mathbf{cash\_flow\_to\_debt} = \dfrac{\mathit{ib} + \mathit{dp}}{\dfrac{\mathit{lt} + \mathit{lt}_{t-1}}{2}}
$$

## Variants in the literature

| Source | Definition | Where |
|---|---|---|
| [common] | As defined above: $\mathbf{cash\_flow\_to\_debt} = \frac{\mathit{ib} + \mathit{dp}}{\frac{\mathit{lt} + \mathit{lt}_{t-1}}{2}}$ | — |
| [code:openap] | The same formula: That code's data first takes as zero, where missing: depreciation. | Signals/LegacyStataCode/Placebos/cashdebt.do |

## Code

Follows: [common]

### Stata

```stata
* Cash flow to debt
* From Compustat Fundamentals Annual. Written by frds Measures.
* The standard records: industrial format, standardised, domestic, consolidated.
keep if indfmt == "INDL" & datafmt == "STD" & popsrc == "D" & consol == "C"
* A firm that changed its fiscal year end has two records in one fiscal year: the later is kept.
bysort gvkey fyear (datadate): keep if _n == _N
egen long _firm = group(gvkey)
xtset _firm fyear
gen double cash_flow_to_debt = (ib + dp) / ((lt + L.lt) / 2)
label variable cash_flow_to_debt "Cash flow to debt"
drop _firm
```

### SAS

```sas
/* Cash flow to debt */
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
  _l1_lt = lag(lt);
  if _e1 ne gvkey or _t1 ne fyear - 1 then _l1_lt = .;
  _d1 = (lt + _l1_lt) / 2;
  if _d1 then cash_flow_to_debt = (ib + dp) / _d1; else cash_flow_to_debt = .;
  label cash_flow_to_debt = "Cash flow to debt";
  drop _:;
run;
```

### R

```r
# Cash flow to debt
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
    cash_flow_to_debt = (ib + dp) / na_if((lt + prev(lt, fyear)) / 2, 0)
  ) |>
  ungroup()
```

### Python

```python
# Cash flow to debt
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

df["cash_flow_to_debt"] = (df["ib"] + df["dp"]) / ((df["lt"] + prev("lt")) / 2).where(lambda s: s != 0)
```

### SQL

```sql
-- Cash flow to debt
-- From Compustat Fundamentals Annual. Written by frds Measures.
-- The standard records: industrial format, standardised, domestic, consolidated.
with records as (
  select *
  from funda
  where "indfmt" = 'INDL' and "datafmt" = 'STD' and "popsrc" = 'D' and "consol" = 'C'
  qualify row_number() over (partition by "gvkey", "fyear" order by "datadate" desc) = 1
)
select *, ("ib" + "dp") / nullif(("lt" + first_value("lt") over back1) / 2, 0) as "cash_flow_to_debt"
from records
window back1 as (partition by "gvkey" order by "fyear" range between 1 preceding and 1 preceding)
```

## References

- [ou1989] Ou and Penman (1989). Financial statement analysis and the prediction of stock returns. *Journal of Accounting and Economics*. doi:10.1016/0165-4101(89)90017-7
