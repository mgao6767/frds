---
id: abnormal_investment
name: Abnormal investment
area: Investment
table: compustat.funda
fields: [capx, sale, gvkey, fyear]
aliases: [capex_abn, ci, abn_capex]
summary: Capital expenditures over sales, against the mean of that ratio in the three years before.
choices: [Definition]
---

## Definition

$$
\mathbf{abnormal\_investment} = \dfrac{\mathit{ce}}{\dfrac{\mathit{ce}_{t-1} + \mathit{ce}_{t-2} + \mathit{ce}_{t-3}}{3}} - 1
$$

where

- Capital expenditures over sales: $\mathbf{ce} = \frac{\mathit{capx}}{\mathit{sale}}$

## Variants in the literature

| Source | Definition | Where |
|---|---|---|
| [common] | As defined above | — |
| [code:jkp] | The same formula: Sales fall back on revenue where missing. | GlobalFactors/accounting_chars.sas (capex_abn) |
| [code:openap] | Differs: Capital expenditures over revenue, over the mean of that ratio in the last 36 months with this year's in it, and not less one; missing where revenue is under 10 million. | Signals/LegacyStataCode/Predictors/Investment.do |

## Notes

- Looks three fiscal years back: missing when the firm has no record of one of them.

## Code

Follows: [common]

### Stata

```stata
* Abnormal investment
* From Compustat Fundamentals Annual. Written by frds Measures.
* The standard records: industrial format, standardised, domestic, consolidated.
keep if indfmt == "INDL" & datafmt == "STD" & popsrc == "D" & consol == "C"
* A firm that changed its fiscal year end has two records in one fiscal year: the later is kept.
bysort gvkey fyear (datadate): keep if _n == _N
egen long _firm = group(gvkey)
xtset _firm fyear
gen double ce = capx / sale
label variable ce "Capital expenditures over sales"
gen double abnormal_investment = ce / ((L.ce + L2.ce + L3.ce) / 3) - 1
label variable abnormal_investment "Abnormal investment"
drop _firm
```

### SAS

```sas
/* Abnormal investment */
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
  _d1 = sale;
  if _d1 then ce = capx / _d1; else ce = .;
  label ce = "Capital expenditures over sales";
  _e1 = lag(gvkey);
  _t1 = lag(fyear);
  _l1_ce = lag(ce);
  if _e1 ne gvkey or _t1 ne fyear - 1 then _l1_ce = .;
  _e2 = lag2(gvkey);
  _t2 = lag2(fyear);
  _l2_ce = .;
  _c2 = lag(ce);
  if _e1 = gvkey and _t1 = fyear - 2 then _l2_ce = _c2;
  _c3 = lag2(ce);
  if _e2 = gvkey and _t2 = fyear - 2 then _l2_ce = _c3;
  _e3 = lag3(gvkey);
  _t3 = lag3(fyear);
  _l3_ce = .;
  _c4 = lag(ce);
  if _e1 = gvkey and _t1 = fyear - 3 then _l3_ce = _c4;
  _c5 = lag2(ce);
  if _e2 = gvkey and _t2 = fyear - 3 then _l3_ce = _c5;
  _c6 = lag3(ce);
  if _e3 = gvkey and _t3 = fyear - 3 then _l3_ce = _c6;
  _d7 = (_l1_ce + _l2_ce + _l3_ce) / 3;
  if _d7 then _q7 = ce / _d7; else _q7 = .;
  abnormal_investment = _q7 - 1;
  label abnormal_investment = "Abnormal investment";
  drop _:;
run;
```

### R

```r
# Abnormal investment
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
    ce = capx / na_if(sale, 0),
    abnormal_investment = ce / na_if((prev(ce, fyear) + prev(ce, fyear, 2) + prev(ce, fyear, 3)) / 3, 0) - 1
  ) |>
  ungroup()
```

### Python

```python
# Abnormal investment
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

df["ce"] = df["capx"] / df["sale"].where(lambda s: s != 0)
df["abnormal_investment"] = df["ce"] / ((prev("ce") + prev("ce", 2) + prev("ce", 3)) / 3).where(lambda s: s != 0) - 1
```

### SQL

```sql
-- Abnormal investment
-- From Compustat Fundamentals Annual. Written by frds Measures.
-- The standard records: industrial format, standardised, domestic, consolidated.
with records as (
  select *
  from funda
  where "indfmt" = 'INDL' and "datafmt" = 'STD' and "popsrc" = 'D' and "consol" = 'C'
  qualify row_number() over (partition by "gvkey", "fyear" order by "datadate" desc) = 1
),
     step1 as (
  select *, "capx" / nullif("sale", 0) as "ce"
  from records
)
select *, "ce" / nullif((first_value("ce") over back1 + first_value("ce") over back2 + first_value("ce") over back3) / 3, 0) - 1 as "abnormal_investment"
from step1
window back1 as (partition by "gvkey" order by "fyear" range between 1 preceding and 1 preceding), back2 as (partition by "gvkey" order by "fyear" range between 2 preceding and 2 preceding), back3 as (partition by "gvkey" order by "fyear" range between 3 preceding and 3 preceding)
```

## References

- [titman2004] Titman, Wei and Xie (2004). Capital Investments and Stock Returns. *Journal of Financial and Quantitative Analysis*. doi:10.1017/s0022109000003173
