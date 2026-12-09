---
id: fin_liab_change
name: Change in financial liabilities
area: Financing
table: compustat.funda
fields: [dltt, dlc, pstk, at, gvkey, fyear]
aliases: [delfinl, fnl_gr1a, d_finl]
summary: The year's change in debt and preferred stock, as a share of average total assets.
choices: [Definition]
---

## Definition

$$
\mathbf{fin\_liab\_change} = \dfrac{\mathit{finl} - \mathit{finl}_{t-1}}{\dfrac{\mathit{at} + \mathit{at}_{t-1}}{2}}
$$

where

- Financial liabilities: $\mathbf{finl} = \mathit{dltt} + \mathit{dlc} + \left(\mathit{pstk}\;\text{or}\;0\;\text{if missing}\right)$

## Variants in the literature

| Source | Definition | Where |
|---|---|---|
| [common] | As defined above | — |
| [code:openap] | The same | Signals/LegacyStataCode/Predictors/DelFINL.do |
| [code:jkp] | Differs: Divides by the year's total assets; preferred stock is at its redemption value first, and debt is the sum of what is there. | GlobalFactors/accounting_chars.sas (fnl_x, fnl_gr1a) |

## Notes

- Missing preferred stock is taken as zero.

## Code

Follows: [common]

### Stata

```stata
* Change in financial liabilities
* From Compustat Fundamentals Annual. Written by frds Measures.
* The standard records: industrial format, standardised, domestic, consolidated.
keep if indfmt == "INDL" & datafmt == "STD" & popsrc == "D" & consol == "C"
* A firm that changed its fiscal year end has two records in one fiscal year: the later is kept.
bysort gvkey fyear (datadate): keep if _n == _N
egen long _firm = group(gvkey)
xtset _firm fyear
gen double finl = dltt + dlc + cond(missing(pstk), 0, pstk)
label variable finl "Financial liabilities"
gen double fin_liab_change = (finl - L.finl) / ((at + L.at) / 2)
label variable fin_liab_change "Change in financial liabilities"
drop _firm
```

### SAS

```sas
/* Change in financial liabilities */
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
  finl = dltt + dlc + coalesce(pstk, 0);
  label finl = "Financial liabilities";
  _e1 = lag(gvkey);
  _t1 = lag(fyear);
  _l1_finl = lag(finl);
  if _e1 ne gvkey or _t1 ne fyear - 1 then _l1_finl = .;
  _l1_at = lag(at);
  if _e1 ne gvkey or _t1 ne fyear - 1 then _l1_at = .;
  _d1 = (at + _l1_at) / 2;
  if _d1 then fin_liab_change = (finl - _l1_finl) / _d1; else fin_liab_change = .;
  label fin_liab_change = "Change in financial liabilities";
  drop _:;
run;
```

### R

```r
# Change in financial liabilities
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
    finl = dltt + dlc + coalesce(pstk, 0),
    fin_liab_change = (finl - prev(finl, fyear)) / na_if((at + prev(at, fyear)) / 2, 0)
  ) |>
  ungroup()
```

### Python

```python
# Change in financial liabilities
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

df["finl"] = df["dltt"] + df["dlc"] + df["pstk"].fillna(0)
df["fin_liab_change"] = (df["finl"] - prev("finl")) / ((df["at"] + prev("at")) / 2).where(lambda s: s != 0)
```

### SQL

```sql
-- Change in financial liabilities
-- From Compustat Fundamentals Annual. Written by frds Measures.
-- The standard records: industrial format, standardised, domestic, consolidated.
with records as (
  select *
  from funda
  where "indfmt" = 'INDL' and "datafmt" = 'STD' and "popsrc" = 'D' and "consol" = 'C'
  qualify row_number() over (partition by "gvkey", "fyear" order by "datadate" desc) = 1
),
     step1 as (
  select *, "dltt" + "dlc" + coalesce("pstk", 0) as "finl"
  from records
)
select *, ("finl" - first_value("finl") over back1) / nullif(("at" + first_value("at") over back1) / 2, 0) as "fin_liab_change"
from step1
window back1 as (partition by "gvkey" order by "fyear" range between 1 preceding and 1 preceding)
```

## References

- [richardson2005] Richardson, Sloan, Soliman and Tuna (2005). Accrual reliability, earnings persistence and stock prices. *Journal of Accounting and Economics*. doi:10.1016/j.jacceco.2005.04.005
