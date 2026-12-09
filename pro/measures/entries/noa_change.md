---
id: noa_change
name: Change in net operating assets
area: Investment
table: compustat.funda
fields: [at, che, dltt, mib, dlc, pstk, ceq, gvkey, fyear]
aliases: [dnoa, d_noa, noa_gr1a]
summary: The year's change in net operating assets, as a share of last year's total assets.
choices: [Definition]
---

## Definition

$$
\mathbf{noa\_change} = \dfrac{\mathit{noa} - \mathit{noa}_{t-1}}{\mathit{at}_{t-1}}
$$

where

- Net operating assets: $\mathbf{noa} = \mathit{at} - \mathit{che} - \left(\mathit{at} - \left(\mathit{dltt}\;\text{or}\;0\;\text{if missing}\right) - \left(\mathit{mib}\;\text{or}\;0\;\text{if missing}\right) - \left(\mathit{dlc}\;\text{or}\;0\;\text{if missing}\right) - \left(\mathit{pstk}\;\text{or}\;0\;\text{if missing}\right) - \mathit{ceq}\right)$

## Variants in the literature

| Source | Definition | Where |
|---|---|---|
| [common] | As defined above | — |
| [code:openap] | The same formula: That code's data first takes as zero, where missing: cash and short-term investments. | Signals/LegacyStataCode/Predictors/dNoa.do |
| [code:jkp] | Differs: The same change over last year's assets, of net operating assets that also leave out long-term investments. | GlobalFactors/accounting_chars.sas (noa_gr1a) |

## Notes

- Missing debt, minority interest and preferred stock are taken as zero, as in the code this was read against.
- Needs the two fiscal years before in part: net operating assets of last year, and total assets of last year.

## Code

Follows: [common]

### Stata

```stata
* Change in net operating assets
* From Compustat Fundamentals Annual. Written by frds Measures.
* The standard records: industrial format, standardised, domestic, consolidated.
keep if indfmt == "INDL" & datafmt == "STD" & popsrc == "D" & consol == "C"
* A firm that changed its fiscal year end has two records in one fiscal year: the later is kept.
bysort gvkey fyear (datadate): keep if _n == _N
egen long _firm = group(gvkey)
xtset _firm fyear
gen double noa = at - che - (at - cond(missing(dltt), 0, dltt) - cond(missing(mib), 0, mib) - cond(missing(dlc), 0, dlc) - cond(missing(pstk), 0, pstk) - ceq)
label variable noa "Net operating assets"
gen double noa_change = (noa - L.noa) / L.at
label variable noa_change "Change in net operating assets"
drop _firm
```

### SAS

```sas
/* Change in net operating assets */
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
  noa = at - che - (at - coalesce(dltt, 0) - coalesce(mib, 0) - coalesce(dlc, 0) - coalesce(pstk, 0) - ceq);
  label noa = "Net operating assets";
  _e1 = lag(gvkey);
  _t1 = lag(fyear);
  _l1_noa = lag(noa);
  if _e1 ne gvkey or _t1 ne fyear - 1 then _l1_noa = .;
  _l1_at = lag(at);
  if _e1 ne gvkey or _t1 ne fyear - 1 then _l1_at = .;
  _d1 = _l1_at;
  if _d1 then noa_change = (noa - _l1_noa) / _d1; else noa_change = .;
  label noa_change = "Change in net operating assets";
  drop _:;
run;
```

### R

```r
# Change in net operating assets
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
    noa = at - che - (at - coalesce(dltt, 0) - coalesce(mib, 0) - coalesce(dlc, 0) - coalesce(pstk, 0) - ceq),
    noa_change = (noa - prev(noa, fyear)) / na_if(prev(at, fyear), 0)
  ) |>
  ungroup()
```

### Python

```python
# Change in net operating assets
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

df["noa"] = df["at"] - df["che"] - (df["at"] - df["dltt"].fillna(0) - df["mib"].fillna(0) - df["dlc"].fillna(0) - df["pstk"].fillna(0) - df["ceq"])
df["noa_change"] = (df["noa"] - prev("noa")) / prev("at").where(lambda s: s != 0)
```

### SQL

```sql
-- Change in net operating assets
-- From Compustat Fundamentals Annual. Written by frds Measures.
-- The standard records: industrial format, standardised, domestic, consolidated.
with records as (
  select *
  from funda
  where "indfmt" = 'INDL' and "datafmt" = 'STD' and "popsrc" = 'D' and "consol" = 'C'
  qualify row_number() over (partition by "gvkey", "fyear" order by "datadate" desc) = 1
),
     step1 as (
  select *, "at" - "che" - ("at" - coalesce("dltt", 0) - coalesce("mib", 0) - coalesce("dlc", 0) - coalesce("pstk", 0) - "ceq") as "noa"
  from records
)
select *, ("noa" - first_value("noa") over back1) / nullif(first_value("at") over back1, 0) as "noa_change"
from step1
window back1 as (partition by "gvkey" order by "fyear" range between 1 preceding and 1 preceding)
```

## References

- [hirshleifer2004] Hirshleifer, Hou, Teoh and Zhang (2004). Do investors overvalue firms with bloated balance sheets? *Journal of Accounting and Economics*. doi:10.1016/j.jacceco.2004.10.002
- [hou2015] Hou, Xue and Zhang (2015). Digesting Anomalies: An Investment Approach. *Review of Financial Studies*. doi:10.1093/rfs/hhu068
  The change, as an investment measure.
