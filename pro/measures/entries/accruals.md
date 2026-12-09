---
id: accruals
name: Accruals
area: Earnings quality
table: compustat.funda
fields: [act, che, lct, dlc, txp, dp, at, gvkey, fyear]
aliases: [acc, accruals, tacc, total_accruals, sloan]
summary: "The change in non-cash working capital, less depreciation, as a share of average total assets: the part of earnings that is not cash."
choices: [Definition]
---

## Definition

$$
\mathbf{accruals} = \dfrac{\mathit{d\_act} - \mathit{d\_che} - \left(\mathit{d\_lct} - \mathit{d\_dlc} - \mathit{d\_txp}\right) - \mathit{dp}}{\dfrac{\mathit{at} + \mathit{at}_{t-1}}{2}}
$$

where

- Change in current assets: $\mathbf{d\_act} = \mathit{act} - \mathit{act}_{t-1}$
- Change in cash and short-term investments: $\mathbf{d\_che} = \mathit{che} - \mathit{che}_{t-1}$
- Change in current liabilities: $\mathbf{d\_lct} = \mathit{lct} - \mathit{lct}_{t-1}$
- Change in debt in current liabilities: $\mathbf{d\_dlc} = \mathit{dlc} - \mathit{dlc}_{t-1}$
- Change in income taxes payable: $\mathbf{d\_txp} = \mathit{txp} - \mathit{txp}_{t-1}$

## Variants in the literature

| Source | Definition | Where |
|---|---|---|
| [common] | As defined above | — |
| [common-txp0] | Missing taxes payable as zero: $\mathbf{accruals\_txp0} = \frac{\mathit{d\_act} - \mathit{d\_che} - \left(\mathit{d\_lct} - \mathit{d\_dlc} - \mathit{d\_txp}\right) - \mathit{dp}}{\frac{\mathit{at} + \mathit{at}_{t-1}}{2}}$, where $\mathbf{d\_act} = \mathit{act} - \mathit{act}_{t-1}$, $\mathbf{d\_che} = \mathit{che} - \mathit{che}_{t-1}$, $\mathbf{d\_lct} = \mathit{lct} - \mathit{lct}_{t-1}$, $\mathbf{d\_dlc} = \mathit{dlc} - \mathit{dlc}_{t-1}$, $\mathbf{d\_txp} = \left(\mathit{txp} - \mathit{txp}_{t-1}\;\text{or}\;0\;\text{if missing}\right)$ | — |
| [code:openap] | The same formula: Takes missing taxes payable as zero: the variant here. That code's data first takes as zero, where missing: current assets, cash, current liabilities and depreciation. | Signals/LegacyStataCode/Predictors/Accruals.do |

## Notes

- From the balance sheet, as in Sloan (1996). Later papers take accruals from the cash flow statement instead, as income less operating cash flow.
- Each change is from the fiscal year before: missing when the firm has no record for that year.
- Income taxes payable are missing for many firms, and the measure with them. Many papers take a missing change in taxes payable as zero: the variant.

## Code

Follows: [common]

### Stata

```stata
* Accruals
* From Compustat Fundamentals Annual. Written by frds Measures.
* The standard records: industrial format, standardised, domestic, consolidated.
keep if indfmt == "INDL" & datafmt == "STD" & popsrc == "D" & consol == "C"
* A firm that changed its fiscal year end has two records in one fiscal year: the later is kept.
bysort gvkey fyear (datadate): keep if _n == _N
egen long _firm = group(gvkey)
xtset _firm fyear
gen double d_act = act - L.act
label variable d_act "Change in current assets"
gen double d_che = che - L.che
label variable d_che "Change in cash and short-term investments"
gen double d_lct = lct - L.lct
label variable d_lct "Change in current liabilities"
gen double d_dlc = dlc - L.dlc
label variable d_dlc "Change in debt in current liabilities"
gen double d_txp = txp - L.txp
label variable d_txp "Change in income taxes payable"
gen double accruals = (d_act - d_che - (d_lct - d_dlc - d_txp) - dp) / ((at + L.at) / 2)
label variable accruals "Accruals"
drop _firm
```

### SAS

```sas
/* Accruals */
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
  _l1_act = lag(act);
  if _e1 ne gvkey or _t1 ne fyear - 1 then _l1_act = .;
  d_act = act - _l1_act;
  label d_act = "Change in current assets";
  _l1_che = lag(che);
  if _e1 ne gvkey or _t1 ne fyear - 1 then _l1_che = .;
  d_che = che - _l1_che;
  label d_che = "Change in cash and short-term investments";
  _l1_lct = lag(lct);
  if _e1 ne gvkey or _t1 ne fyear - 1 then _l1_lct = .;
  d_lct = lct - _l1_lct;
  label d_lct = "Change in current liabilities";
  _l1_dlc = lag(dlc);
  if _e1 ne gvkey or _t1 ne fyear - 1 then _l1_dlc = .;
  d_dlc = dlc - _l1_dlc;
  label d_dlc = "Change in debt in current liabilities";
  _l1_txp = lag(txp);
  if _e1 ne gvkey or _t1 ne fyear - 1 then _l1_txp = .;
  d_txp = txp - _l1_txp;
  label d_txp = "Change in income taxes payable";
  _l1_at = lag(at);
  if _e1 ne gvkey or _t1 ne fyear - 1 then _l1_at = .;
  _d1 = (at + _l1_at) / 2;
  if _d1 then accruals = (d_act - d_che - (d_lct - d_dlc - d_txp) - dp) / _d1; else accruals = .;
  label accruals = "Accruals";
  drop _:;
run;
```

### R

```r
# Accruals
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
    d_act = act - prev(act, fyear),
    d_che = che - prev(che, fyear),
    d_lct = lct - prev(lct, fyear),
    d_dlc = dlc - prev(dlc, fyear),
    d_txp = txp - prev(txp, fyear),
    accruals = (d_act - d_che - (d_lct - d_dlc - d_txp) - dp) / na_if((at + prev(at, fyear)) / 2, 0)
  ) |>
  ungroup()
```

### Python

```python
# Accruals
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

df["d_act"] = df["act"] - prev("act")
df["d_che"] = df["che"] - prev("che")
df["d_lct"] = df["lct"] - prev("lct")
df["d_dlc"] = df["dlc"] - prev("dlc")
df["d_txp"] = df["txp"] - prev("txp")
df["accruals"] = (df["d_act"] - df["d_che"] - (df["d_lct"] - df["d_dlc"] - df["d_txp"]) - df["dp"]) / ((df["at"] + prev("at")) / 2).where(lambda s: s != 0)
```

### SQL

```sql
-- Accruals
-- From Compustat Fundamentals Annual. Written by frds Measures.
-- The standard records: industrial format, standardised, domestic, consolidated.
with records as (
  select *
  from funda
  where "indfmt" = 'INDL' and "datafmt" = 'STD' and "popsrc" = 'D' and "consol" = 'C'
  qualify row_number() over (partition by "gvkey", "fyear" order by "datadate" desc) = 1
),
     step1 as (
  select *, "act" - first_value("act") over back1 as "d_act"
  from records
  window back1 as (partition by "gvkey" order by "fyear" range between 1 preceding and 1 preceding)
),
     step2 as (
  select *, "che" - first_value("che") over back1 as "d_che"
  from step1
  window back1 as (partition by "gvkey" order by "fyear" range between 1 preceding and 1 preceding)
),
     step3 as (
  select *, "lct" - first_value("lct") over back1 as "d_lct"
  from step2
  window back1 as (partition by "gvkey" order by "fyear" range between 1 preceding and 1 preceding)
),
     step4 as (
  select *, "dlc" - first_value("dlc") over back1 as "d_dlc"
  from step3
  window back1 as (partition by "gvkey" order by "fyear" range between 1 preceding and 1 preceding)
),
     step5 as (
  select *, "txp" - first_value("txp") over back1 as "d_txp"
  from step4
  window back1 as (partition by "gvkey" order by "fyear" range between 1 preceding and 1 preceding)
)
select *, ("d_act" - "d_che" - ("d_lct" - "d_dlc" - "d_txp") - "dp") / nullif(("at" + first_value("at") over back1) / 2, 0) as "accruals"
from step5
window back1 as (partition by "gvkey" order by "fyear" range between 1 preceding and 1 preceding)
```

## References

- [sloan1996] Sloan (1996). Do Stock Prices Fully Reflect Information in Accruals and Cash Flows about Future Earnings? *The Accounting Review*.
