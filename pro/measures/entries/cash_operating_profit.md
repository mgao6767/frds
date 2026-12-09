---
id: cash_operating_profit
name: Cash-based operating profitability
area: Profitability
table: compustat.funda
fields: [revt, cogs, xsga, xrd, rect, invt, xpp, drc, drlt, ap, xacc, at, gvkey, fyear]
aliases: [cboperprof, cop_at, cbop]
summary: Operating profit before research and development, with the accruals in it taken out, as a share of total assets.
choices: [Definition]
---

## Definition

$$
\mathbf{cash\_operating\_profit} = \dfrac{\mathit{profit} - \mathit{d\_rect} - \mathit{d\_invt} - \mathit{d\_xpp} + \mathit{d\_drev} + \mathit{d\_ap} + \mathit{d\_xacc} + \mathit{has\_prior}}{\mathit{at}}
$$

where

- Operating profit before R&D: $\mathbf{profit} = \mathit{revt} - \mathit{cogs} - \left(\left(\mathit{xsga}\;\text{or}\;0\;\text{if missing}\right) - \left(\mathit{xrd}\;\text{or}\;0\;\text{if missing}\right)\right)$
- Change in receivables: $\mathbf{d\_rect} = \left(\mathit{rect}\;\text{or}\;0\;\text{if missing}\right) - \left(\mathit{rect}_{t-1}\;\text{or}\;0\;\text{if missing}\right)$
- Change in inventory: $\mathbf{d\_invt} = \left(\mathit{invt}\;\text{or}\;0\;\text{if missing}\right) - \left(\mathit{invt}_{t-1}\;\text{or}\;0\;\text{if missing}\right)$
- Change in prepaid expenses: $\mathbf{d\_xpp} = \left(\mathit{xpp}\;\text{or}\;0\;\text{if missing}\right) - \left(\mathit{xpp}_{t-1}\;\text{or}\;0\;\text{if missing}\right)$
- Change in deferred revenue: $\mathbf{d\_drev} = \left(\mathit{drc}\;\text{or}\;0\;\text{if missing}\right) + \left(\mathit{drlt}\;\text{or}\;0\;\text{if missing}\right) - \left(\mathit{drc}_{t-1}\;\text{or}\;0\;\text{if missing}\right) - \left(\mathit{drlt}_{t-1}\;\text{or}\;0\;\text{if missing}\right)$
- Change in accounts payable: $\mathbf{d\_ap} = \left(\mathit{ap}\;\text{or}\;0\;\text{if missing}\right) - \left(\mathit{ap}_{t-1}\;\text{or}\;0\;\text{if missing}\right)$
- Change in accrued expenses: $\mathbf{d\_xacc} = \left(\mathit{xacc}\;\text{or}\;0\;\text{if missing}\right) - \left(\mathit{xacc}_{t-1}\;\text{or}\;0\;\text{if missing}\right)$
- Zero where the firm has a record of the year before, missing where it has none: $\mathbf{has\_prior} = 0 \times \mathit{at}_{t-1}$

## Variants in the literature

| Source | Definition | Where |
|---|---|---|
| [common] | As defined above | — |
| [code:openap] | The same formula: Also takes missing revenue and cost of goods sold as zero; keeps ordinary common shares and drops financial firms and firms with missing market equity or book-to-market. | Signals/LegacyStataCode/Predictors/CBOperProf.do |
| [code:jkp] | Differs: Operating income before depreciation plus research and development, less operating accruals as income less operating cash flow. | GlobalFactors/accounting_chars.sas (cop_x, cop_at) |

## Notes

- The accruals taken out are the changes in receivables, inventory and prepaid expenses, less the changes in deferred revenue, accounts payable and accrued expenses.
- Every balance sheet item and expense is taken as zero where missing, as in the code read against; revenue, cost of goods sold and assets are not.
- A missing item is zero, but a missing year is not: where the firm has no record of the year before, the measure is missing. The last step sees to that.

## Code

Follows: [common]

### Stata

```stata
* Cash-based operating profitability
* From Compustat Fundamentals Annual. Written by frds Measures.
* The standard records: industrial format, standardised, domestic, consolidated.
keep if indfmt == "INDL" & datafmt == "STD" & popsrc == "D" & consol == "C"
* A firm that changed its fiscal year end has two records in one fiscal year: the later is kept.
bysort gvkey fyear (datadate): keep if _n == _N
egen long _firm = group(gvkey)
xtset _firm fyear
gen double profit = revt - cogs - (cond(missing(xsga), 0, xsga) - cond(missing(xrd), 0, xrd))
label variable profit "Operating profit before R&D"
gen double d_rect = cond(missing(rect), 0, rect) - cond(missing(L.rect), 0, L.rect)
label variable d_rect "Change in receivables"
gen double d_invt = cond(missing(invt), 0, invt) - cond(missing(L.invt), 0, L.invt)
label variable d_invt "Change in inventory"
gen double d_xpp = cond(missing(xpp), 0, xpp) - cond(missing(L.xpp), 0, L.xpp)
label variable d_xpp "Change in prepaid expenses"
gen double d_drev = cond(missing(drc), 0, drc) + cond(missing(drlt), 0, drlt) - cond(missing(L.drc), 0, L.drc) - cond(missing(L.drlt), 0, L.drlt)
label variable d_drev "Change in deferred revenue"
gen double d_ap = cond(missing(ap), 0, ap) - cond(missing(L.ap), 0, L.ap)
label variable d_ap "Change in accounts payable"
gen double d_xacc = cond(missing(xacc), 0, xacc) - cond(missing(L.xacc), 0, L.xacc)
label variable d_xacc "Change in accrued expenses"
gen double has_prior = 0 * L.at
label variable has_prior "Zero where the firm has a record of the year before, missing where it has none"
gen double cash_operating_profit = (profit - d_rect - d_invt - d_xpp + d_drev + d_ap + d_xacc + has_prior) / at
label variable cash_operating_profit "Cash-based operating profitability"
drop _firm
```

### SAS

```sas
/* Cash-based operating profitability */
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
  profit = revt - cogs - (coalesce(xsga, 0) - coalesce(xrd, 0));
  label profit = "Operating profit before R&D";
  _e1 = lag(gvkey);
  _t1 = lag(fyear);
  _l1_rect = lag(rect);
  if _e1 ne gvkey or _t1 ne fyear - 1 then _l1_rect = .;
  d_rect = coalesce(rect, 0) - coalesce(_l1_rect, 0);
  label d_rect = "Change in receivables";
  _l1_invt = lag(invt);
  if _e1 ne gvkey or _t1 ne fyear - 1 then _l1_invt = .;
  d_invt = coalesce(invt, 0) - coalesce(_l1_invt, 0);
  label d_invt = "Change in inventory";
  _l1_xpp = lag(xpp);
  if _e1 ne gvkey or _t1 ne fyear - 1 then _l1_xpp = .;
  d_xpp = coalesce(xpp, 0) - coalesce(_l1_xpp, 0);
  label d_xpp = "Change in prepaid expenses";
  _l1_drc = lag(drc);
  if _e1 ne gvkey or _t1 ne fyear - 1 then _l1_drc = .;
  _l1_drlt = lag(drlt);
  if _e1 ne gvkey or _t1 ne fyear - 1 then _l1_drlt = .;
  d_drev = coalesce(drc, 0) + coalesce(drlt, 0) - coalesce(_l1_drc, 0) - coalesce(_l1_drlt, 0);
  label d_drev = "Change in deferred revenue";
  _l1_ap = lag(ap);
  if _e1 ne gvkey or _t1 ne fyear - 1 then _l1_ap = .;
  d_ap = coalesce(ap, 0) - coalesce(_l1_ap, 0);
  label d_ap = "Change in accounts payable";
  _l1_xacc = lag(xacc);
  if _e1 ne gvkey or _t1 ne fyear - 1 then _l1_xacc = .;
  d_xacc = coalesce(xacc, 0) - coalesce(_l1_xacc, 0);
  label d_xacc = "Change in accrued expenses";
  _l1_at = lag(at);
  if _e1 ne gvkey or _t1 ne fyear - 1 then _l1_at = .;
  has_prior = 0 * _l1_at;
  label has_prior = "Zero where the firm has a record of the year before, missing where it has none";
  _d1 = at;
  if _d1 then cash_operating_profit = (profit - d_rect - d_invt - d_xpp + d_drev + d_ap + d_xacc + has_prior) / _d1; else cash_operating_profit = .;
  label cash_operating_profit = "Cash-based operating profitability";
  drop _:;
run;
```

### R

```r
# Cash-based operating profitability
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
    profit = revt - cogs - (coalesce(xsga, 0) - coalesce(xrd, 0)),
    d_rect = coalesce(rect, 0) - coalesce(prev(rect, fyear), 0),
    d_invt = coalesce(invt, 0) - coalesce(prev(invt, fyear), 0),
    d_xpp = coalesce(xpp, 0) - coalesce(prev(xpp, fyear), 0),
    d_drev = coalesce(drc, 0) + coalesce(drlt, 0) - coalesce(prev(drc, fyear), 0) - coalesce(prev(drlt, fyear), 0),
    d_ap = coalesce(ap, 0) - coalesce(prev(ap, fyear), 0),
    d_xacc = coalesce(xacc, 0) - coalesce(prev(xacc, fyear), 0),
    has_prior = 0 * prev(at, fyear),
    cash_operating_profit = (profit - d_rect - d_invt - d_xpp + d_drev + d_ap + d_xacc + has_prior) / na_if(at, 0)
  ) |>
  ungroup()
```

### Python

```python
# Cash-based operating profitability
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

df["profit"] = df["revt"] - df["cogs"] - (df["xsga"].fillna(0) - df["xrd"].fillna(0))
df["d_rect"] = df["rect"].fillna(0) - prev("rect").fillna(0)
df["d_invt"] = df["invt"].fillna(0) - prev("invt").fillna(0)
df["d_xpp"] = df["xpp"].fillna(0) - prev("xpp").fillna(0)
df["d_drev"] = df["drc"].fillna(0) + df["drlt"].fillna(0) - prev("drc").fillna(0) - prev("drlt").fillna(0)
df["d_ap"] = df["ap"].fillna(0) - prev("ap").fillna(0)
df["d_xacc"] = df["xacc"].fillna(0) - prev("xacc").fillna(0)
df["has_prior"] = 0 * prev("at")
df["cash_operating_profit"] = (df["profit"] - df["d_rect"] - df["d_invt"] - df["d_xpp"] + df["d_drev"] + df["d_ap"] + df["d_xacc"] + df["has_prior"]) / df["at"].where(lambda s: s != 0)
```

### SQL

```sql
-- Cash-based operating profitability
-- From Compustat Fundamentals Annual. Written by frds Measures.
-- The standard records: industrial format, standardised, domestic, consolidated.
with records as (
  select *
  from funda
  where "indfmt" = 'INDL' and "datafmt" = 'STD' and "popsrc" = 'D' and "consol" = 'C'
  qualify row_number() over (partition by "gvkey", "fyear" order by "datadate" desc) = 1
),
     step1 as (
  select *, "revt" - "cogs" - (coalesce("xsga", 0) - coalesce("xrd", 0)) as "profit"
  from records
),
     step2 as (
  select *, coalesce("rect", 0) - coalesce(first_value("rect") over back1, 0) as "d_rect"
  from step1
  window back1 as (partition by "gvkey" order by "fyear" range between 1 preceding and 1 preceding)
),
     step3 as (
  select *, coalesce("invt", 0) - coalesce(first_value("invt") over back1, 0) as "d_invt"
  from step2
  window back1 as (partition by "gvkey" order by "fyear" range between 1 preceding and 1 preceding)
),
     step4 as (
  select *, coalesce("xpp", 0) - coalesce(first_value("xpp") over back1, 0) as "d_xpp"
  from step3
  window back1 as (partition by "gvkey" order by "fyear" range between 1 preceding and 1 preceding)
),
     step5 as (
  select *, coalesce("drc", 0) + coalesce("drlt", 0) - coalesce(first_value("drc") over back1, 0) - coalesce(first_value("drlt") over back1, 0) as "d_drev"
  from step4
  window back1 as (partition by "gvkey" order by "fyear" range between 1 preceding and 1 preceding)
),
     step6 as (
  select *, coalesce("ap", 0) - coalesce(first_value("ap") over back1, 0) as "d_ap"
  from step5
  window back1 as (partition by "gvkey" order by "fyear" range between 1 preceding and 1 preceding)
),
     step7 as (
  select *, coalesce("xacc", 0) - coalesce(first_value("xacc") over back1, 0) as "d_xacc"
  from step6
  window back1 as (partition by "gvkey" order by "fyear" range between 1 preceding and 1 preceding)
),
     step8 as (
  select *, 0 * first_value("at") over back1 as "has_prior"
  from step7
  window back1 as (partition by "gvkey" order by "fyear" range between 1 preceding and 1 preceding)
)
select *, ("profit" - "d_rect" - "d_invt" - "d_xpp" + "d_drev" + "d_ap" + "d_xacc" + "has_prior") / nullif("at", 0) as "cash_operating_profit"
from step8
```

## References

- [ball2016] Ball, Gerakos, Linnainmaa and Nikolaev (2016). Accruals, cash flows, and operating profitability in the cross section of stock returns. *Journal of Financial Economics*. doi:10.1016/j.jfineco.2016.03.002
