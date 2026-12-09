---
id: f_score
name: Piotroski's F-score
area: Financial strength
table: compustat.funda
fields: [ib, at, oancf, dltt, act, lct, sstk, sale, cogs, gvkey, fyear]
aliases: [fscore, piotroski, ps, f_score]
summary: "The number, of nine, of signs of improving financial strength: profitability, cash flow, leverage, liquidity, issuance, margin and turnover."
choices: [Definition]
range: { min: 0, max: 9 }
---

## Definition

$$
\mathbf{f\_score} = \mathbf{1}\left[\mathit{roa} > 0\right] + \mathbf{1}\left[\mathit{croa} > 0\right] + \mathbf{1}\left[\mathit{droa} > 0\right] + \mathbf{1}\left[\mathit{acc} > 0\right] + \mathbf{1}\left[\mathit{lev} < 0\right] + \mathbf{1}\left[\mathit{liq} > 0\right] + \mathbf{1}\left[\mathit{eqis} = 0\right] + \mathbf{1}\left[\mathit{gm} > 0\right] + \mathbf{1}\left[\mathit{aturn} > 0\right]
$$

where

- Income over last year's assets: $\mathbf{roa} = \frac{\mathit{ib}}{\mathit{at}_{t-1}}$
- Operating cash flow over last year's assets: $\mathbf{croa} = \frac{\mathit{oancf}}{\mathit{at}_{t-1}}$
- Change in income over assets: $\mathbf{droa} = \mathit{roa} - \mathit{roa}_{t-1}$
- Cash flow less income, over assets: $\mathbf{acc} = \mathit{croa} - \mathit{roa}$
- Change in long-term debt over assets: $\mathbf{lev} = \frac{\mathit{dltt}}{\mathit{at}} - \frac{\mathit{dltt}_{t-1}}{\mathit{at}_{t-1}}$
- Change in the current ratio: $\mathbf{liq} = \frac{\mathit{act}}{\mathit{lct}} - \frac{\mathit{act}_{t-1}}{\mathit{lct}_{t-1}}$
- Stock sold, zero where missing: $\mathbf{eqis} = \left(\mathit{sstk}\;\text{or}\;0\;\text{if missing}\right)$
- Change in gross margin: $\mathbf{gm} = \frac{\mathit{sale} - \mathit{cogs}}{\mathit{sale}} - \frac{\mathit{sale}_{t-1} - \mathit{cogs}_{t-1}}{\mathit{sale}_{t-1}}$
- Change in asset turnover: $\mathbf{aturn} = \frac{\mathit{sale}}{\mathit{at}_{t-1}} - \frac{\mathit{sale}_{t-1}}{\mathit{at}_{t-2}}$

## Variants in the literature

| Source | Definition | Where |
|---|---|---|
| [common] | As defined above | — |
| [code:jkp] | The same formula: Income, cash flow, assets, current assets and liabilities, gross profit and sales each fall back on other items where missing; a ratio with a denominator of zero or less is missing. | GlobalFactors/char_macros.sas (pitroski_f) |
| [code:openap] | Differs: Scales by the year's assets, takes funds from operations before operating cash flow, a margin of income before interest and taxes, and shares outstanding from CRSP in the place of stock sold; a sign that cannot be told counts as zero; kept for the highest fifth of book-to-market only. | Signals/LegacyStataCode/Predictors/PS.do |

## Notes

- One point each for: positive income, positive operating cash flow, a rise in income over assets, cash flow above income, a fall in long-term debt over assets, a rise in the current ratio, no stock sold, a rise in gross margin, a rise in asset turnover.
- Missing where any of the nine cannot be told, but for stock sold, which counts as none where missing. It needs the firm's records of the two years before.
- The signs are as the replication code read against builds them. Papers apply the score within firms of high book-to-market.

## Code

Follows: [common]

### Stata

```stata
* Piotroski's F-score
* From Compustat Fundamentals Annual. Written by frds Measures.
* The standard records: industrial format, standardised, domestic, consolidated.
keep if indfmt == "INDL" & datafmt == "STD" & popsrc == "D" & consol == "C"
* A firm that changed its fiscal year end has two records in one fiscal year: the later is kept.
bysort gvkey fyear (datadate): keep if _n == _N
egen long _firm = group(gvkey)
xtset _firm fyear
gen double roa = ib / L.at
label variable roa "Income over last year's assets"
gen double croa = oancf / L.at
label variable croa "Operating cash flow over last year's assets"
gen double droa = roa - L.roa
label variable droa "Change in income over assets"
gen double acc = croa - roa
label variable acc "Cash flow less income, over assets"
gen double lev = dltt / at - L.dltt / L.at
label variable lev "Change in long-term debt over assets"
gen double liq = act / lct - L.act / L.lct
label variable liq "Change in the current ratio"
gen double eqis = cond(missing(sstk), 0, sstk)
label variable eqis "Stock sold, zero where missing"
gen double gm = (sale - cogs) / sale - (L.sale - L.cogs) / L.sale
label variable gm "Change in gross margin"
gen double aturn = sale / L.at - L.sale / L2.at
label variable aturn "Change in asset turnover"
gen double f_score = cond(missing(roa, 0), ., roa > 0) + cond(missing(croa, 0), ., croa > 0) + cond(missing(droa, 0), ., droa > 0) + cond(missing(acc, 0), ., acc > 0) + cond(missing(lev, 0), ., lev < 0) + cond(missing(liq, 0), ., liq > 0) + cond(missing(eqis, 0), ., eqis == 0) + cond(missing(gm, 0), ., gm > 0) + cond(missing(aturn, 0), ., aturn > 0)
label variable f_score "Piotroski's F-score"
drop _firm
```

### SAS

```sas
/* Piotroski's F-score */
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
  _l1_at = lag(at);
  if _e1 ne gvkey or _t1 ne fyear - 1 then _l1_at = .;
  _d1 = _l1_at;
  if _d1 then roa = ib / _d1; else roa = .;
  label roa = "Income over last year's assets";
  _d2 = _l1_at;
  if _d2 then croa = oancf / _d2; else croa = .;
  label croa = "Operating cash flow over last year's assets";
  _l1_roa = lag(roa);
  if _e1 ne gvkey or _t1 ne fyear - 1 then _l1_roa = .;
  droa = roa - _l1_roa;
  label droa = "Change in income over assets";
  acc = croa - roa;
  label acc = "Cash flow less income, over assets";
  _l1_dltt = lag(dltt);
  if _e1 ne gvkey or _t1 ne fyear - 1 then _l1_dltt = .;
  _d3 = _l1_at;
  if _d3 then _q3 = _l1_dltt / _d3; else _q3 = .;
  _d4 = at;
  if _d4 then _q4 = dltt / _d4; else _q4 = .;
  lev = _q4 - _q3;
  label lev = "Change in long-term debt over assets";
  _l1_act = lag(act);
  if _e1 ne gvkey or _t1 ne fyear - 1 then _l1_act = .;
  _l1_lct = lag(lct);
  if _e1 ne gvkey or _t1 ne fyear - 1 then _l1_lct = .;
  _d5 = _l1_lct;
  if _d5 then _q5 = _l1_act / _d5; else _q5 = .;
  _d6 = lct;
  if _d6 then _q6 = act / _d6; else _q6 = .;
  liq = _q6 - _q5;
  label liq = "Change in the current ratio";
  eqis = coalesce(sstk, 0);
  label eqis = "Stock sold, zero where missing";
  _l1_sale = lag(sale);
  if _e1 ne gvkey or _t1 ne fyear - 1 then _l1_sale = .;
  _l1_cogs = lag(cogs);
  if _e1 ne gvkey or _t1 ne fyear - 1 then _l1_cogs = .;
  _d7 = _l1_sale;
  if _d7 then _q7 = (_l1_sale - _l1_cogs) / _d7; else _q7 = .;
  _d8 = sale;
  if _d8 then _q8 = (sale - cogs) / _d8; else _q8 = .;
  gm = _q8 - _q7;
  label gm = "Change in gross margin";
  _e2 = lag2(gvkey);
  _t2 = lag2(fyear);
  _l2_at = .;
  _c9 = lag(at);
  if _e1 = gvkey and _t1 = fyear - 2 then _l2_at = _c9;
  _c10 = lag2(at);
  if _e2 = gvkey and _t2 = fyear - 2 then _l2_at = _c10;
  _d11 = _l2_at;
  if _d11 then _q11 = _l1_sale / _d11; else _q11 = .;
  _d12 = _l1_at;
  if _d12 then _q12 = sale / _d12; else _q12 = .;
  aturn = _q12 - _q11;
  label aturn = "Change in asset turnover";
  _a13 = aturn;
  _b13 = 0;
  if missing(_a13) or missing(_b13) then _r13 = .; else _r13 = (_a13 > _b13);
  _a14 = gm;
  _b14 = 0;
  if missing(_a14) or missing(_b14) then _r14 = .; else _r14 = (_a14 > _b14);
  _a15 = eqis;
  _b15 = 0;
  if missing(_a15) or missing(_b15) then _r15 = .; else _r15 = (_a15 = _b15);
  _a16 = liq;
  _b16 = 0;
  if missing(_a16) or missing(_b16) then _r16 = .; else _r16 = (_a16 > _b16);
  _a17 = lev;
  _b17 = 0;
  if missing(_a17) or missing(_b17) then _r17 = .; else _r17 = (_a17 < _b17);
  _a18 = acc;
  _b18 = 0;
  if missing(_a18) or missing(_b18) then _r18 = .; else _r18 = (_a18 > _b18);
  _a19 = droa;
  _b19 = 0;
  if missing(_a19) or missing(_b19) then _r19 = .; else _r19 = (_a19 > _b19);
  _a20 = croa;
  _b20 = 0;
  if missing(_a20) or missing(_b20) then _r20 = .; else _r20 = (_a20 > _b20);
  _a21 = roa;
  _b21 = 0;
  if missing(_a21) or missing(_b21) then _r21 = .; else _r21 = (_a21 > _b21);
  f_score = _r21 + _r20 + _r19 + _r18 + _r17 + _r16 + _r15 + _r14 + _r13;
  label f_score = "Piotroski's F-score";
  drop _:;
run;
```

### R

```r
# Piotroski's F-score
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
    roa = ib / na_if(prev(at, fyear), 0),
    croa = oancf / na_if(prev(at, fyear), 0),
    droa = roa - prev(roa, fyear),
    acc = croa - roa,
    lev = dltt / na_if(at, 0) - prev(dltt, fyear) / na_if(prev(at, fyear), 0),
    liq = act / na_if(lct, 0) - prev(act, fyear) / na_if(prev(lct, fyear), 0),
    eqis = coalesce(sstk, 0),
    gm = (sale - cogs) / na_if(sale, 0) - (prev(sale, fyear) - prev(cogs, fyear)) / na_if(prev(sale, fyear), 0),
    aturn = sale / na_if(prev(at, fyear), 0) - prev(sale, fyear) / na_if(prev(at, fyear, 2), 0),
    f_score = as.numeric(roa > 0) + as.numeric(croa > 0) + as.numeric(droa > 0) + as.numeric(acc > 0) + as.numeric(lev < 0) + as.numeric(liq > 0) + as.numeric(eqis == 0) + as.numeric(gm > 0) + as.numeric(aturn > 0)
  ) |>
  ungroup()
```

### Python

```python
# Piotroski's F-score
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

df["roa"] = df["ib"] / prev("at").where(lambda s: s != 0)
df["croa"] = df["oancf"] / prev("at").where(lambda s: s != 0)
df["droa"] = df["roa"] - prev("roa")
df["acc"] = df["croa"] - df["roa"]
df["lev"] = df["dltt"] / df["at"].where(lambda s: s != 0) - prev("dltt") / prev("at").where(lambda s: s != 0)
df["liq"] = df["act"] / df["lct"].where(lambda s: s != 0) - prev("act") / prev("lct").where(lambda s: s != 0)
df["eqis"] = df["sstk"].fillna(0)
df["gm"] = (df["sale"] - df["cogs"]) / df["sale"].where(lambda s: s != 0) - (prev("sale") - prev("cogs")) / prev("sale").where(lambda s: s != 0)
df["aturn"] = df["sale"] / prev("at").where(lambda s: s != 0) - prev("sale") / prev("at", 2).where(lambda s: s != 0)
df["f_score"] = (df["roa"] - 0).pipe(lambda d: (d > 0).astype(float).where(d.notna())) + (df["croa"] - 0).pipe(lambda d: (d > 0).astype(float).where(d.notna())) + (df["droa"] - 0).pipe(lambda d: (d > 0).astype(float).where(d.notna())) + (df["acc"] - 0).pipe(lambda d: (d > 0).astype(float).where(d.notna())) + (df["lev"] - 0).pipe(lambda d: (d < 0).astype(float).where(d.notna())) + (df["liq"] - 0).pipe(lambda d: (d > 0).astype(float).where(d.notna())) + (df["eqis"] - 0).pipe(lambda d: (d == 0).astype(float).where(d.notna())) + (df["gm"] - 0).pipe(lambda d: (d > 0).astype(float).where(d.notna())) + (df["aturn"] - 0).pipe(lambda d: (d > 0).astype(float).where(d.notna()))
```

### SQL

```sql
-- Piotroski's F-score
-- From Compustat Fundamentals Annual. Written by frds Measures.
-- The standard records: industrial format, standardised, domestic, consolidated.
with records as (
  select *
  from funda
  where "indfmt" = 'INDL' and "datafmt" = 'STD' and "popsrc" = 'D' and "consol" = 'C'
  qualify row_number() over (partition by "gvkey", "fyear" order by "datadate" desc) = 1
),
     step1 as (
  select *, "ib" / nullif(first_value("at") over back1, 0) as "roa"
  from records
  window back1 as (partition by "gvkey" order by "fyear" range between 1 preceding and 1 preceding)
),
     step2 as (
  select *, "oancf" / nullif(first_value("at") over back1, 0) as "croa"
  from step1
  window back1 as (partition by "gvkey" order by "fyear" range between 1 preceding and 1 preceding)
),
     step3 as (
  select *, "roa" - first_value("roa") over back1 as "droa"
  from step2
  window back1 as (partition by "gvkey" order by "fyear" range between 1 preceding and 1 preceding)
),
     step4 as (
  select *, "croa" - "roa" as "acc"
  from step3
),
     step5 as (
  select *, "dltt" / nullif("at", 0) - first_value("dltt") over back1 / nullif(first_value("at") over back1, 0) as "lev"
  from step4
  window back1 as (partition by "gvkey" order by "fyear" range between 1 preceding and 1 preceding)
),
     step6 as (
  select *, "act" / nullif("lct", 0) - first_value("act") over back1 / nullif(first_value("lct") over back1, 0) as "liq"
  from step5
  window back1 as (partition by "gvkey" order by "fyear" range between 1 preceding and 1 preceding)
),
     step7 as (
  select *, coalesce("sstk", 0) as "eqis"
  from step6
),
     step8 as (
  select *, ("sale" - "cogs") / nullif("sale", 0) - (first_value("sale") over back1 - first_value("cogs") over back1) / nullif(first_value("sale") over back1, 0) as "gm"
  from step7
  window back1 as (partition by "gvkey" order by "fyear" range between 1 preceding and 1 preceding)
),
     step9 as (
  select *, "sale" / nullif(first_value("at") over back1, 0) - first_value("sale") over back1 / nullif(first_value("at") over back2, 0) as "aturn"
  from step8
  window back1 as (partition by "gvkey" order by "fyear" range between 1 preceding and 1 preceding), back2 as (partition by "gvkey" order by "fyear" range between 2 preceding and 2 preceding)
)
select *, cast("roa" > 0 as integer) + cast("croa" > 0 as integer) + cast("droa" > 0 as integer) + cast("acc" > 0 as integer) + cast("lev" < 0 as integer) + cast("liq" > 0 as integer) + cast("eqis" = 0 as integer) + cast("gm" > 0 as integer) + cast("aturn" > 0 as integer) as "f_score"
from step9
```

## References

- [piotroski2000] Piotroski (2000). Value Investing: The Use of Historical Financial Statement Information to Separate Winners from Losers. *Journal of Accounting Research*. doi:10.2307/2672906
