---
id: o_score
name: Ohlson's O-score
area: Distress
table: compustat.funda
fields: [at, lt, act, lct, ib, fopt, oancf, gvkey, fyear]
aliases: [oscore, ohlson, ohlson_o]
summary: A weighted sum of nine measures of size, leverage, liquidity and earnings that is higher for firms nearer to bankruptcy.
choices: [Definition]
---

## Definition

$$
\mathbf{o\_score} = -1.32 - 0.407 \times \mathit{size} + 6.03 \times \mathit{tlta} - 1.43 \times \mathit{wcta} + 0.076 \times \mathit{clca} - 1.72 \times \mathit{oeneg} - 2.37 \times \mathit{nita} - 1.83 \times \mathit{futl} + 0.285 \times \mathit{intwo} - 0.521 \times \mathit{chin}
$$

where

- Size: the logarithm of total assets: $\mathbf{size} = \ln\left(\mathit{at}\right)$
- Liabilities over assets: $\mathbf{tlta} = \frac{\mathit{lt}}{\mathit{at}}$
- Working capital over assets: $\mathbf{wcta} = \frac{\mathit{act} - \mathit{lct}}{\mathit{at}}$
- Current liabilities over current assets: $\mathbf{clca} = \frac{\mathit{lct}}{\mathit{act}}$
- One where liabilities are more than assets: $\mathbf{oeneg} = \mathbf{1}\left[\mathit{lt} > \mathit{at}\right]$
- Income over assets: $\mathbf{nita} = \frac{\mathit{ib}}{\mathit{at}}$
- Funds from operations over liabilities: $\mathbf{futl} = \frac{\left(\mathit{fopt}\;\text{or}\;\mathit{oancf}\;\text{if missing}\right)}{\mathit{lt}}$
- One where income was negative in both of the last two years: $\mathbf{intwo} = \mathbf{1}\left[\mathit{ib} < 0\right] \times \mathbf{1}\left[\mathit{ib}_{t-1} < 0\right]$
- Change in income, scaled: $\mathbf{chin} = \frac{\mathit{ib} - \mathit{ib}_{t-1}}{\left|\mathit{ib}\right| + \left|\mathit{ib}_{t-1}\right|}$

## Variants in the literature

| Source | Definition | Where |
|---|---|---|
| [common] | As defined above | — |
| [code:openap] | Differs: Assets over a GNP price index; the loss term is one where the two years' income adds up to less than zero, not where each is negative; then made into one for the highest tenth of the month and zero for the lowest seven; missing for SIC codes 4000 to 4999 and above 5999. | Signals/LegacyStataCode/Predictors/OScore.do |
| [code:jkp] | Differs: Debt over assets in the place of liabilities over assets; pretax income plus depreciation for funds from operations; net income; assets as reported, as here. | GlobalFactors/char_macros.sas (ohlson_o) |

## Notes

- Ohlson takes size as the logarithm of total assets over a price index. No price index is in the file, so assets are as reported here, which moves the score by an amount that changes with the price level: compare firms within a year, or deflate assets first.
- Funds from operations are Compustat's item where it is there, and operating cash flow where it is not, as in one of the codes read against. The item has no value in recent years.
- The two published codes read differ from each other and from this: see each. The weights are the same in both, but for the last, 0.521 in one and 0.52 in the other.
- Made for industrial firms: papers leave out financial firms and utilities.

## Code

Follows: [common]

### Stata

```stata
* Ohlson's O-score
* From Compustat Fundamentals Annual. Written by frds Measures.
* The standard records: industrial format, standardised, domestic, consolidated.
keep if indfmt == "INDL" & datafmt == "STD" & popsrc == "D" & consol == "C"
* A firm that changed its fiscal year end has two records in one fiscal year: the later is kept.
bysort gvkey fyear (datadate): keep if _n == _N
egen long _firm = group(gvkey)
xtset _firm fyear
gen double size = ln(at)
label variable size "Size: the logarithm of total assets"
gen double tlta = lt / at
label variable tlta "Liabilities over assets"
gen double wcta = (act - lct) / at
label variable wcta "Working capital over assets"
gen double clca = lct / act
label variable clca "Current liabilities over current assets"
gen double oeneg = cond(missing(lt, at), ., lt > at)
label variable oeneg "One where liabilities are more than assets"
gen double nita = ib / at
label variable nita "Income over assets"
gen double futl = cond(missing(fopt), oancf, fopt) / lt
label variable futl "Funds from operations over liabilities"
gen double intwo = cond(missing(ib, 0), ., ib < 0) * cond(missing(L.ib, 0), ., L.ib < 0)
label variable intwo "One where income was negative in both of the last two years"
gen double chin = (ib - L.ib) / (abs(ib) + abs(L.ib))
label variable chin "Change in income, scaled"
gen double o_score = -1.32 - 0.407 * size + 6.03 * tlta - 1.43 * wcta + 0.076 * clca - 1.72 * oeneg - 2.37 * nita - 1.83 * futl + 0.285 * intwo - 0.521 * chin
label variable o_score "Ohlson's O-score"
drop _firm
```

### SAS

```sas
/* Ohlson's O-score */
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
  _x1 = at;
  if _x1 > 0 then _g1 = log(_x1); else _g1 = .;
  size = _g1;
  label size = "Size: the logarithm of total assets";
  _d2 = at;
  if _d2 then tlta = lt / _d2; else tlta = .;
  label tlta = "Liabilities over assets";
  _d3 = at;
  if _d3 then wcta = (act - lct) / _d3; else wcta = .;
  label wcta = "Working capital over assets";
  _d4 = act;
  if _d4 then clca = lct / _d4; else clca = .;
  label clca = "Current liabilities over current assets";
  _a5 = lt;
  _b5 = at;
  if missing(_a5) or missing(_b5) then _r5 = .; else _r5 = (_a5 > _b5);
  oeneg = _r5;
  label oeneg = "One where liabilities are more than assets";
  _d6 = at;
  if _d6 then nita = ib / _d6; else nita = .;
  label nita = "Income over assets";
  _d7 = lt;
  if _d7 then futl = coalesce(fopt, oancf) / _d7; else futl = .;
  label futl = "Funds from operations over liabilities";
  _e1 = lag(gvkey);
  _t1 = lag(fyear);
  _l1_ib = lag(ib);
  if _e1 ne gvkey or _t1 ne fyear - 1 then _l1_ib = .;
  _a8 = _l1_ib;
  _b8 = 0;
  if missing(_a8) or missing(_b8) then _r8 = .; else _r8 = (_a8 < _b8);
  _a9 = ib;
  _b9 = 0;
  if missing(_a9) or missing(_b9) then _r9 = .; else _r9 = (_a9 < _b9);
  intwo = _r9 * _r8;
  label intwo = "One where income was negative in both of the last two years";
  _d10 = abs(ib) + abs(_l1_ib);
  if _d10 then chin = (ib - _l1_ib) / _d10; else chin = .;
  label chin = "Change in income, scaled";
  o_score = -1.32 - 0.407 * size + 6.03 * tlta - 1.43 * wcta + 0.076 * clca - 1.72 * oeneg - 2.37 * nita - 1.83 * futl + 0.285 * intwo - 0.521 * chin;
  label o_score = "Ohlson's O-score";
  drop _:;
run;
```

### R

```r
# Ohlson's O-score
# From Compustat Fundamentals Annual. Written by frds Measures.
library(dplyr)
# The standard records: industrial format, standardised, domestic, consolidated.
df <- df |> filter(indfmt == "INDL", datafmt == "STD", popsrc == "D", consol == "C")

# Zero and less have no logarithm.
positive <- function(x) if_else(x > 0, x, NA)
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
    size = log(positive(at)),
    tlta = lt / na_if(at, 0),
    wcta = (act - lct) / na_if(at, 0),
    clca = lct / na_if(act, 0),
    oeneg = as.numeric(lt > at),
    nita = ib / na_if(at, 0),
    futl = coalesce(fopt, oancf) / na_if(lt, 0),
    intwo = as.numeric(ib < 0) * as.numeric(prev(ib, fyear) < 0),
    chin = (ib - prev(ib, fyear)) / na_if(abs(ib) + abs(prev(ib, fyear)), 0),
    o_score = -1.32 - 0.407 * size + 6.03 * tlta - 1.43 * wcta + 0.076 * clca - 1.72 * oeneg - 2.37 * nita - 1.83 * futl + 0.285 * intwo - 0.521 * chin
  ) |>
  ungroup()
```

### Python

```python
# Ohlson's O-score
# From Compustat Fundamentals Annual. Written by frds Measures.
import numpy as np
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

df["size"] = np.log(df["at"].where(lambda s: s > 0))
df["tlta"] = df["lt"] / df["at"].where(lambda s: s != 0)
df["wcta"] = (df["act"] - df["lct"]) / df["at"].where(lambda s: s != 0)
df["clca"] = df["lct"] / df["act"].where(lambda s: s != 0)
df["oeneg"] = (df["lt"] - df["at"]).pipe(lambda d: (d > 0).astype(float).where(d.notna()))
df["nita"] = df["ib"] / df["at"].where(lambda s: s != 0)
df["futl"] = df["fopt"].fillna(df["oancf"]) / df["lt"].where(lambda s: s != 0)
df["intwo"] = (df["ib"] - 0).pipe(lambda d: (d < 0).astype(float).where(d.notna())) * (prev("ib") - 0).pipe(lambda d: (d < 0).astype(float).where(d.notna()))
df["chin"] = (df["ib"] - prev("ib")) / (df["ib"].abs() + prev("ib").abs()).where(lambda s: s != 0)
df["o_score"] = -1.32 - 0.407 * df["size"] + 6.03 * df["tlta"] - 1.43 * df["wcta"] + 0.076 * df["clca"] - 1.72 * df["oeneg"] - 2.37 * df["nita"] - 1.83 * df["futl"] + 0.285 * df["intwo"] - 0.521 * df["chin"]
```

### SQL

```sql
-- Ohlson's O-score
-- From Compustat Fundamentals Annual. Written by frds Measures.
-- The standard records: industrial format, standardised, domestic, consolidated.
with records as (
  select *
  from funda
  where "indfmt" = 'INDL' and "datafmt" = 'STD' and "popsrc" = 'D' and "consol" = 'C'
  qualify row_number() over (partition by "gvkey", "fyear" order by "datadate" desc) = 1
),
     step1 as (
  select *, (case when "at" > 0 then ln("at") end) as "size"
  from records
),
     step2 as (
  select *, "lt" / nullif("at", 0) as "tlta"
  from step1
),
     step3 as (
  select *, ("act" - "lct") / nullif("at", 0) as "wcta"
  from step2
),
     step4 as (
  select *, "lct" / nullif("act", 0) as "clca"
  from step3
),
     step5 as (
  select *, cast("lt" > "at" as integer) as "oeneg"
  from step4
),
     step6 as (
  select *, "ib" / nullif("at", 0) as "nita"
  from step5
),
     step7 as (
  select *, coalesce("fopt", "oancf") / nullif("lt", 0) as "futl"
  from step6
),
     step8 as (
  select *, cast("ib" < 0 as integer) * cast(first_value("ib") over back1 < 0 as integer) as "intwo"
  from step7
  window back1 as (partition by "gvkey" order by "fyear" range between 1 preceding and 1 preceding)
),
     step9 as (
  select *, ("ib" - first_value("ib") over back1) / nullif(abs("ib") + abs(first_value("ib") over back1), 0) as "chin"
  from step8
  window back1 as (partition by "gvkey" order by "fyear" range between 1 preceding and 1 preceding)
)
select *, -1.32 - 0.407 * "size" + 6.03 * "tlta" - 1.43 * "wcta" + 0.076 * "clca" - 1.72 * "oeneg" - 2.37 * "nita" - 1.83 * "futl" + 0.285 * "intwo" - 0.521 * "chin" as "o_score"
from step9
```

## References

- [ohlson1980] Ohlson (1980). Financial Ratios and the Probabilistic Prediction of Bankruptcy. *Journal of Accounting Research*. doi:10.2307/2490395
