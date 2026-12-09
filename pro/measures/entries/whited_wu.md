---
id: whited_wu
name: Whited-Wu index
area: Financial constraints
table: compustat.funda
fields: [sich, sale, ib, dp, at, dvpsx_c, dltt, gvkey, fyear]
aliases: [ww, wwindex, ww_index, whitedwu]
summary: A weighted sum of cash flow, a dividend indicator, long-term debt, size, and the sales growth of the industry and of the firm, that is higher for firms that look more financially constrained.
choices: [Definition]
---

## Definition

$$
\mathbf{whited\_wu} = -0.091 \times \mathit{cf} - 0.062 \times \mathit{divpos} + 0.021 \times \mathit{tltd} - 0.044 \times \mathit{lnta} + 0.102 \times \mathit{isg} - 0.035 \times \mathit{sg}
$$

where

- The industry's sales: all firms of the same three-digit SIC code in the year: $\mathbf{ind\_sale} = \sum_{\text{same }\left\lfloor \frac{\mathit{sich}}{10} \right\rfloor,\ t} \mathit{sale}$
- Cash flow over assets: $\mathbf{cf} = \frac{\mathit{ib} + \mathit{dp}}{4 \times \mathit{at}}$
- One where the firm pays a dividend: $\mathbf{divpos} = \left(\mathbf{1}\left[\mathit{dvpsx\_c} > 0\right]\;\text{or}\;0\;\text{if missing}\right)$
- Long-term debt over assets: $\mathbf{tltd} = \frac{\mathit{dltt}}{\mathit{at}}$
- The logarithm of assets: $\mathbf{lnta} = \ln\left(\mathit{at}\right)$
- The industry's sales growth: $\mathbf{isg} = \frac{\frac{\mathit{ind\_sale}}{\mathit{ind\_sale}_{t-1}} - 1}{4}$
- The firm's sales growth: $\mathbf{sg} = \frac{\frac{\mathit{sale}}{\mathit{sale}_{t-1}} - 1}{4}$

## Variants in the literature

| Source | Definition | Where |
|---|---|---|
| [common] | As defined above | — |
| [common-annual] | Annual flows as they are: $\mathbf{whited\_wu\_annual} = -0.091 \times \mathit{cf} - 0.062 \times \mathit{divpos} + 0.021 \times \mathit{tltd} - 0.044 \times \mathit{lnta} + 0.102 \times \mathit{isg} - 0.035 \times \mathit{sg}$, where $\mathbf{ind\_sale} = \sum_{\text{same }\left\lfloor \frac{\mathit{sich}}{10} \right\rfloor,\ t} \mathit{sale}$, $\mathbf{cf} = \frac{\mathit{ib} + \mathit{dp}}{\mathit{at}}$, $\mathbf{divpos} = \left(\mathbf{1}\left[\mathit{dvpsx\_c} > 0\right]\;\text{or}\;0\;\text{if missing}\right)$, $\mathbf{tltd} = \frac{\mathit{dltt}}{\mathit{at}}$, $\mathbf{lnta} = \ln\left(\mathit{at}\right)$, $\mathbf{isg} = \frac{\mathit{ind\_sale}}{\mathit{ind\_sale}_{t-1}} - 1$, $\mathbf{sg} = \frac{\mathit{sale}}{\mathit{sale}_{t-1}} - 1$ | — |
| [code:openap] | The same formula: The industry is CRSP's three-digit SIC code, and its sales are summed over the firms of that code's monthly panel, which are those matched to CRSP. That code's data first takes missing depreciation as zero. | Signals/LegacyStataCode/Placebos/WW.do |

## Notes

- Whited and Wu estimate the index on quarterly data. The code read against applies it to annual data by dividing the annual flows (cash flow and the two growth rates) by four: the standard here. The variant leaves them as they are in the year.
- The industry is the three-digit SIC code of Compustat's historical SIC code (sich), and its sales are the sum over the firms of the file in the fiscal year, after the standard records are kept. A file that is a sample of firms gives a sample's industry sales.
- The historical SIC code starts in 1987 and is missing for some firms after: the index is missing for them. Fill it from the header SIC code first if the sample needs those firms.
- The industry's growth is from the firm's own last year: its industry's sales then over its industry's sales now.

## Code

Follows: [common]

### Stata

```stata
* Whited-Wu index
* From Compustat Fundamentals Annual. Written by frds Measures.
* The standard records: industrial format, standardised, domestic, consolidated.
keep if indfmt == "INDL" & datafmt == "STD" & popsrc == "D" & consol == "C"
* A firm that changed its fiscal year end has two records in one fiscal year: the later is kept.
bysort gvkey fyear (datadate): keep if _n == _N
* The sum over the records of the same group and year; missing where the group is, or none has a value.
gen double _group = floor(sich / 10)
gen double _of = sale
bysort _group fyear: egen double ind_sale = total(_of)
by _group fyear: egen long _have = count(_of)
replace ind_sale = . if missing(_group) | _have == 0
drop _group _of _have
label variable ind_sale "The industry's sales: all firms of the same three-digit SIC code in the year"
egen long _firm = group(gvkey)
xtset _firm fyear
gen double cf = (ib + dp) / (4 * at)
label variable cf "Cash flow over assets"
gen double divpos = cond(missing(cond(missing(dvpsx_c, 0), ., dvpsx_c > 0)), 0, cond(missing(dvpsx_c, 0), ., dvpsx_c > 0))
label variable divpos "One where the firm pays a dividend"
gen double tltd = dltt / at
label variable tltd "Long-term debt over assets"
gen double lnta = ln(at)
label variable lnta "The logarithm of assets"
gen double isg = (ind_sale / L.ind_sale - 1) / 4
label variable isg "The industry's sales growth"
gen double sg = (sale / L.sale - 1) / 4
label variable sg "The firm's sales growth"
gen double whited_wu = -0.091 * cf - 0.062 * divpos + 0.021 * tltd - 0.044 * lnta + 0.102 * isg - 0.035 * sg
label variable whited_wu "Whited-Wu index"
drop _firm
```

### SAS

```sas
/* Whited-Wu index */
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
/* The sum over the records of the same group and year; missing where the group is, or none has a value. */
data funda;
  set funda;
  _group = floor(sich / 10);
  _of = sale;
run;
proc sql;
  create table _sums as select _group, fyear, sum(_of) as ind_sale from funda where _group is not null group by _group, fyear;
  create table _joined as select a.*, b.ind_sale from funda as a left join _sums as b on a._group = b._group and a.fyear = b.fyear;
quit;
data funda;
  set _joined;
  drop _:;
  label ind_sale = "The industry's sales: all firms of the same three-digit SIC code in the year";
run;
proc sort data=funda;
  by gvkey fyear;
run;
data funda;
  set funda;
  _d2 = 4 * at;
  if _d2 then cf = (ib + dp) / _d2; else cf = .;
  label cf = "Cash flow over assets";
  _a3 = dvpsx_c;
  _b3 = 0;
  if missing(_a3) or missing(_b3) then _r3 = .; else _r3 = (_a3 > _b3);
  divpos = coalesce(_r3, 0);
  label divpos = "One where the firm pays a dividend";
  _d4 = at;
  if _d4 then tltd = dltt / _d4; else tltd = .;
  label tltd = "Long-term debt over assets";
  _x5 = at;
  if _x5 > 0 then _g5 = log(_x5); else _g5 = .;
  lnta = _g5;
  label lnta = "The logarithm of assets";
  _e1 = lag(gvkey);
  _t1 = lag(fyear);
  _l1_ind_sale = lag(ind_sale);
  if _e1 ne gvkey or _t1 ne fyear - 1 then _l1_ind_sale = .;
  _d6 = _l1_ind_sale;
  if _d6 then _q6 = ind_sale / _d6; else _q6 = .;
  isg = (_q6 - 1) / 4;
  label isg = "The industry's sales growth";
  _l1_sale = lag(sale);
  if _e1 ne gvkey or _t1 ne fyear - 1 then _l1_sale = .;
  _d7 = _l1_sale;
  if _d7 then _q7 = sale / _d7; else _q7 = .;
  sg = (_q7 - 1) / 4;
  label sg = "The firm's sales growth";
  whited_wu = -0.091 * cf - 0.062 * divpos + 0.021 * tltd - 0.044 * lnta + 0.102 * isg - 0.035 * sg;
  label whited_wu = "Whited-Wu index";
  drop _:;
run;
```

### R

```r
# Whited-Wu index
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
# The sum over the records of the same group and year; missing where the group is, or none has a value.
df <- df |>
  group_by(.group = floor(sich / 10), fyear) |>
  mutate(ind_sale = if (all(is.na(sale))) NA_real_ else sum(sale, na.rm = TRUE)) |>
  ungroup() |>
  mutate(ind_sale = if_else(is.na(.group), NA_real_, ind_sale)) |>
  select(-.group)
df <- df |>
  group_by(gvkey) |>
  mutate(
    cf = (ib + dp) / na_if(4 * at, 0),
    divpos = coalesce(as.numeric(dvpsx_c > 0), 0),
    tltd = dltt / na_if(at, 0),
    lnta = log(positive(at)),
    isg = (ind_sale / na_if(prev(ind_sale, fyear), 0) - 1) / 4,
    sg = (sale / na_if(prev(sale, fyear), 0) - 1) / 4,
    whited_wu = -0.091 * cf - 0.062 * divpos + 0.021 * tltd - 0.044 * lnta + 0.102 * isg - 0.035 * sg
  ) |>
  ungroup()
```

### Python

```python
# Whited-Wu index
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

# The sum over the records of the same group and year; missing where the group is, or none has a value.
df["ind_sale"] = (df["sale"]).groupby([np.floor(df["sich"] / 10), df["fyear"]]).transform("sum", min_count=1)
df["cf"] = (df["ib"] + df["dp"]) / (4 * df["at"]).where(lambda s: s != 0)
df["divpos"] = (df["dvpsx_c"] - 0).pipe(lambda d: (d > 0).astype(float).where(d.notna())).fillna(0)
df["tltd"] = df["dltt"] / df["at"].where(lambda s: s != 0)
df["lnta"] = np.log(df["at"].where(lambda s: s > 0))
df["isg"] = (df["ind_sale"] / prev("ind_sale").where(lambda s: s != 0) - 1) / 4
df["sg"] = (df["sale"] / prev("sale").where(lambda s: s != 0) - 1) / 4
df["whited_wu"] = -0.091 * df["cf"] - 0.062 * df["divpos"] + 0.021 * df["tltd"] - 0.044 * df["lnta"] + 0.102 * df["isg"] - 0.035 * df["sg"]
```

### SQL

```sql
-- Whited-Wu index
-- From Compustat Fundamentals Annual. Written by frds Measures.
-- The standard records: industrial format, standardised, domestic, consolidated.
with records as (
  select *
  from funda
  where "indfmt" = 'INDL' and "datafmt" = 'STD' and "popsrc" = 'D' and "consol" = 'C'
  qualify row_number() over (partition by "gvkey", "fyear" order by "datadate" desc) = 1
),
     step1 as (
  select *, case when floor("sich" / 10) is not null then sum("sale") over (partition by floor("sich" / 10), "fyear") end as "ind_sale"
  from records
),
     step2 as (
  select *, ("ib" + "dp") / nullif(4 * "at", 0) as "cf"
  from step1
),
     step3 as (
  select *, coalesce(cast("dvpsx_c" > 0 as integer), 0) as "divpos"
  from step2
),
     step4 as (
  select *, "dltt" / nullif("at", 0) as "tltd"
  from step3
),
     step5 as (
  select *, (case when "at" > 0 then ln("at") end) as "lnta"
  from step4
),
     step6 as (
  select *, ("ind_sale" / nullif(first_value("ind_sale") over back1, 0) - 1) / 4 as "isg"
  from step5
  window back1 as (partition by "gvkey" order by "fyear" range between 1 preceding and 1 preceding)
),
     step7 as (
  select *, ("sale" / nullif(first_value("sale") over back1, 0) - 1) / 4 as "sg"
  from step6
  window back1 as (partition by "gvkey" order by "fyear" range between 1 preceding and 1 preceding)
)
select *, -0.091 * "cf" - 0.062 * "divpos" + 0.021 * "tltd" - 0.044 * "lnta" + 0.102 * "isg" - 0.035 * "sg" as "whited_wu"
from step7
```

## References

- [whited2006] Whited and Wu (2006). Financial Constraints Risk. *Review of Financial Studies*. doi:10.1093/rfs/hhj012
