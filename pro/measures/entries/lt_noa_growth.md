---
id: lt_noa_growth
name: Growth in long-term net operating assets
area: Investment
table: compustat.funda
fields: [rect, invt, ppent, aco, intan, ao, ap, lco, lo, dp, at, gvkey, fyear]
aliases: [grltnoa, lnoa_gr1a]
summary: "The growth in net operating assets that is not accruals: the change in net operating assets over assets, less the year's working capital accruals over average assets."
choices: [Definition]
---

## Definition

$$
\mathbf{lt\_noa\_growth} = \dfrac{\mathit{noa\_op}}{\mathit{at}} - \dfrac{\mathit{noa\_op}_{t-1}}{\mathit{at}_{t-1}} - \dfrac{\mathit{accr}}{\dfrac{\mathit{at} + \mathit{at}_{t-1}}{2}}
$$

where

- Net operating assets: $\mathbf{noa\_op} = \mathit{rect} + \mathit{invt} + \mathit{ppent} + \mathit{aco} + \mathit{intan} + \mathit{ao} - \mathit{ap} - \mathit{lco} - \mathit{lo}$
- Working capital accruals: $\mathbf{accr} = \mathit{rect} - \mathit{rect}_{t-1} + \mathit{invt} - \mathit{invt}_{t-1} + \mathit{aco} - \mathit{aco}_{t-1} - \left(\mathit{ap} - \mathit{ap}_{t-1} + \mathit{lco} - \mathit{lco}_{t-1}\right) - \mathit{dp}$

## Variants in the literature

| Source | Definition | Where |
|---|---|---|
| [common] | As defined above | — |
| [code:openap] | The same formula: That code's data first takes as zero, where missing: receivables, inventory, other current assets, intangibles, other assets, accounts payable, other liabilities and depreciation. | Signals/LegacyStataCode/Predictors/GrLTNOA.do |
| [code:jkp] | Differs: The change in net property, intangibles and other assets less other liabilities plus depreciation, over the sum of the two years' assets. | GlobalFactors/accounting_chars.sas (lnoa_x, lnoa_gr1a) |

## Notes

- Net operating assets here are receivables, inventory, other current assets, net property, plant and equipment, intangibles and other assets, less accounts payable and other liabilities.

## Code

Follows: [common]

### Stata

```stata
* Growth in long-term net operating assets
* From Compustat Fundamentals Annual. Written by frds Measures.
* The standard records: industrial format, standardised, domestic, consolidated.
keep if indfmt == "INDL" & datafmt == "STD" & popsrc == "D" & consol == "C"
* A firm that changed its fiscal year end has two records in one fiscal year: the later is kept.
bysort gvkey fyear (datadate): keep if _n == _N
egen long _firm = group(gvkey)
xtset _firm fyear
gen double noa_op = rect + invt + ppent + aco + intan + ao - ap - lco - lo
label variable noa_op "Net operating assets"
gen double accr = rect - L.rect + invt - L.invt + aco - L.aco - (ap - L.ap + lco - L.lco) - dp
label variable accr "Working capital accruals"
gen double lt_noa_growth = noa_op / at - L.noa_op / L.at - accr / ((at + L.at) / 2)
label variable lt_noa_growth "Growth in long-term net operating assets"
drop _firm
```

### SAS

```sas
/* Growth in long-term net operating assets */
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
  noa_op = rect + invt + ppent + aco + intan + ao - ap - lco - lo;
  label noa_op = "Net operating assets";
  _e1 = lag(gvkey);
  _t1 = lag(fyear);
  _l1_rect = lag(rect);
  if _e1 ne gvkey or _t1 ne fyear - 1 then _l1_rect = .;
  _l1_invt = lag(invt);
  if _e1 ne gvkey or _t1 ne fyear - 1 then _l1_invt = .;
  _l1_aco = lag(aco);
  if _e1 ne gvkey or _t1 ne fyear - 1 then _l1_aco = .;
  _l1_ap = lag(ap);
  if _e1 ne gvkey or _t1 ne fyear - 1 then _l1_ap = .;
  _l1_lco = lag(lco);
  if _e1 ne gvkey or _t1 ne fyear - 1 then _l1_lco = .;
  accr = rect - _l1_rect + invt - _l1_invt + aco - _l1_aco - (ap - _l1_ap + lco - _l1_lco) - dp;
  label accr = "Working capital accruals";
  _l1_noa_op = lag(noa_op);
  if _e1 ne gvkey or _t1 ne fyear - 1 then _l1_noa_op = .;
  _l1_at = lag(at);
  if _e1 ne gvkey or _t1 ne fyear - 1 then _l1_at = .;
  _d1 = (at + _l1_at) / 2;
  if _d1 then _q1 = accr / _d1; else _q1 = .;
  _d2 = _l1_at;
  if _d2 then _q2 = _l1_noa_op / _d2; else _q2 = .;
  _d3 = at;
  if _d3 then _q3 = noa_op / _d3; else _q3 = .;
  lt_noa_growth = _q3 - _q2 - _q1;
  label lt_noa_growth = "Growth in long-term net operating assets";
  drop _:;
run;
```

### R

```r
# Growth in long-term net operating assets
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
    noa_op = rect + invt + ppent + aco + intan + ao - ap - lco - lo,
    accr = rect - prev(rect, fyear) + invt - prev(invt, fyear) + aco - prev(aco, fyear) - (ap - prev(ap, fyear) + lco - prev(lco, fyear)) - dp,
    lt_noa_growth = noa_op / na_if(at, 0) - prev(noa_op, fyear) / na_if(prev(at, fyear), 0) - accr / na_if((at + prev(at, fyear)) / 2, 0)
  ) |>
  ungroup()
```

### Python

```python
# Growth in long-term net operating assets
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

df["noa_op"] = df["rect"] + df["invt"] + df["ppent"] + df["aco"] + df["intan"] + df["ao"] - df["ap"] - df["lco"] - df["lo"]
df["accr"] = df["rect"] - prev("rect") + df["invt"] - prev("invt") + df["aco"] - prev("aco") - (df["ap"] - prev("ap") + df["lco"] - prev("lco")) - df["dp"]
df["lt_noa_growth"] = df["noa_op"] / df["at"].where(lambda s: s != 0) - prev("noa_op") / prev("at").where(lambda s: s != 0) - df["accr"] / ((df["at"] + prev("at")) / 2).where(lambda s: s != 0)
```

### SQL

```sql
-- Growth in long-term net operating assets
-- From Compustat Fundamentals Annual. Written by frds Measures.
-- The standard records: industrial format, standardised, domestic, consolidated.
with records as (
  select *
  from funda
  where "indfmt" = 'INDL' and "datafmt" = 'STD' and "popsrc" = 'D' and "consol" = 'C'
  qualify row_number() over (partition by "gvkey", "fyear" order by "datadate" desc) = 1
),
     step1 as (
  select *, "rect" + "invt" + "ppent" + "aco" + "intan" + "ao" - "ap" - "lco" - "lo" as "noa_op"
  from records
),
     step2 as (
  select *, "rect" - first_value("rect") over back1 + "invt" - first_value("invt") over back1 + "aco" - first_value("aco") over back1 - ("ap" - first_value("ap") over back1 + "lco" - first_value("lco") over back1) - "dp" as "accr"
  from step1
  window back1 as (partition by "gvkey" order by "fyear" range between 1 preceding and 1 preceding)
)
select *, "noa_op" / nullif("at", 0) - first_value("noa_op") over back1 / nullif(first_value("at") over back1, 0) - "accr" / nullif(("at" + first_value("at") over back1) / 2, 0) as "lt_noa_growth"
from step2
window back1 as (partition by "gvkey" order by "fyear" range between 1 preceding and 1 preceding)
```

## References

- [fairfield2003] Fairfield, Whisenant and Yohn (2003). Accrued Earnings and Growth: Implications for Future Profitability and Market Mispricing. *The Accounting Review*. doi:10.2308/accr.2003.78.1.353
