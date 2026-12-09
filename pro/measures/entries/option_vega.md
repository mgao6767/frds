---
id: option_vega
name: Option vega (risk-taking incentive)
area: Executive incentives
table: execucomp.awards
fields: [co_per_rol, year, opts_unex_exer, opts_unex_unexer, expric, exdate, prccf, fyenddt, sigma, divyield, rf]
aliases: [vega, risk_incentive, opt_vega]
summary: "The change in the value of an executive's options for a 0.01 change in the annual volatility of the stock's return, in thousands of dollars: the sum over the options held of their Black-Scholes sensitivity to volatility."
choices: [Definition]
range: { min: 0 }
---

## Definition

1. The file has one row for each grant of options an executive still holds at the fiscal year's end, with its exercise price and expiry date, from fiscal 2006 on. Four things it has not are merged in first, by firm and year: the date of the fiscal year's end (fyenddt), the stock's annual volatility (sigma), its dividend yield (divyield) and a risk-free rate (rf), each as a fraction.
2. For each grant, the time to expiry is the days from the fiscal year's end to the expiry date, over 365. The Black-Scholes value of a call on a stock that pays dividends gives Z = (ln(price / exercise price) + time x (rate - yield + volatility squared / 2)) / (volatility x square root of time).
3. A grant's vega is exp(-yield x time) x n(Z) x price x square root of time x 0.01 x options, where n is the normal density. The executive's is the sum over the grants.

## Variants in the literature

| Source | Definition | Where |
|---|---|---|
| [common] | As defined above | — |
| [code:cdn] | The same formula: Each grant's formula is the same, and the sum over grants. The program builds the inputs itself (see the notes), takes a missing input in a different order, and adds the delta of shares owned. | deltavega_2013.txt (the part for fiscal 2006 on: outstandingawards1a to outstandingawards3) |

## Notes

- Shares add nothing to vega in the papers' practice: this sum is the whole of it.
- Coles, Daniel and Naveen take volatility as the standard deviation of the stock's monthly returns over the 60 months before, times the square root of 12; dividend yield as the average of the year's and the two years' before; and the Treasury yield of the term nearest the option's remaining life. They winsorise volatility and yield each year. They post their computed values for fiscal 1992 to 2022, which is the place to start if those years are enough.
- A grant with no time left to expiry, or with a price, exercise price or volatility that is not positive, has no value here, and is left out of the sum. A row with no options counts as zero.
- Before fiscal 2006 ExecuComp has no such file: the measure is then built from the year's grants and an approximation for earlier ones (Core and Guay), which this entry does not do.
- Options and shares are in thousands in ExecuComp, so the result is in thousands of dollars.
- Run on ExecuComp with the inputs built as Coles, Daniel and Naveen build them, the values were held against those the authors post for fiscal 2007 to 2022, under a test fixed beforehand: a rank correlation of at least 0.95 and a median difference of at most 10%. The test held. The values are not equal: the posted ones are from a later program and copy of the data, and their dividend yield is ExecuComp's.

## Code

Follows: [common]

### Stata

```stata
* Option vega (risk-taking incentive)
* From ExecuComp Outstanding Equity Awards. Written by frds Measures.
gen double _t = (exdate - fyenddt) / 365
gen double _n = cond(missing(opts_unex_exer), 0, opts_unex_exer) + cond(missing(opts_unex_unexer), 0, opts_unex_unexer)
gen double _z = (ln(prccf / expric) + _t * (rf - divyield + sigma^2 / 2)) / (sigma * sqrt(_t)) if _t > 0 & prccf > 0 & expric > 0 & sigma > 0
gen double _v = exp(-divyield * _t) * normalden(_z) * prccf * sqrt(_t) * 0.01 * _n
replace _v = 0 if _n == 0
* One row for each executive and year: the sum over the grants that have a value.
collapse (sum) option_vega = _v (count) _have = _v, by(co_per_rol year)
replace option_vega = . if _have == 0
drop _have
label variable option_vega "Option vega"
```

### SAS

```sas
/* Option vega (risk-taking incentive) */
/* From ExecuComp Outstanding Equity Awards. Written by frds Measures. */
data awards;
  set awards;
  _t = (exdate - fyenddt) / 365;
  _n = sum(opts_unex_exer, opts_unex_unexer, 0);
  if _t > 0 and prccf > 0 and expric > 0 and sigma > 0 and rf ne . and divyield ne . then do;
    _z = (log(prccf / expric) + _t * (rf - divyield + sigma**2 / 2)) / (sigma * sqrt(_t));
    _v = exp(-divyield * _t) * pdf('normal', _z) * prccf * sqrt(_t) * 0.01 * _n;
  end;
  if _n = 0 then _v = 0;
run;
/* One row for each executive and year: the sum over the grants that have a value. */
proc means data=awards noprint nway;
  class co_per_rol year;
  var _v;
  output out=_sum(drop=_type_ _freq_) sum=option_vega;
run;
data awards;
  set _sum;
  label option_vega = "Option vega";
run;
```

### R

```r
# Option vega (risk-taking incentive)
# From ExecuComp Outstanding Equity Awards. Written by frds Measures.
library(dplyr)
df <- df |>
  mutate(
    .t = as.numeric(as.Date(exdate) - as.Date(fyenddt)) / 365,
    .n = coalesce(opts_unex_exer, 0) + coalesce(opts_unex_unexer, 0),
    .ok = .t > 0 & prccf > 0 & expric > 0 & sigma > 0,
    .t = if_else(.ok, .t, NA_real_),
    .s = if_else(.ok, prccf, NA_real_),
    .z = (log(.s / expric) + .t * (rf - divyield + sigma^2 / 2)) / (sigma * sqrt(.t)),
    .v = if_else(.n == 0, 0, exp(-divyield * .t) * dnorm(.z) * .s * sqrt(.t) * 0.01 * .n)
  ) |>
  # One row for each executive and year: the sum over the grants that have a value.
  group_by(co_per_rol, year) |>
  summarise(option_vega = if (all(is.na(.v))) NA_real_ else sum(.v, na.rm = TRUE), .groups = "drop")
```

### Python

```python
# Option vega (risk-taking incentive)
# From ExecuComp Outstanding Equity Awards. Written by frds Measures.
import pandas as pd
import math
import numpy as np

t = (df["exdate"] - df["fyenddt"]).dt.days / 365
n = df["opts_unex_exer"].fillna(0) + df["opts_unex_unexer"].fillna(0)
ok = (t > 0) & (df["prccf"] > 0) & (df["expric"] > 0) & (df["sigma"] > 0)
t, s = t.where(ok), df["prccf"].where(ok)
z = (np.log(s / df["expric"]) + t * (df["rf"] - df["divyield"] + df["sigma"] ** 2 / 2)) / (df["sigma"] * np.sqrt(t))
value = (np.exp(-df["divyield"] * t) * np.exp(-z ** 2 / 2) / math.sqrt(2 * math.pi) * s * np.sqrt(t) * 0.01 * n).mask(n == 0, 0)
# One row for each executive and year: the sum over the grants that have a value.
df = value.groupby([df["co_per_rol"], df["year"]]).sum(min_count=1).rename("option_vega").reset_index()
```

### SQL

```sql
-- Option vega (risk-taking incentive)
-- From ExecuComp Outstanding Equity Awards. Written by frds Measures.
select "co_per_rol", "year", sum(_v) as option_vega
from (
  select *, case when _n = 0 then 0 else exp(-"divyield" * _t) * exp(-_z * _z / 2) / sqrt(2 * pi()) * "prccf" * sqrt(case when _t > 0 then _t end) * 0.01 * _n end as _v
  from (
    select *,
      case when _t > 0 and "prccf" > 0 and "expric" > 0 and "sigma" > 0
        then (ln("prccf" / "expric") + _t * ("rf" - "divyield" + "sigma" * "sigma" / 2)) / ("sigma" * sqrt(_t)) end as _z
    from (
      select *,
        date_diff('day', "fyenddt", "exdate") / 365.0 as _t,
        coalesce("opts_unex_exer", 0) + coalesce("opts_unex_unexer", 0) as _n
      from awards
    )
  )
)
group by all
```

## References

- [guay1999] Guay (1999). The sensitivity of CEO wealth to equity risk: an analysis of the magnitude and determinants. *Journal of Financial Economics*. doi:10.1016/s0304-405x(99)00016-1
- [core2002] Core and Guay (2002). Estimating the Value of Employee Stock Option Portfolios and Their Sensitivities to Price and Volatility. *Journal of Accounting Research*. doi:10.1111/1475-679x.00064
- [coles2006] Coles, Daniel and Naveen (2006). Managerial incentives and risk-taking. *Journal of Financial Economics*. doi:10.1016/j.jfineco.2004.09.004
