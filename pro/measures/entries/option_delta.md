---
id: option_delta
name: Option delta (pay-performance sensitivity)
area: Executive incentives
table: execucomp.awards
fields: [co_per_rol, year, opts_unex_exer, opts_unex_unexer, expric, exdate, prccf, fyenddt, sigma, divyield, rf]
aliases: [delta, pps, pay_performance, wealth_performance, opt_delta]
summary: "The change in the value of an executive's options for a one percent change in the stock price, in thousands of dollars: the sum over the options held of their Black-Scholes sensitivity to the price."
choices: [Definition]
range: { min: 0 }
---

## Definition

1. The file has one row for each grant of options an executive still holds at the fiscal year's end, with its exercise price and expiry date, from fiscal 2006 on. Four things it has not are merged in first, by firm and year: the date of the fiscal year's end (fyenddt), the stock's annual volatility (sigma), its dividend yield (divyield) and a risk-free rate (rf), each as a fraction.
2. For each grant, the time to expiry is the days from the fiscal year's end to the expiry date, over 365. The Black-Scholes value of a call on a stock that pays dividends gives Z = (ln(price / exercise price) + time x (rate - yield + volatility squared / 2)) / (volatility x square root of time).
3. A grant's delta is exp(-yield x time) x N(Z) x options x price / 100, where N is the normal distribution function. The executive's is the sum over the grants.

## Variants in the literature

| Source | Definition | Where |
|---|---|---|
| [common] | As defined above | — |
| [code:cdn] | The same formula: Each grant's formula is the same, and the sum over grants. The program builds the inputs itself (see the notes), takes a missing input in a different order, and adds the delta of shares owned. | deltavega_2013.txt (the part for fiscal 2006 on: outstandingawards1a to outstandingawards3) |

## Notes

- The delta papers use also counts the shares the executive owns: add shares owned (shrown_excl_opts, in the annual compensation file) times price over 100.
- Coles, Daniel and Naveen take volatility as the standard deviation of the stock's monthly returns over the 60 months before, times the square root of 12; dividend yield as the average of the year's and the two years' before; and the Treasury yield of the term nearest the option's remaining life. They winsorise volatility and yield each year. They post their computed values for fiscal 1992 to 2022, which is the place to start if those years are enough.
- A grant with no time left to expiry, or with a price, exercise price or volatility that is not positive, has no value here, and is left out of the sum. A row with no options counts as zero.
- Before fiscal 2006 ExecuComp has no such file: the measure is then built from the year's grants and an approximation for earlier ones (Core and Guay), which this entry does not do.
- Options and shares are in thousands in ExecuComp, so the result is in thousands of dollars.
- DuckDB has no normal distribution function. The SQL sums the series x + x^3/3 + x^5/15 + ... times the density, which gives it to the precision of the others.
- Run on ExecuComp with the inputs built as Coles, Daniel and Naveen build them, the values were held against those the authors post for fiscal 2007 to 2022, with the delta of the shares they count taken out of theirs, under a test fixed beforehand: a rank correlation of at least 0.95 and a median difference of at most 10%. The test held. The values are not equal: the posted ones are from a later program and copy of the data, and their dividend yield is ExecuComp's.

## Code

Follows: [common]

### Stata

```stata
* Option delta (pay-performance sensitivity)
* From ExecuComp Outstanding Equity Awards. Written by frds Measures.
gen double _t = (exdate - fyenddt) / 365
gen double _n = cond(missing(opts_unex_exer), 0, opts_unex_exer) + cond(missing(opts_unex_unexer), 0, opts_unex_unexer)
gen double _z = (ln(prccf / expric) + _t * (rf - divyield + sigma^2 / 2)) / (sigma * sqrt(_t)) if _t > 0 & prccf > 0 & expric > 0 & sigma > 0
gen double _v = exp(-divyield * _t) * normal(_z) * _n * prccf / 100
replace _v = 0 if _n == 0
* One row for each executive and year: the sum over the grants that have a value.
collapse (sum) option_delta = _v (count) _have = _v, by(co_per_rol year)
replace option_delta = . if _have == 0
drop _have
label variable option_delta "Option delta"
```

### SAS

```sas
/* Option delta (pay-performance sensitivity) */
/* From ExecuComp Outstanding Equity Awards. Written by frds Measures. */
data awards;
  set awards;
  _t = (exdate - fyenddt) / 365;
  _n = sum(opts_unex_exer, opts_unex_unexer, 0);
  if _t > 0 and prccf > 0 and expric > 0 and sigma > 0 and rf ne . and divyield ne . then do;
    _z = (log(prccf / expric) + _t * (rf - divyield + sigma**2 / 2)) / (sigma * sqrt(_t));
    _v = exp(-divyield * _t) * probnorm(_z) * _n * prccf / 100;
  end;
  if _n = 0 then _v = 0;
run;
/* One row for each executive and year: the sum over the grants that have a value. */
proc means data=awards noprint nway;
  class co_per_rol year;
  var _v;
  output out=_sum(drop=_type_ _freq_) sum=option_delta;
run;
data awards;
  set _sum;
  label option_delta = "Option delta";
run;
```

### R

```r
# Option delta (pay-performance sensitivity)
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
    .v = if_else(.n == 0, 0, exp(-divyield * .t) * pnorm(.z) * .n * .s / 100)
  ) |>
  # One row for each executive and year: the sum over the grants that have a value.
  group_by(co_per_rol, year) |>
  summarise(option_delta = if (all(is.na(.v))) NA_real_ else sum(.v, na.rm = TRUE), .groups = "drop")
```

### Python

```python
# Option delta (pay-performance sensitivity)
# From ExecuComp Outstanding Equity Awards. Written by frds Measures.
import pandas as pd
import math
import numpy as np

t = (df["exdate"] - df["fyenddt"]).dt.days / 365
n = df["opts_unex_exer"].fillna(0) + df["opts_unex_unexer"].fillna(0)
ok = (t > 0) & (df["prccf"] > 0) & (df["expric"] > 0) & (df["sigma"] > 0)
t, s = t.where(ok), df["prccf"].where(ok)
z = (np.log(s / df["expric"]) + t * (df["rf"] - df["divyield"] + df["sigma"] ** 2 / 2)) / (df["sigma"] * np.sqrt(t))
value = (np.exp(-df["divyield"] * t) * 0.5 * (1 + np.vectorize(math.erf, otypes=[float])(z / math.sqrt(2))) * n * s / 100).mask(n == 0, 0)
# One row for each executive and year: the sum over the grants that have a value.
df = value.groupby([df["co_per_rol"], df["year"]]).sum(min_count=1).rename("option_delta").reset_index()
```

### SQL

```sql
-- Option delta (pay-performance sensitivity)
-- From ExecuComp Outstanding Equity Awards. Written by frds Measures.
select "co_per_rol", "year", sum(_v) as option_delta
from (
  select *, case when _n = 0 then 0 else exp(-"divyield" * _t) * (case when _z = 0 then 0.5 when _z > 8 then 1 when _z < -8 then 0
      else 0.5 + sign(_z) * exp(-_z * _z / 2) / sqrt(2 * pi())
        * list_sum(list_transform(range(0, 120), k -> exp((2 * k + 1) * ln(abs(_z)) - lgamma(2 * k + 2) + k * ln(2) + lgamma(k + 1)))) end) * _n * "prccf" / 100 end as _v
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

- [core2002] Core and Guay (2002). Estimating the Value of Employee Stock Option Portfolios and Their Sensitivities to Price and Volatility. *Journal of Accounting Research*. doi:10.1111/1475-679x.00064
- [coles2006] Coles, Daniel and Naveen (2006). Managerial incentives and risk-taking. *Journal of Financial Economics*. doi:10.1016/j.jfineco.2004.09.004
- [edmans2009] Edmans, Gabaix and Landier (2009). A Multiplicative Model of Optimal CEO Incentives in Market Equilibrium. *Review of Financial Studies*. doi:10.1093/rfs/hhn117
  Scale delta by total pay for a sensitivity that does not grow with the firm's size.
