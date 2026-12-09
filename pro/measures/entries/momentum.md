---
id: momentum
name: Momentum (months 12 to 2)
area: Returns
table: crsp.msf
fields: [permno, date, ret]
aliases: [mom, mom12, mom_12_2, ret_12_2, prior_ret, pr1yr]
summary: A stock's return over the eleven months that end a month before this one.
choices: [Definition]
range: { min: -1 }
---

## Definition

1. For each stock and month, take its returns in the months 12 back to 2 back: eleven months, leaving out the latest.
2. Compound them: multiply one plus each return, and take one from the product.
3. Missing when any of the eleven months is not in the file or has no return.

## Variants in the literature

| Source | Definition | Where |
|---|---|---|
| [common] | As defined above | — |
| [code:openap] | The same formula: Dated a month earlier: its value in a month is this entry's value in the month after. Takes a missing return as zero, where this entry is then missing. | Signals/LegacyStataCode/Predictors/Mom12m.do |

## Notes

- The latest month is left out because of the reversal in one-month returns.
- Months are counted on the calendar, not by rows: a month the stock is not in the file for makes the measure missing only in the months whose eleven it falls in.
- Returns here are as the file gives them. Add delisting returns first if the sample needs them.

## Code

Follows: [common]

### Stata

```stata
* Momentum (months 12 to 2)
* From CRSP Monthly Stock File. Written by frds Measures.
gen _month = mofd(date)
xtset permno _month
gen double momentum = 1
forvalues k = 2/12 {
    quietly replace momentum = momentum * (1 + L`k'.ret)
}
replace momentum = momentum - 1
label variable momentum "Momentum (months 12 to 2)"
drop _month
```

### SAS

```sas
/* Momentum (months 12 to 2) */
/* From CRSP Monthly Stock File. Written by frds Measures. */
proc sort data=msf;
  by permno date;
run;
data msf;
  set msf;
  by permno;
  /* The returns and months of the twelve rows before this one. */
  array _r[12] _temporary_;
  array _m[12] _temporary_;
  _month = intck('month', '01jan1960'd, date);
  if first.permno then call missing(of _r[*], of _m[*]);
  momentum = 1;
  do _k = 2 to 12;
    /* The month _k back is at most _k rows back, fewer when a month between is missing. */
    _found = .;
    do _j = 1 to _k;
      if _m[_j] = _month - _k then _found = _r[_j];
    end;
    if momentum ne . and _found ne . then momentum = momentum * (1 + _found);
    else momentum = .;
  end;
  if momentum ne . then momentum = momentum - 1;
  do _k = 12 to 2 by -1;
    _r[_k] = _r[_k - 1];
    _m[_k] = _m[_k - 1];
  end;
  _r[1] = ret;
  _m[1] = _month;
  label momentum = "Momentum (months 12 to 2)";
  drop _:;
run;
```

### R

```r
# Momentum (months 12 to 2)
# From CRSP Monthly Stock File. Written by frds Measures.
library(dplyr)
df <- df |>
  mutate(.month = as.integer(format(date, "%Y")) * 12L + as.integer(format(date, "%m"))) |>
  group_by(permno) |>
  mutate(
    # The return k months earlier is the stock's row of that month, if it has one.
    momentum = Reduce(`*`, lapply(2:12, function(k) 1 + ret[match(.month - k, .month)])) - 1
  ) |>
  ungroup() |>
  select(-.month)
```

### Python

```python
# Momentum (months 12 to 2)
# From CRSP Monthly Stock File. Written by frds Measures.
import pandas as pd
import pandas as pd

firm = df["permno"]
period = df["date"].dt.year * 12 + df["date"].dt.month
returns = pd.Series(df["ret"].to_numpy(), index=pd.MultiIndex.from_arrays([firm, period]))
growth = 1.0
for k in range(2, 13):
    # The return k months earlier; missing when the stock has no row of that month.
    growth = growth * (1 + returns.reindex(pd.MultiIndex.from_arrays([firm, period - k])).to_numpy())
df["momentum"] = growth - 1
```

### SQL

```sql
-- Momentum (months 12 to 2)
-- From CRSP Monthly Stock File. Written by frds Measures.
select * exclude (_month),
  case when count("ret") over past = 11 then product(1 + "ret") over past - 1 end as momentum
from (select *, year("date") * 12 + month("date") as _month from msf)
window past as (partition by "permno" order by _month range between 12 preceding and 2 preceding)
```

## References

- [jegadeesh1993] Jegadeesh and Titman (1993). Returns to Buying Winners and Selling Losers: Implications for Stock Market Efficiency. *Journal of Finance*. doi:10.1111/j.1540-6261.1993.tb04702.x
  Past returns over 3 to 12 months, with and without a gap before the holding period.
- [carhart1997] Carhart (1997). On Persistence in Mutual Fund Performance. *Journal of Finance*. doi:10.2307/2329556
  Eleven months of returns lagged one month, the form used here.
