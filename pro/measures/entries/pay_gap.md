---
id: pay_gap
name: Pay gap (tournament incentives)
area: Executive pay
table: execucomp.anncomp
fields: [gvkey, year, tdc1, ceoann, co_per_rol]
aliases: [tournament, ceo_pay_gap, paygap, vp_gap]
summary: "The chief executive's total compensation less the median total compensation of the firm's other executives, in thousands of dollars: the prize for the promotion."
choices: [Definition]
---

## Definition

1. In each firm and year, take the median total compensation (tdc1) of the executives whose ceoann is not CEO.
2. For the executive whose ceoann is CEO, take that median from total compensation.
3. Missing for other executives, and where the firm and year has no other executive with pay.

## Variants in the literature

| Source | Definition | Where |
|---|---|---|
| [common] | As defined above | — |

## Notes

- Papers use its logarithm, which leaves out the firms where the chief executive is paid less than the median of the others.
- With an even number of other executives the median is the mean of the middle two.
- A firm and year with two executives marked CEO has a value for each, and neither is among the others.

## Code

Follows: [common]

### Stata

```stata
* Pay gap (tournament incentives)
* From ExecuComp Annual Compensation. Written by frds Measures.
gen byte _ceo = ceoann == "CEO"
* The median pay of the firm and year's other executives.
bysort gvkey year: egen double _others = median(cond(_ceo, ., tdc1))
gen double pay_gap = tdc1 - _others if _ceo
label variable pay_gap "Pay gap (tournament incentives)"
drop _ceo _others
```

### SAS

```sas
/* Pay gap (tournament incentives) */
/* From ExecuComp Annual Compensation. Written by frds Measures. */
/* The median pay of the firm and year's other executives. */
proc means data=anncomp noprint nway;
  where ceoann ne "CEO";
  class gvkey year;
  var tdc1;
  output out=_others(drop=_type_ _freq_) median=_others;
run;
proc sort data=anncomp;
  by gvkey year;
run;
data anncomp;
  merge anncomp(in=_in) _others;
  by gvkey year;
  if _in;
  if ceoann = "CEO" and tdc1 ne . and _others ne . then pay_gap = tdc1 - _others;
  label pay_gap = "Pay gap (tournament incentives)";
  drop _others;
run;
```

### R

```r
# Pay gap (tournament incentives)
# From ExecuComp Annual Compensation. Written by frds Measures.
library(dplyr)
df <- df |>
  group_by(gvkey, year) |>
  # The median pay of the firm and year's other executives.
  mutate(.others = median(tdc1[is.na(ceoann) | ceoann != "CEO"], na.rm = TRUE)) |>
  ungroup() |>
  mutate(pay_gap = if_else(!is.na(ceoann) & ceoann == "CEO", tdc1 - .others, NA_real_)) |>
  select(-.others)
```

### Python

```python
# Pay gap (tournament incentives)
# From ExecuComp Annual Compensation. Written by frds Measures.
import pandas as pd
ceo = df["ceoann"] == "CEO"
# The median pay of the firm and year's other executives.
others = df["tdc1"].where(~ceo).groupby([df["gvkey"], df["year"]]).transform("median")
df["pay_gap"] = (df["tdc1"] - others).where(ceo)
```

### SQL

```sql
-- Pay gap (tournament incentives)
-- From ExecuComp Annual Compensation. Written by frds Measures.
select *,
  case when "ceoann" = 'CEO' then "tdc1" - median(case when "ceoann" = 'CEO' then null else "tdc1" end) over (partition by "gvkey", "year") end as pay_gap
from anncomp
```

## References

- [kale2009] Kale, Reis and Venkateswaran (2009). Rank-Order Tournaments and Incentive Alignment: The Effect on Firm Performance. *Journal of Finance*. doi:10.1111/j.1540-6261.2009.01470.x
- [kini2012] Kini and Williams (2012). Tournament incentives, firm risk, and corporate policies. *Journal of Financial Economics*. doi:10.1016/j.jfineco.2011.09.005
