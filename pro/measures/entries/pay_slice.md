---
id: pay_slice
name: CEO pay slice
area: Executive pay
table: execucomp.anncomp
fields: [gvkey, year, tdc1, ceoann, co_per_rol]
aliases: [cps, ceo_pay_slice, tdc1_cps]
summary: The chief executive's total compensation as a share of the total compensation of the firm's five highest-paid executives.
choices: [Definition]
range: { min: 0, max: 1 }
---

## Definition

1. In each firm and year, take the five executives with the highest total compensation (tdc1), and add it up.
2. For the executive whose ceoann is CEO, divide total compensation by that sum.
3. Missing for other executives, where the chief executive's pay is missing, and where the sum is zero.

## Variants in the literature

| Source | Definition | Where |
|---|---|---|
| [common] | As defined above | — |
| [code:bwz] | The same formula: A chief executive with missing pay gets zero; keeps one chief executive per firm and year. | a01-07-execucomp.do (tdc1Total, tdc1_cps) |

## Notes

- An executive with missing pay is not among the five.
- A firm and year with two executives marked CEO has a value for each; one with none has no value. Papers keep one chief executive per firm and year.
- Firms report four executives or fewer in some years: the sum is then over those there are.
- The five are by pay, as in the code read against. The chief executive is nearly always among them.

## Code

Follows: [common]

### Stata

```stata
* CEO pay slice
* From ExecuComp Annual Compensation. Written by frds Measures.
* The five highest paid of the firm and year: missing pay sorts last.
gen double _neg = -cond(missing(tdc1), 0, tdc1)
bysort gvkey year (_neg): gen double _total = sum(-_neg * (_n <= 5))
by gvkey year: replace _total = _total[_N]
gen double pay_slice = tdc1 / _total if ceoann == "CEO" & _total != 0
label variable pay_slice "CEO pay slice"
drop _neg _total
```

### SAS

```sas
/* CEO pay slice */
/* From ExecuComp Annual Compensation. Written by frds Measures. */
proc sort data=anncomp;
  by gvkey year descending tdc1;
run;
/* The pay of the five highest paid of the firm and year. */
data _total(keep=gvkey year _total);
  set anncomp;
  by gvkey year;
  if first.year then do;
    _n = 0;
    _total = 0;
  end;
  _n + 1;
  if _n <= 5 and tdc1 ne . then _total + tdc1;
  if last.year;
run;
data anncomp;
  merge anncomp _total;
  by gvkey year;
  if ceoann = "CEO" and tdc1 ne . and _total ne 0 then pay_slice = tdc1 / _total;
  label pay_slice = "CEO pay slice";
  drop _total;
run;
```

### R

```r
# CEO pay slice
# From ExecuComp Annual Compensation. Written by frds Measures.
library(dplyr)
df <- df |>
  group_by(gvkey, year) |>
  # The pay of the five highest paid: sort() leaves missing pay out.
  mutate(.total = sum(head(sort(tdc1, decreasing = TRUE), 5))) |>
  ungroup() |>
  mutate(pay_slice = if_else(!is.na(ceoann) & ceoann == "CEO", tdc1 / na_if(.total, 0), NA_real_)) |>
  select(-.total)
```

### Python

```python
# CEO pay slice
# From ExecuComp Annual Compensation. Written by frds Measures.
import pandas as pd
# The pay of the five highest paid of the firm and year: missing pay has no rank.
rank = df.groupby(["gvkey", "year"])["tdc1"].rank(method="first", ascending=False)
total = df["tdc1"].where(rank <= 5).groupby([df["gvkey"], df["year"]]).transform("sum")
df["pay_slice"] = (df["tdc1"] / total.where(total != 0)).where(df["ceoann"] == "CEO")
```

### SQL

```sql
-- CEO pay slice
-- From ExecuComp Annual Compensation. Written by frds Measures.
select * exclude (_rank, _total),
  case when "ceoann" = 'CEO' then "tdc1" / nullif(_total, 0) end as pay_slice
from (
  select *, sum(case when _rank <= 5 then "tdc1" end) over (partition by "gvkey", "year") as _total
  from (
    select *, row_number() over (partition by "gvkey", "year" order by "tdc1" desc nulls last) as _rank
    from anncomp
  )
)
```

## References

- [bebchuk2011] Bebchuk, Cremers and Peyer (2011). The CEO pay slice. *Journal of Financial Economics*. doi:10.1016/j.jfineco.2011.05.006
