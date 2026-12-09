---
id: variable_pay_share
name: Variable pay share
area: Executive pay
table: execucomp.anncomp
fields: [tdc1, salary]
aliases: [varcomp, var_pay, pay_at_risk]
summary: Total compensation other than salary, as a share of total compensation.
choices: [Definition]
range: { max: 1 }
---

## Definition

$$
\mathbf{variable\_pay\_share} = \dfrac{\mathit{tdc1} - \mathit{salary}}{\mathit{tdc1}}
$$

## Variants in the literature

| Source | Definition | Where |
|---|---|---|
| [common] | As defined above: $\mathbf{variable\_pay\_share} = \frac{\mathit{tdc1} - \mathit{salary}}{\mathit{tdc1}}$ | — |
| [code:bwz] | The same formula: For chief executives; missing pay is zero, and the share is zero where total compensation is. | a01-07-execucomp.do (varcomp, varcomp_fr) |

## Notes

- One less the salary share. For every executive in the file: keep the rows where ceoann is CEO for chief executives.
- Missing where total compensation is zero.

## Code

Follows: [common]

### Stata

```stata
* Variable pay share
* From ExecuComp Annual Compensation. Written by frds Measures.
gen double variable_pay_share = (tdc1 - salary) / tdc1
label variable variable_pay_share "Variable pay share"
```

### SAS

```sas
/* Variable pay share */
/* From ExecuComp Annual Compensation. Written by frds Measures. */
data anncomp;
  set anncomp;
  _d1 = tdc1;
  if _d1 then variable_pay_share = (tdc1 - salary) / _d1; else variable_pay_share = .;
  label variable_pay_share = "Variable pay share";
  drop _:;
run;
```

### R

```r
# Variable pay share
# From ExecuComp Annual Compensation. Written by frds Measures.
library(dplyr)
df <- df |>
  mutate(
    variable_pay_share = (tdc1 - salary) / na_if(tdc1, 0)
  )
```

### Python

```python
# Variable pay share
# From ExecuComp Annual Compensation. Written by frds Measures.
df["variable_pay_share"] = (df["tdc1"] - df["salary"]) / df["tdc1"].where(lambda s: s != 0)
```

### SQL

```sql
-- Variable pay share
-- From ExecuComp Annual Compensation. Written by frds Measures.
select *, ("tdc1" - "salary") / nullif("tdc1", 0) as "variable_pay_share"
from anncomp
```
