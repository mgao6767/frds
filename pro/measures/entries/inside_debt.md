---
id: inside_debt
name: Inside debt
area: Executive pay
table: execucomp.anncomp
fields: [pension_value_tot, defer_balance_tot]
aliases: [insidedebt, ceo_debt, pension_deferred]
summary: "What the firm owes the executive in pension and deferred pay: the present value of accumulated pension benefits plus the balance of deferred compensation, in thousands of dollars."
choices: [Definition]
range: { min: 0 }
---

## Definition

$$
\mathbf{inside\_debt} = \mathit{pension\_value\_tot} + \mathit{defer\_balance\_tot}
$$

## Variants in the literature

| Source | Definition | Where |
|---|---|---|
| [common] | As defined above: $\mathbf{inside\_debt} = \mathit{pension\_value\_tot} + \mathit{defer\_balance\_tot}$ | — |
| [common-zero] | A missing part as zero: $\mathbf{inside\_debt\_zero} = \left(\mathit{pension\_value\_tot}\;\text{or}\;0\;\text{if missing}\right) + \left(\mathit{defer\_balance\_tot}\;\text{or}\;0\;\text{if missing}\right)$ | — |

## Notes

- Reported from 2006 only.
- Papers set it against the executive's equity in the firm (shares and options), and that ratio against the firm's own debt to equity. The value of the equity needs the share price, which is not in this file.

## Code

Follows: [common]

### Stata

```stata
* Inside debt
* From ExecuComp Annual Compensation. Written by frds Measures.
gen double inside_debt = pension_value_tot + defer_balance_tot
label variable inside_debt "Inside debt"
```

### SAS

```sas
/* Inside debt */
/* From ExecuComp Annual Compensation. Written by frds Measures. */
data anncomp;
  set anncomp;
  inside_debt = pension_value_tot + defer_balance_tot;
  label inside_debt = "Inside debt";
run;
```

### R

```r
# Inside debt
# From ExecuComp Annual Compensation. Written by frds Measures.
library(dplyr)
df <- df |>
  mutate(
    inside_debt = pension_value_tot + defer_balance_tot
  )
```

### Python

```python
# Inside debt
# From ExecuComp Annual Compensation. Written by frds Measures.
df["inside_debt"] = df["pension_value_tot"] + df["defer_balance_tot"]
```

### SQL

```sql
-- Inside debt
-- From ExecuComp Annual Compensation. Written by frds Measures.
select *, "pension_value_tot" + "defer_balance_tot" as "inside_debt"
from anncomp
```

## References

- [sundaram2007] Sundaram and Yermack (2007). Pay Me Later: Inside Debt and Its Role in Managerial Compensation. *Journal of Finance*. doi:10.1111/j.1540-6261.2007.01251.x
- [wei2011] Wei and Yermack (2011). Investor Reactions to CEOs' Inside Debt Incentives. *Review of Financial Studies*. doi:10.1093/rfs/hhr028
- [cassell2012] Cassell, Huang, Sanchez and Stuart (2012). Seeking safety: The relation between CEO inside debt holdings and the riskiness of firm investment and financial policies. *Journal of Financial Economics*. doi:10.1016/j.jfineco.2011.10.008
