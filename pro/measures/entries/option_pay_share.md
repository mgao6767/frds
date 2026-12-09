---
id: option_pay_share
name: Option pay share
area: Executive pay
table: execucomp.anncomp
fields: [option_awards_fv, option_awards_blk_value, tdc1]
aliases: [option_share, opt_pct, option_mix]
summary: The value of options granted in the year as a share of total compensation.
choices: [Definition]
range: { min: 0, max: 1 }
---

## Definition

$$
\mathbf{option\_pay\_share} = \dfrac{\left(\mathit{option\_awards\_fv}\;\text{or}\;\mathit{option\_awards\_blk\_value}\;\text{if missing}\right)}{\mathit{tdc1}}
$$

## Variants in the literature

| Source | Definition | Where |
|---|---|---|
| [common] | As defined above: $\mathbf{option\_pay\_share} = \frac{\left(\mathit{option\_awards\_fv}\;\text{or}\;\mathit{option\_awards\_blk\_value}\;\text{if missing}\right)}{\mathit{tdc1}}$ | — |
| [code:cdn] | Differs: Builds no share of pay: it names the grant items that total compensation is made of in each reporting format, which are the ones taken here. | deltavega_2013.txt (the check of total compensation: tdc1old, tdc1new) |
| [code:bwz] | The same formula: Fair value over total compensation, for chief executives from 2006; a missing grant is zero, and the share is zero where total compensation is. | a01-07-execucomp.do (option_awards_fv_fr) |
| [code:bargeron] | Differs: Where the Black-Scholes value is missing, takes the value the firm reported (option_awards_rpt_value) before the fair value. | JFQA_main_STATA_code.do (option_comp) |

## Notes

- ExecuComp changed in 2006 with the reporting rules: grants are at ExecuComp's own Black-Scholes value (options) and their value (restricted stock) before, and at the fair value the firm reports from then on. Total compensation (tdc1) is built from these, so the share is of like with like in each year.
- For every executive in the file. Keep the rows where ceoann is CEO for chief executives.
- Missing where total compensation is zero.

## Code

Follows: [common]

### Stata

```stata
* Option pay share
* From ExecuComp Annual Compensation. Written by frds Measures.
gen double option_pay_share = cond(missing(option_awards_fv), option_awards_blk_value, option_awards_fv) / tdc1
label variable option_pay_share "Option pay share"
```

### SAS

```sas
/* Option pay share */
/* From ExecuComp Annual Compensation. Written by frds Measures. */
data anncomp;
  set anncomp;
  _d1 = tdc1;
  if _d1 then option_pay_share = coalesce(option_awards_fv, option_awards_blk_value) / _d1; else option_pay_share = .;
  label option_pay_share = "Option pay share";
  drop _:;
run;
```

### R

```r
# Option pay share
# From ExecuComp Annual Compensation. Written by frds Measures.
library(dplyr)
df <- df |>
  mutate(
    option_pay_share = coalesce(option_awards_fv, option_awards_blk_value) / na_if(tdc1, 0)
  )
```

### Python

```python
# Option pay share
# From ExecuComp Annual Compensation. Written by frds Measures.
df["option_pay_share"] = df["option_awards_fv"].fillna(df["option_awards_blk_value"]) / df["tdc1"].where(lambda s: s != 0)
```

### SQL

```sql
-- Option pay share
-- From ExecuComp Annual Compensation. Written by frds Measures.
select *, coalesce("option_awards_fv", "option_awards_blk_value") / nullif("tdc1", 0) as "option_pay_share"
from anncomp
```

## References

- [mehran1995] Mehran (1995). Executive compensation structure, ownership, and firm performance. *Journal of Financial Economics*. doi:10.1016/0304-405x(94)00809-f
