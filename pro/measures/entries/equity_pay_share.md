---
id: equity_pay_share
name: Equity pay share
area: Executive pay
table: execucomp.anncomp
fields: [option_awards_fv, option_awards_blk_value, stock_awards_fv, rstkgrnt, tdc1]
aliases: [equity_share, equity_mix, equity_based_pay, incentive_pay]
summary: The value of options and stock granted in the year as a share of total compensation.
choices: [Definition]
range: { min: 0, max: 1 }
---

## Definition

$$
\mathbf{equity\_pay\_share} = \dfrac{\mathit{options} + \mathit{stock}}{\mathit{tdc1}}
$$

where

- Options granted: $\mathbf{options} = \left(\mathit{option\_awards\_fv}\;\text{or}\;\mathit{option\_awards\_blk\_value}\;\text{if missing}\right)$
- Stock granted: $\mathbf{stock} = \left(\mathit{stock\_awards\_fv}\;\text{or}\;\mathit{rstkgrnt}\;\text{if missing}\right)$

## Variants in the literature

| Source | Definition | Where |
|---|---|---|
| [common] | As defined above | — |
| [code:cdn] | Differs: Builds no share of pay: it names the grant items that total compensation is made of in each reporting format, which are the ones taken here. | deltavega_2013.txt (the check of total compensation: tdc1old, tdc1new) |
| [code:bargeron] | Differs: The sum of the two grants, not a share. Where restricted stock grants are missing takes the expensed stock awards (stock_awards), not their fair value; and the reported option value before the fair value. | JFQA_main_STATA_code.do (equity_total_comp) |

## Notes

- ExecuComp changed in 2006 with the reporting rules: grants are at ExecuComp's own Black-Scholes value (options) and their value (restricted stock) before, and at the fair value the firm reports from then on. Total compensation (tdc1) is built from these, so the share is of like with like in each year.
- Missing where either grant item is missing. For every executive in the file: keep the rows where ceoann is CEO for chief executives.

## Code

Follows: [common]

### Stata

```stata
* Equity pay share
* From ExecuComp Annual Compensation. Written by frds Measures.
gen double options = cond(missing(option_awards_fv), option_awards_blk_value, option_awards_fv)
label variable options "Options granted"
gen double stock = cond(missing(stock_awards_fv), rstkgrnt, stock_awards_fv)
label variable stock "Stock granted"
gen double equity_pay_share = (options + stock) / tdc1
label variable equity_pay_share "Equity pay share"
```

### SAS

```sas
/* Equity pay share */
/* From ExecuComp Annual Compensation. Written by frds Measures. */
data anncomp;
  set anncomp;
  options = coalesce(option_awards_fv, option_awards_blk_value);
  label options = "Options granted";
  stock = coalesce(stock_awards_fv, rstkgrnt);
  label stock = "Stock granted";
  _d1 = tdc1;
  if _d1 then equity_pay_share = (options + stock) / _d1; else equity_pay_share = .;
  label equity_pay_share = "Equity pay share";
  drop _:;
run;
```

### R

```r
# Equity pay share
# From ExecuComp Annual Compensation. Written by frds Measures.
library(dplyr)
df <- df |>
  mutate(
    options = coalesce(option_awards_fv, option_awards_blk_value),
    stock = coalesce(stock_awards_fv, rstkgrnt),
    equity_pay_share = (options + stock) / na_if(tdc1, 0)
  )
```

### Python

```python
# Equity pay share
# From ExecuComp Annual Compensation. Written by frds Measures.
df["options"] = df["option_awards_fv"].fillna(df["option_awards_blk_value"])
df["stock"] = df["stock_awards_fv"].fillna(df["rstkgrnt"])
df["equity_pay_share"] = (df["options"] + df["stock"]) / df["tdc1"].where(lambda s: s != 0)
```

### SQL

```sql
-- Equity pay share
-- From ExecuComp Annual Compensation. Written by frds Measures.
with step1 as (
  select *, coalesce("option_awards_fv", "option_awards_blk_value") as "options"
  from anncomp
),
     step2 as (
  select *, coalesce("stock_awards_fv", "rstkgrnt") as "stock"
  from step1
)
select *, ("options" + "stock") / nullif("tdc1", 0) as "equity_pay_share"
from step2
```

## References

- [mehran1995] Mehran (1995). Executive compensation structure, ownership, and firm performance. *Journal of Financial Economics*. doi:10.1016/0304-405x(94)00809-f
