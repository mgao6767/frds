---
id: executive_ownership
name: Executive ownership
area: Executive pay
table: execucomp.anncomp
fields: [shrown_excl_opts_pct]
aliases: [ownership, exec_own, ceo_ownership, managerial_ownership, insider_ownership]
summary: The executive's shares as a fraction of the firm's shares outstanding, options left out.
choices: [Definition]
range: { min: 0, max: 1 }
---

## Definition

$$
\mathbf{executive\_ownership} = \dfrac{\mathit{shrown\_excl\_opts\_pct}}{100}
$$

## Variants in the literature

| Source | Definition | Where |
|---|---|---|
| [common] | As defined above: $\mathbf{executive\_ownership} = \frac{\mathit{shrown\_excl\_opts\_pct}}{100}$ | — |
| [common-reported] | Shares as reported: $\mathbf{executive\_ownership\_repo} = \frac{\mathit{shrown\_tot\_pct}}{100}$ | — |
| [code:bwz] | Differs: Shares as reported, in percent: the variant here, times 100. | a01-07-execucomp.do (shrown_tot_pct) |

## Notes

- ExecuComp gives the percentage; this is the fraction.
- The variant takes shares as reported in the proxy, which for many firms counts options that can be exercised within 60 days.
- For every executive in the file. Managerial ownership of a firm is the sum over its executives; a chief executive's is the row where ceoann is CEO.

## Code

Follows: [common]

### Stata

```stata
* Executive ownership
* From ExecuComp Annual Compensation. Written by frds Measures.
gen double executive_ownership = shrown_excl_opts_pct / 100
label variable executive_ownership "Executive ownership"
```

### SAS

```sas
/* Executive ownership */
/* From ExecuComp Annual Compensation. Written by frds Measures. */
data anncomp;
  set anncomp;
  executive_ownership = shrown_excl_opts_pct / 100;
  label executive_ownership = "Executive ownership";
run;
```

### R

```r
# Executive ownership
# From ExecuComp Annual Compensation. Written by frds Measures.
library(dplyr)
df <- df |>
  mutate(
    executive_ownership = shrown_excl_opts_pct / 100
  )
```

### Python

```python
# Executive ownership
# From ExecuComp Annual Compensation. Written by frds Measures.
df["executive_ownership"] = df["shrown_excl_opts_pct"] / 100
```

### SQL

```sql
-- Executive ownership
-- From ExecuComp Annual Compensation. Written by frds Measures.
select *, "shrown_excl_opts_pct" / 100 as "executive_ownership"
from anncomp
```

## References

- [jensen1990] Jensen and Murphy (1990). Performance Pay and Top-Management Incentives. *Journal of Political Economy*. doi:10.1086/261677
- [mehran1995] Mehran (1995). Executive compensation structure, ownership, and firm performance. *Journal of Financial Economics*. doi:10.1016/0304-405x(94)00809-f
