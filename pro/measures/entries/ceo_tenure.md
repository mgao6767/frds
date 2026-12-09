---
id: ceo_tenure
name: CEO tenure
area: Executive pay
table: execucomp.anncomp
fields: [year, becameceo, ceoann, co_per_rol]
aliases: [tenure, ceo_years, ceotenure]
summary: "The years since the chief executive took the post: the year of the record less the year the executive became chief executive."
choices: [Definition]
---

## Definition

1. For the executive whose ceoann is CEO, take the year of the date the executive became chief executive (becameceo) from the fiscal year.
2. Missing for other executives, and where the date is missing.

## Variants in the literature

| Source | Definition | Where |
|---|---|---|
| [common] | As defined above | — |
| [code:bargeron] | Differs: Whole years of 365 days from the date to the fiscal year's end, with negative values set to missing. | JFQA_main_STATA_code.do (tenure) |
| [code:bwz] | Differs: The count of years the executive is in the file as the firm's chief executive. | a01-07-execucomp.do (ceo_tenure) |

## Notes

- In whole calendar years: zero in the year the executive took the post.
- An executive who left the post and came back has the date of the latest time, so the earlier spell has negative values: set those to missing or handle the spells by hand.
- The replication packages read differ: one counts days from the date to the fiscal year's end, another counts the years the executive is seen in the file as chief executive.

## Code

Follows: [common]

### Stata

```stata
* CEO tenure
* From ExecuComp Annual Compensation. Written by frds Measures.
gen double ceo_tenure = year - year(becameceo) if ceoann == "CEO"
label variable ceo_tenure "CEO tenure"
```

### SAS

```sas
/* CEO tenure */
/* From ExecuComp Annual Compensation. Written by frds Measures. */
data anncomp;
  set anncomp;
  if ceoann = "CEO" and becameceo ne . then ceo_tenure = year - year(becameceo);
  label ceo_tenure = "CEO tenure";
run;
```

### R

```r
# CEO tenure
# From ExecuComp Annual Compensation. Written by frds Measures.
library(dplyr)
df <- df |>
  mutate(ceo_tenure = if_else(!is.na(ceoann) & ceoann == "CEO", year - as.numeric(format(becameceo, "%Y")), NA_real_))
```

### Python

```python
# CEO tenure
# From ExecuComp Annual Compensation. Written by frds Measures.
import pandas as pd
df["ceo_tenure"] = (df["year"] - df["becameceo"].dt.year).where(df["ceoann"] == "CEO")
```

### SQL

```sql
-- CEO tenure
-- From ExecuComp Annual Compensation. Written by frds Measures.
select *,
  case when "ceoann" = 'CEO' then "year" - year("becameceo") end as ceo_tenure
from anncomp
```
