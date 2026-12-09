---
id: sales_concentration
name: Industry sales concentration
area: Industry
table: compustat.funda
fields: [sich, sale, fyear]
aliases: [herf, hhi, herfindahl, concentration]
summary: "The Herfindahl index of sales in the firm's industry: the sum, over the firms of the same three-digit SIC code in the year, of the square of each firm's share of the industry's sales."
choices: [Definition]
range: { min: 0, max: 1 }
---

## Definition

$$
\mathbf{sales\_concentration} = \sum_{\text{same }\left\lfloor \dfrac{\mathit{sich}}{10} \right\rfloor,\ t} \dfrac{\mathit{sale}}{\mathit{ind\_sale}} \times \dfrac{\mathit{sale}}{\mathit{ind\_sale}}
$$

where

- The industry's sales: all firms of the same three-digit SIC code in the year: $\mathbf{ind\_sale} = \sum_{\text{same }\left\lfloor \frac{\mathit{sich}}{10} \right\rfloor,\ t} \mathit{sale}$

## Variants in the literature

| Source | Definition | Where |
|---|---|---|
| [common] | As defined above | — |
| [code:openap] | Differs: The same sum of squared shares, by CRSP's SIC code (four digits, as that code's own comment says) over the firms matched to CRSP, then averaged over the last three years; missing for some regulated industries in their regulated years. | Signals/LegacyStataCode/Predictors/Herf.do |

## Notes

- Between 0 and 1: near 0 for an industry of many small firms, 1 for an industry of one. Every firm of an industry has the same value in a year.
- Over the firms of the file, which are listed firms: private firms' sales are not counted, so industries with large private firms look more concentrated than they are.
- The industry is the three-digit SIC code of Compustat's historical SIC code (sich), which starts in 1987 and is missing for some firms after.
- Papers average the index over the last three years, to smooth it: the code read against does.

## Code

Follows: [common]

### Stata

```stata
* Industry sales concentration
* From Compustat Fundamentals Annual. Written by frds Measures.
* The standard records: industrial format, standardised, domestic, consolidated.
keep if indfmt == "INDL" & datafmt == "STD" & popsrc == "D" & consol == "C"
* A firm that changed its fiscal year end has two records in one fiscal year: the later is kept.
bysort gvkey fyear (datadate): keep if _n == _N
* The sum over the records of the same group and year; missing where the group is, or none has a value.
gen double _group = floor(sich / 10)
gen double _of = sale
bysort _group fyear: egen double ind_sale = total(_of)
by _group fyear: egen long _have = count(_of)
replace ind_sale = . if missing(_group) | _have == 0
drop _group _of _have
label variable ind_sale "The industry's sales: all firms of the same three-digit SIC code in the year"
* The sum over the records of the same group and year; missing where the group is, or none has a value.
gen double _group = floor(sich / 10)
gen double _of = sale / ind_sale * sale / ind_sale
bysort _group fyear: egen double sales_concentration = total(_of)
by _group fyear: egen long _have = count(_of)
replace sales_concentration = . if missing(_group) | _have == 0
drop _group _of _have
label variable sales_concentration "Industry sales concentration"
```

### SAS

```sas
/* Industry sales concentration */
/* From Compustat Fundamentals Annual. Written by frds Measures. */
/* The standard records: industrial format, standardised, domestic, consolidated. */
data funda;
  set funda;
  where indfmt = "INDL" and datafmt = "STD" and popsrc = "D" and consol = "C";
run;
/* A firm that changed its fiscal year end has two records in one fiscal year: the later is kept. */
proc sort data=funda;
  by gvkey fyear datadate;
run;
data funda;
  set funda;
  by gvkey fyear;
  if last.fyear;
run;
/* The sum over the records of the same group and year; missing where the group is, or none has a value. */
data funda;
  set funda;
  _group = floor(sich / 10);
  _of = sale;
run;
proc sql;
  create table _sums as select _group, fyear, sum(_of) as ind_sale from funda where _group is not null group by _group, fyear;
  create table _joined as select a.*, b.ind_sale from funda as a left join _sums as b on a._group = b._group and a.fyear = b.fyear;
quit;
data funda;
  set _joined;
  drop _:;
  label ind_sale = "The industry's sales: all firms of the same three-digit SIC code in the year";
run;
/* The sum over the records of the same group and year; missing where the group is, or none has a value. */
data funda;
  set funda;
  _d3 = ind_sale;
  if _d3 then _q3 = sale / _d3; else _q3 = .;
  _d4 = ind_sale;
  if _d4 then _q4 = sale / _d4; else _q4 = .;
  _group = floor(sich / 10);
  _of = _q4 * _q3;
run;
proc sql;
  create table _sums as select _group, fyear, sum(_of) as sales_concentration from funda where _group is not null group by _group, fyear;
  create table _joined as select a.*, b.sales_concentration from funda as a left join _sums as b on a._group = b._group and a.fyear = b.fyear;
quit;
data funda;
  set _joined;
  drop _:;
  label sales_concentration = "Industry sales concentration";
run;
```

### R

```r
# Industry sales concentration
# From Compustat Fundamentals Annual. Written by frds Measures.
library(dplyr)
# The standard records: industrial format, standardised, domestic, consolidated.
df <- df |> filter(indfmt == "INDL", datafmt == "STD", popsrc == "D", consol == "C")

# A firm that changed its fiscal year end has two records in one fiscal year: the later is kept.
df <- df |>
  group_by(gvkey, fyear) |>
  slice_max(datadate, n = 1, with_ties = FALSE) |>
  ungroup()
# The sum over the records of the same group and year; missing where the group is, or none has a value.
df <- df |>
  group_by(.group = floor(sich / 10), fyear) |>
  mutate(ind_sale = if (all(is.na(sale))) NA_real_ else sum(sale, na.rm = TRUE)) |>
  ungroup() |>
  mutate(ind_sale = if_else(is.na(.group), NA_real_, ind_sale)) |>
  select(-.group)
# The sum over the records of the same group and year; missing where the group is, or none has a value.
df <- df |>
  group_by(.group = floor(sich / 10), fyear) |>
  mutate(sales_concentration = if (all(is.na(sale / na_if(ind_sale, 0) * sale / na_if(ind_sale, 0)))) NA_real_ else sum(sale / na_if(ind_sale, 0) * sale / na_if(ind_sale, 0), na.rm = TRUE)) |>
  ungroup() |>
  mutate(sales_concentration = if_else(is.na(.group), NA_real_, sales_concentration)) |>
  select(-.group)
```

### Python

```python
# Industry sales concentration
# From Compustat Fundamentals Annual. Written by frds Measures.
import numpy as np
import pandas as pd
# The standard records: industrial format, standardised, domestic, consolidated.
df = df[(df["indfmt"] == "INDL") & (df["datafmt"] == "STD") & (df["popsrc"] == "D") & (df["consol"] == "C")].copy()

# A firm that changed its fiscal year end has two records in one fiscal year: the later is kept.
df = df.sort_values("datadate").drop_duplicates(["gvkey", "fyear"], keep="last")
# The sum over the records of the same group and year; missing where the group is, or none has a value.
df["ind_sale"] = (df["sale"]).groupby([np.floor(df["sich"] / 10), df["fyear"]]).transform("sum", min_count=1)
# The sum over the records of the same group and year; missing where the group is, or none has a value.
df["sales_concentration"] = (df["sale"] / df["ind_sale"].where(lambda s: s != 0) * df["sale"] / df["ind_sale"].where(lambda s: s != 0)).groupby([np.floor(df["sich"] / 10), df["fyear"]]).transform("sum", min_count=1)
```

### SQL

```sql
-- Industry sales concentration
-- From Compustat Fundamentals Annual. Written by frds Measures.
-- The standard records: industrial format, standardised, domestic, consolidated.
with records as (
  select *
  from funda
  where "indfmt" = 'INDL' and "datafmt" = 'STD' and "popsrc" = 'D' and "consol" = 'C'
  qualify row_number() over (partition by "gvkey", "fyear" order by "datadate" desc) = 1
),
     step1 as (
  select *, case when floor("sich" / 10) is not null then sum("sale") over (partition by floor("sich" / 10), "fyear") end as "ind_sale"
  from records
)
select *, case when floor("sich" / 10) is not null then sum("sale" / nullif("ind_sale", 0) * "sale" / nullif("ind_sale", 0)) over (partition by floor("sich" / 10), "fyear") end as "sales_concentration"
from step1
```

## References

- [hou2006] Hou and Robinson (2006). Industry Concentration and Average Stock Returns. *Journal of Finance*. doi:10.1111/j.1540-6261.2006.00893.x
