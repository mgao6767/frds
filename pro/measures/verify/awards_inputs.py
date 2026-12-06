"""The inputs option delta and vega need that ExecuComp's outstanding awards have not.

    python awards_inputs.py <work folder>

Reads the copies awards.mjs made (aw_*.csv) and writes awards.csv: each grant
an executive holds, with the fiscal year's end date, the stock's volatility,
its dividend yield and a risk-free rate, built as the program of Coles, Daniel
and Naveen builds them (deltavega_2013.txt, and the reconstruction of its
three outside datasets in Morris's equityincentives.sas):

- volatility: the standard deviation of the stock's monthly returns over the
  60 months before the fiscal year begins, times the square root of 12; the
  year's mean where there are fewer than 12 months; winsorised at the 5th and
  95th percentiles of the year.
- dividend yield: the mean of the year's and of up to two years' before,
  winsorised the same way. They take ExecuComp's own yield; that table is not
  to hand here, so this is dividends per share over the closing price, from
  Compustat.
- risk-free rate: the year's mean of the daily Treasury yield of the term
  nearest the grant's remaining life (1 to 10 years; 4, 6, 8 and 9
  interpolated), downloaded from FRED.

Prints nothing of the data.
"""
import os
import sys
import urllib.request

import duckdb

work = sys.argv[1].replace("\\", "/")
con = duckdb.connect()
read = lambda name, types="": f"read_csv('{work}/{name}.csv', nullstr=['', '.', ' ']{types})"

# Treasury yields: the year's mean of each term, as a fraction.
rates = f"{work}/aw_rates"
os.makedirs(rates, exist_ok=True)
for term in (1, 2, 3, 5, 7, 10):
    path = f"{rates}/DGS{term}.csv"
    if not os.path.exists(path):
        request = urllib.request.Request(f"https://fred.stlouisfed.org/graph/fredgraph.csv?id=DGS{term}&cosd=2005-01-01", headers={"User-Agent": "curl"})
        with urllib.request.urlopen(request, timeout=120) as r, open(path, "wb") as f:
            f.write(r.read())
    con.execute(f"create table y{term} as select year(observation_date) as year, round(avg(DGS{term}), 2) as y from read_csv('{path}', nullstr=['', '.']) group by all")
con.execute("""
create table rate as
with wide as (select y1.year, y1.y as r1, y2.y as r2, y3.y as r3, y5.y as r5, y7.y as r7, y10.y as r10
              from y1 join y2 using (year) join y3 using (year) join y5 using (year) join y7 using (year) join y10 using (year))
select year, unnest([1, 2, 3, 4, 5, 6, 7, 8, 9, 10]) as term,
       unnest([r1, r2, r3, round(r3 + (r5 - r3) / 2, 2), r5, round(r5 + (r7 - r5) / 2, 2), r7, round(r7 + (r10 - r7) / 3, 2), round(r7 + (r10 - r7) / 3 * 2, 2), r10]) / 100 as rf
from wide
""")

con.execute(f"""
create table firm as
select gvkey, fyear as year, datadate as fyenddt, date_trunc('month', datadate - interval 11 month)::date as fybegdt, dvpsx_f / nullif(prcc_f, 0) as yield
from {read("aw_funda", ", types={'gvkey': 'VARCHAR', 'datadate': 'DATE'}")}
qualify row_number() over (partition by gvkey, fyear order by datadate desc) = 1
""")
con.execute(f"""create table awards as select * from {read("aw_awards", ", types={'gvkey': 'VARCHAR', 'exdate': 'DATE'}")}""")
con.execute("create table firms as select distinct gvkey, year from awards")

# Volatility, from the 60 months before the fiscal year begins.
con.execute(f"""
create table vol as
select f.gvkey, f.year, count(m.ret) as months, stddev_samp(m.ret) * sqrt(12) as sigma
from firms join firm f using (gvkey, year)
join {read("aw_link", ", types={'gvkey': 'VARCHAR', 'linkdt': 'DATE', 'linkenddt': 'DATE'}")} l
  on l.gvkey = f.gvkey and (l.linkdt <= f.fyenddt or l.linkdt is null) and (f.fyenddt <= l.linkenddt or l.linkenddt is null)
join {read("aw_msf", ", types={'date': 'DATE'}")} m
  on m.permno = l.lpermno and date_diff('month', m.date, f.fybegdt) between 1 and 60
group by all
""")
con.execute("""
create table inputs as
with y as (
  select f.gvkey, f.year, f.fyenddt,
    case when f.yield is not null then (f.yield + coalesce(f1.yield, 0) + case when f1.yield is not null then coalesce(f2.yield, 0) else 0 end)
      / (1 + (f1.yield is not null)::int + (f1.yield is not null and f2.yield is not null)::int) end as yield
  from firms join firm f using (gvkey, year)
  left join firm f1 on f1.gvkey = f.gvkey and f1.year = f.year - 1
  left join firm f2 on f2.gvkey = f.gvkey and f2.year = f.year - 2
), v as (
  select y.*, case when vol.months >= 12 then vol.sigma end as own from y left join vol using (gvkey, year)
), filled as (
  select *, coalesce(own, avg(own) over (partition by year)) as sigma0 from v
)
select gvkey, year, fyenddt,
  greatest(least(sigma0, quantile_cont(sigma0, 0.95) over (partition by year)), quantile_cont(sigma0, 0.05) over (partition by year)) as sigma,
  greatest(least(yield, quantile_cont(yield, 0.95) over (partition by year)), quantile_cont(yield, 0.05) over (partition by year)) as divyield
from filled
""")
con.execute(f"""
copy (
  select a.co_per_rol, a.year, a.opts_unex_exer, a.opts_unex_unexer, round(a.expric, 2) as expric, a.exdate, a.prccf, i.fyenddt, i.sigma, i.divyield, r.rf
  from awards a
  left join inputs i using (gvkey, year)
  left join rate r on r.year = a.year and r.term = greatest(1, least(10, round(date_diff('day', i.fyenddt, a.exdate) / 365.0)))
  order by a.co_per_rol, a.year
) to '{work}/awards.csv' (header)
""")
print("the awards' inputs are built")
