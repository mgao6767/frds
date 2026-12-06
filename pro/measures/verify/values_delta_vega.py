"""Hold option delta and vega, as run on real data, against the values Coles,
Daniel and Naveen post.

    python values_delta_vega.py <work folder> <deltavega2023_for_posting.xlsx>

<work folder> is verify.mjs's, after it has run option_delta and option_vega:
their results are read from out/, and the shares each executive owns from
aw_shares.csv. The posted file is from https://sites.temple.edu/lnaveen/data/
(columns gvkey, year, coperol, delta, vega, firm_related_wealth).

Their delta counts the shares owned: shares x price / 100 is added to the
option delta here before the two are compared. Their vega is options only.

The values cannot be equal. The posted file is from a later version of their
program than the one posted, on a later copy of the data; their dividend
yield is ExecuComp's and here it is Compustat's; and a grant with under half
a year to expiry has no rate in their program and so drops out, where here
it takes the one-year rate. So the test, fixed before the first run, is of
closeness, over the executive-years from fiscal 2007 that are in both with
both values positive:

  the rank correlation is at least 0.95, and
  the median of |ours - theirs| / theirs is at most 10%.

Only whether each holds is printed, and the strictest step of a short ladder
that does; nothing of the data.
"""
import sys

import duckdb
import pandas as pd

work, posted = sys.argv[1].replace("\\", "/"), sys.argv[2]
theirs = pd.read_excel(posted)
theirs.columns = [c.lower() for c in theirs.columns]
theirs = theirs.rename(columns={"coperol": "co_per_rol"})[["co_per_rol", "year", "delta", "vega"]]
con = duckdb.connect()
con.register("theirs", theirs)
ours = con.execute(f"""
with price as (select co_per_rol, year, max(prccf) as prccf from read_csv('{work}/awards.csv') group by all)
select d.co_per_rol as co_per_rol, d.year as year, d.option_delta + s.shrown_excl_opts * p.prccf / 100 as delta, v.option_vega as vega
from read_csv('{work}/out/option_delta.standard.python.csv') d
join read_csv('{work}/out/option_vega.standard.python.csv') v using (co_per_rol, year)
join price p using (co_per_rol, year)
join read_csv('{work}/aw_shares.csv', nullstr=['', '.', ' ']) s using (co_per_rol, year)
""").df()
both = ours.merge(theirs, on=["co_per_rol", "year"], suffixes=("", "_theirs"))
both = both[both.year >= 2007]

bad = 0
for name in ("delta", "vega"):
    x = both[(both[name] > 0) & (both[f"{name}_theirs"] > 0)]
    if len(x) < 1000:
        print(f"{name}: too few executive-years in both to say")
        bad += 1
        continue
    rank = x[name].corr(x[f"{name}_theirs"], method="spearman")
    off = ((x[name] - x[f"{name}_theirs"]).abs() / x[f"{name}_theirs"]).median()
    holds = rank >= 0.95 and off <= 0.10
    bad += not holds
    rank_step = next((f"at least {s}" for s in (0.999, 0.99, 0.98, 0.95, 0.9) if rank >= s), "below 0.9")
    off_step = next((f"at most {int(s * 100)}%" for s in (0.01, 0.02, 0.05, 0.10, 0.20) if off <= s), "above 20%")
    print(f"{name}: {'close' if holds else 'NOT close'} to the posted values (rank correlation {rank_step}; median difference {off_step})")
sys.exit(1 if bad else 0)
