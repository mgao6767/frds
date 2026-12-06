"""Compare the languages' results for each measure, row against row.

Reads runs.json (written by verify.mjs): for each run, the file each language
wrote, with the firm, the period and the measure. Prints, as JSON, for each
run the languages that ran and what is wrong, if anything: never a value.
"""
import json
import sys

import duckdb

runs = json.load(open(sys.argv[1]))
con = duckdb.connect()
out = {}
for run in runs:
    problems = []
    tables = {}
    for lang, path in run["files"].items():
        try:
            con.execute(f"""create or replace table "{lang}" as
                select cast(columns(*) as varchar) from read_csv('{path}', all_varchar=true, nullstr=['', '.', ' ', 'NA', 'NaN', 'nan'], header=true)""")
            names = [d[0] for d in con.execute(f'describe "{lang}"').fetchall()]
            # The columns before the last pick out a row; the last is the measure.
            # A key that is a number is compared as one: 001004 read as text and 1004 read as a number are one firm.
            # A date with a time of midnight after it (a timestamp written out) is the date.
            key = " || '|' || ".join(
                f"""coalesce(cast(try_cast(trim("{n}") as double) as varchar), regexp_replace(trim("{n}"), '^(\\d{{4}}-\\d{{2}}-\\d{{2}})[ T]00:00:00.*$', '\\1'), '')""" for n in names[:-1]
            )
            con.execute(f"""create or replace table "{lang}" as
                select {key} as firm, '' as period, try_cast("{names[-1]}" as double) as value from "{lang}" """)
            rows, distinct, filled = con.execute(f'select count(*), count(distinct (firm, period)), count(value) from "{lang}"').fetchone()
            if rows == 0:
                problems.append(f"{lang} made no rows")
            elif distinct != rows:
                problems.append(f"{lang}: the keys do not pick out one row")
            elif filled == 0:
                problems.append(f"{lang}: every value is missing")
            else:
                tables[lang] = rows
        except Exception as e:  # noqa: BLE001
            problems.append(f"{lang}: unreadable result ({str(e).splitlines()[0][:120]})")
    langs = list(tables)
    for other in langs[1:]:
        first = langs[0]
        differ, either = con.execute(f"""
            select count(*) filter (where a.firm is null or b.firm is null
                    or (a.value is null) <> (b.value is null)
                    or abs(a.value - b.value) > 1e-7 * greatest(1, abs(a.value), abs(b.value))),
                   count(*)
            from "{first}" a full join "{other}" b on a.firm = b.firm and a.period = b.period""").fetchone()
        if differ:
            share = differ / either
            problems.append(f"{first} and {other} differ in {'under 0.1%' if share < 0.001 else f'{share:.1%}'} of rows")
    out[run["key"]] = {"languages": {l: True for l in langs}, "problems": problems}
print(json.dumps(out))
