"""Blueprint's DuckDB under Node, in a process of its own (pro/blueprint/db.mjs starts it): one JSON request a line on
stdin, one JSON answer a line on stdout. Files are only read. A Stata file is
read with pandas (DuckDB has no reader for it) and registered as a view; CSV
and Parquet are read by DuckDB itself.

Requests:
  {"op": "load", "name": "s_x", "path": "..."}   make view s_x of a file
  {"op": "exec", "sql": "..."}                    run a statement
  {"op": "query", "sql": "..."}                   rows of a query
  {"op": "describe", "name": "s_x"}               columns and types of a view
  {"op": "reset"}                                 drop every view (tables, each step's stored data, stay)
"""

import atexit
import json
import os
import sys
import tempfile

import duckdb
import pandas as pd

# Each step's data is stored once, in memory, spilling to a folder of its own (deleted on exit) when it outgrows DuckDB's memory limit.
SPILL = tempfile.mkdtemp(prefix="frds-blueprint-")
con = duckdb.connect()
con.execute(f"set temp_directory = '{SPILL.replace(chr(39), chr(39) * 2)}'")


@atexit.register
def _remove():
    con.close()
    import shutil

    shutil.rmtree(SPILL, ignore_errors=True)

frames = {}  # path -> (mtime, DataFrame), so a large Stata file is read once
views = set()


def answer(x):
    sys.stdout.write(json.dumps(x, default=str) + "\n")
    sys.stdout.flush()


def load(name, path):
    ext = os.path.splitext(path)[1].lower()
    if ext == ".dta":
        mtime = os.path.getmtime(path)
        cached = frames.get(path)
        if not cached or cached[0] != mtime:
            frames[path] = (mtime, pd.read_stata(path, convert_categoricals=False))
        con.register(name + "_df", frames[path][1])
        con.execute(f'create or replace view "{name}" as select * from "{name}_df"')
    elif ext == ".parquet":
        con.execute(f"""create or replace view "{name}" as select * from read_parquet('{path.replace("'", "''")}')""")
    elif ext == ".csv" or path.lower().endswith(".csv.gz"):
        # As pandas and Stata read a CSV: "..." quotes a field, "" is a quote inside one; types from every row, not a sample.
        con.execute(f"""create or replace view "{name}" as select * from read_csv('{path.replace("'", "''")}', quote='"', escape='"', sample_size=-1)""")
    else:
        raise ValueError(f"frds cannot read {ext} files in a blueprint")
    views.add(name)


for line in sys.stdin:
    try:
        r = json.loads(line)
        op = r["op"]
        if op == "load":
            load(r["name"], r["path"])
            answer({"ok": True})
        elif op == "exec":
            con.execute(r["sql"])
            answer({"ok": True})
        elif op == "query":
            cur = con.execute(r["sql"])
            answer({"columns": [d[0] for d in cur.description], "rows": cur.fetchall()})
        elif op == "describe":
            rows = con.execute(f'describe "{r["name"]}"').fetchall()
            answer({"columns": [[c[0], c[1]] for c in rows]})
        elif op == "reset":
            for (v,) in con.execute("select view_name from duckdb_views() where not internal").fetchall():
                con.execute(f'drop view if exists "{v}"')
            views.clear()
            answer({"ok": True})
        else:
            answer({"error": f"unknown op {op}"})
    except Exception as e:  # the request's error, not the process's
        answer({"error": str(e).splitlines()[0][:400]})
