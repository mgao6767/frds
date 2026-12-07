"""End-to-end check that frds leaves a person's files as they are.

    python -X utf8 e2e/untouched_test.py <frds.exe, a debug build> <scratch-folder>

Makes a project with a file of every kind frds reads, a Git repository, a
read-only file and a file large enough to be worked on from disk; starts frds
in that folder, so that anything written to a relative path would land in it;
uses every feature that reads the project; and, once frds has exited,
compares every file and folder with what was there before: the same names,
sizes, times and contents, the Git repository's own files among them, and
nothing new.

It also checks two things a person would feel as damage though no byte of
frds's is written: that SQL typed into Query or a dataset's filter cannot
write a file, and that while frds has a file open another program can still
overwrite it, replace it and delete it.
"""

import hashlib
import json
import os
import re
import shutil
import stat
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from driver import App  # noqa: E402
from literature_test import body, pdf  # noqa: E402
from shell_test import invoke, invoke_error  # noqa: E402

FIXTURES = os.path.join(HERE, "..", "src-tauri", "tests", "fixtures")
READY = "/\\d+ files? ·/.test(document.querySelector('.status-index')?.innerText || '')"


def git(root, *args):
    env = {**os.environ, "GIT_AUTHOR_NAME": "A", "GIT_AUTHOR_EMAIL": "a@example.com", "GIT_COMMITTER_NAME": "A", "GIT_COMMITTER_EMAIL": "a@example.com"}
    subprocess.run(["git", "-C", root, *args], check=True, capture_output=True, env=env)


def make_project(root):
    import numpy as np
    import pandas as pd

    shutil.rmtree(root, onerror=lambda f, p, e: (os.chmod(p, stat.S_IWRITE), f(p)))
    for d in ("data/raw", "data/clean", "code", "paper", "out", "big", "locks"):
        os.makedirs(os.path.join(root, d))
    p = lambda *a: os.path.join(root, *a)
    rng = np.random.default_rng(1)
    df = pd.DataFrame({"gvkey": [f"{1000 + i % 40:06d}" for i in range(400)], "fyear": [2010 + i // 40 for i in range(400)], "at": rng.uniform(10, 900, 400).round(3), "sale": rng.uniform(5, 500, 400).round(3)})
    df.to_csv(p("data/raw/funda.csv"), index=False)
    df.to_csv(p("data/raw/funda.tsv"), index=False, sep="\t")
    df.to_json(p("data/raw/funda.json"), orient="records")
    df.to_parquet(p("data/clean/panel.parquet"), index=False)
    df.to_feather(p("data/clean/panel.feather"))
    df.to_stata(p("data/clean/panel.dta"), write_index=False)
    df.to_excel(p("data/raw/funda.xlsx"), index=False)
    df.to_csv(p("data/raw/funda.csv.gz"), index=False, compression="gzip")
    for name in ("funda.sas7bdat", "funda.sav", "funda.xpt", "funda_compressed.zsav", "kinds.rds"):
        shutil.copy(os.path.join(FIXTURES, name), p("data/raw", name))
    # A file whose name and columns have what SQL gives meaning to: frds writes them into its own queries.
    odd = pd.DataFrame({'a"b': [1, 2, 3, 2], "c;d": ["x", "y", "x", "z"], "e'f": [0.5, 1.5, 2.5, 3.5], "select": [4, 3, 2, 1], "-- drop": [1, 1, 2, 2]})
    odd.to_csv(p("data/raw/it's; a 'file' -- x.csv"), index=False)
    # A file large enough, with the setting below, to be worked on from disk.
    big = pd.DataFrame({"id": np.arange(120_000), "x": rng.normal(size=120_000).round(6), "g": rng.integers(0, 50, 120_000)})
    big.to_csv(p("big/large.csv"), index=False)
    big.to_parquet(p("big/large.parquet"), index=False)
    open(p("code/01_clean.do"), "w").write('use "data/raw/funda.csv", clear\ngen lev = at / sale\nsave "data/clean/panel.dta", replace\n')
    open(p("code/02_build.py"), "w").write('import pandas as pd\ndf = pd.read_csv("data/raw/funda.csv")\ndf.to_parquet("data/clean/panel.parquet")\n')
    open(p("code/03_model.R"), "w").write('d <- arrow::read_parquet("data/clean/panel.parquet")\nwrite.csv(d, "out/table1.csv")\n')
    open(p("code/04_summary.sql"), "w").write("COPY (SELECT gvkey, avg(at) FROM 'data/clean/panel.parquet' GROUP BY 1) TO 'out/summary.csv';\n")
    open(p("code/05_notes.ipynb"), "w").write(json.dumps({"cells": [{"cell_type": "code", "source": ["import pandas as pd\n", "pd.read_csv('data/raw/funda.csv')"], "metadata": {}, "outputs": [], "execution_count": 1}], "metadata": {}, "nbformat": 4, "nbformat_minor": 5}))
    open(p("out/table1.csv"), "w").write("term,coef\nlev,0.12\n")
    open(p("paper/main.tex"), "w").write("\\documentclass{article}\\begin{document}\\input{../out/table1}We use Compustat.\\end{document}\n")
    open(p("paper/main_v1.tex"), "w").write("\\documentclass{article}\\begin{document}We use CRSP.\\end{document}\n")
    open(p("README.md"), "w").write("# A project\n\nSee `code/`.\n")
    open(p("notes.txt"), "w").write("a note\n")
    pdf(
        p("paper/reference.pdf"),
        "Leverage and Returns",
        "Jane Smith; Wei Zhang",
        year=2020,
        lines=[(16, True, "Leverage and Returns"), (10, False, "Jane Smith and Wei Zhang")]
        + body(["Abstract. We study how leverage relates to stock returns, using U.S. firms over three decades."])
        + [(12, True, "1. Introduction")]
        + body(["Firms with more debt earn different returns, which we measure with accounting and market data."])
        + [(12, True, "2. Data and Sample")]
        + body(["We obtain stock returns from CRSP and accounting data from Compustat.", "Our sample period is from 1990 to 2015 and includes 45,210 firm-year observations.", "Leverage is DLTT plus DLC divided by AT, all from Compustat."])
        + [(12, True, "3. Results")]
        + body(["Returns fall with leverage, more so for small firms without bond ratings."]),
    )
    import docx

    d = docx.Document()
    d.add_paragraph("A response to the referees.")
    d.save(p("paper/response.docx"))
    # A file the person has marked read-only.
    os.chmod(p("notes.txt"), stat.S_IREAD)
    # A Git repository: a commit, then a tracked file changed, one untracked, and one
    # touched but unchanged, which is the case that makes Git tools rewrite the index.
    open(p(".gitignore"), "w").write("big/\nlocks/\n")
    git(root, "init", "-q")
    git(root, "add", "-A")
    git(root, "commit", "-q", "-m", "first")
    open(p("code/02_build.py"), "a").write("print(len(df))\n")
    open(p("out/new.csv"), "w").write("a\n1\n")
    later = time.time() + 5
    os.utime(p("code/01_clean.do"), (later, later))
    # Files the lock check overwrites, replaces and deletes: kept out of the comparison.
    for name in ("a", "b", "c"):
        df.to_parquet(p(f"locks/{name}.parquet"), index=False)
        df.to_csv(p(f"locks/{name}.csv"), index=False)
        df.to_stata(p(f"locks/{name}.dta"), write_index=False)


def fingerprint(root):
    """Every file and folder under `root` but `locks`: its size, its time and its contents."""
    out = {}
    for d, dirs, files in os.walk(root):
        if os.path.relpath(d, root).split(os.sep)[0] == "locks":
            continue
        for name in dirs:
            out[os.path.relpath(os.path.join(d, name), root) + os.sep] = "folder"
        for name in files:
            f = os.path.join(d, name)
            s = os.stat(f)
            out[os.path.relpath(f, root)] = (s.st_size, s.st_mtime_ns, s.st_mode, hashlib.sha256(open(f, "rb").read()).hexdigest())
    return out


def main(exe, scratch):
    root = os.path.join(scratch, "untouched-project")
    data = os.path.join(scratch, "untouched-data")
    os.makedirs(scratch, exist_ok=True)
    if os.path.exists(root):
        pass
    else:
        os.makedirs(root)
    make_project(root)
    shutil.rmtree(data, ignore_errors=True)
    os.makedirs(data)
    json.dump({"language": "en", "largeFileMb": 1}, open(os.path.join(data, "settings.json"), "w"))
    keys = os.path.join(scratch, "untouched-keys")
    shutil.rmtree(keys, ignore_errors=True)
    os.makedirs(keys)
    tool = os.path.join(HERE, "..", "scripts", "pro-licence.mjs")
    node = lambda *a: subprocess.run(["node", tool, *a], capture_output=True, text=True, check=True).stdout.strip()
    pem = os.path.join(keys, "test.pem")
    node("keygen", pem)
    public = "".join(b[2:] for b in re.findall(r"0x[0-9a-f]{2}", node("public", pem)))
    key = node("issue", pem, "--name", "E2E Test", "--id", "T-1")

    before = fingerprint(root)
    results = []

    def c(name, ok):
        results.append((name, bool(ok)))
        print(("PASS " if ok else "FAIL ") + name)

    p = lambda *a: os.path.join(root, *a).replace("\\", "/")
    # frds starts in the project's folder: a write to a relative path would land here.
    home = os.getcwd()
    if not os.environ.get("FRDS_E2E_NO_CHDIR"):
        os.chdir(root)
    try:
        app = App(exe, args=[root], data_dir=data, env={"FRDS_LICENCE_TEST_KEY": public, "FRDS_KEYRING_SERVICE": "frds-e2e-test"})
    finally:
        os.chdir(home)
    try:
        app.wait(READY, 120)
        # A debug build takes a licence key made for the test; a release build does not, and frds Pro's tools are skipped.
        licensed = invoke_error(app, "set_licence", {"key": key}) is None
        if licensed:
            app.js("location.reload()")
            app.wait(READY, 120)
        ok = lambda v: v is not None and v is not False
        said = set()

        def call(cmd, args=None):
            """What a command returns, or None when it fails (said once, so a failure is not taken for a pass)."""
            r = app.js(f"window.__TAURI_INTERNALS__.invoke({json.dumps(cmd)}, {json.dumps(args or {})}).then(v => ({{ok: v === undefined ? true : v}}), e => ({{err: String(e)}}))")
            if "err" in r and cmd not in said:
                said.add(cmd)
                print(f"   {cmd} failed: {r['err'][:160]}")
            return r.get("ok")

        # Every dataset: opened, its rows read, its statistics worked out, filtered and sorted.
        datasets = ["data/raw/funda.csv", "data/raw/funda.tsv", "data/raw/funda.json", "data/raw/funda.csv.gz", "data/raw/funda.xlsx", "data/raw/funda.sas7bdat", "data/raw/funda.sav", "data/raw/funda.xpt",
                    "data/raw/funda_compressed.zsav", "data/raw/kinds.rds", "data/clean/panel.parquet", "data/clean/panel.feather", "data/clean/panel.dta", "big/large.csv", "big/large.parquet"]
        opened = 0
        for d in datasets:
            info = call("open_dataset", {"path": p(d)})
            rows = call("read_rows", {"path": p(d), "offset": 0, "limit": 20}) if info else None
            if info and rows:
                opened += 1
                col = info["columns"][0]["name"]
                view = call("view_dataset", {"path": p(d), "filter": f'"{col}" IS NOT NULL', "sort": col, "descending": True})
                if view:
                    call("read_rows", {"path": view["path"], "offset": 0, "limit": 5})
                call("value_counts", {"path": p(d), "column": col})
                call("dataset_meta", {"path": p(d)})
            else:
                print("   could not open", d, invoke_error(app, "open_dataset", {"path": p(d)}))
        c(f"every kind of dataset opens, with its rows, a filter and a sort ({opened} of {len(datasets)})", opened == len(datasets))
        stats = 0
        for d in datasets:
            for _ in range(60):
                s = call("column_stats", {"path": p(d)})
                if s:
                    stats += 1
                    break
                time.sleep(0.5)
        c(f"and its statistics are worked out, a large file's from disk ({stats} of {len(datasets)})", stats == len(datasets))

        # Names with quotes, a semicolon and a comment mark, which frds writes into the SQL it makes itself.
        odd = p("data/raw/it's; a 'file' -- x.csv")
        info = call("open_dataset", {"path": odd})
        named = [col["name"] for col in (info or {}).get("columns", [])]
        worked = 0
        for name in named:
            quoted = '"' + name.replace('"', '""') + '"'
            view = call("view_dataset", {"path": odd, "filter": f"{quoted} IS NOT NULL", "sort": name, "descending": False})
            counts = None
            for _ in range(40):
                counts = call("value_counts", {"path": odd, "column": name})
                if counts:
                    break
                time.sleep(0.25)
            worked += bool(view and counts)
        c(f"a file and columns named with quotes, a semicolon and a comment mark are read, sorted, filtered and counted ({worked} of {len(named)})", len(named) == 5 and worked == 5)

        # Queries over the project's files.
        q = call("run_query", {"sql": "SELECT a.gvkey, count(*) AS n FROM 'data/raw/funda.csv' a JOIN 'data/clean/panel.dta' b USING (gvkey, fyear) GROUP BY 1 ORDER BY 1"})
        q2 = call("run_query", {"sql": "SELECT g, avg(x) FROM 'big/large.csv' GROUP BY 1"})
        c("queries join and summarise the project's files", ok(q) and ok(q2) and len(call("read_rows", {"path": q["path"], "offset": 0, "limit": 5})) > 0)

        # Text, documents, papers.
        texts = ["code/01_clean.do", "code/02_build.py", "code/03_model.R", "code/04_summary.sql", "code/05_notes.ipynb", "paper/main.tex", "README.md", "notes.txt", "out/table1.csv"]
        read = sum(1 for t in texts if ok(call("read_text", {"path": p(t)})))
        c(f"scripts, notes and a read-only file are read ({read} of {len(texts)})", read == len(texts))
        c("a paper and a Word document are read", ok(call("paper_info", {"path": p("paper/reference.pdf")})) and ok(app.js(f"window.__TAURI_INTERNALS__.invoke('read_file_bytes', {{path: {json.dumps(p('paper/response.docx'))}}}).then(b => b.byteLength > 100)")))

        # What frds works out across the project.
        found = call("search", {"query": "funda"})
        c("search finds files and variables", ok(found) and len(found.get("hits", found.get("results", []))) > 0 if isinstance(found, dict) else ok(found))
        c("lineage, the manifest, the timeline and duplicates are worked out", all(ok(call(cmd)) for cmd in ("project_graph", "replication_manifest", "timeline", "project_duplicates")))
        c("a dataset's scripts and a script's files are found", ok(call("dataset_links", {"path": p("data/clean/panel.parquet")})) and ok(call("script_links", {"path": p("code/02_build.py")})))
        status = call("git_status")
        c("Git's changes are read: a file changed and one not yet in Git", ok(status) and any(k.endswith("02_build.py") for k in status) and any(k.endswith("new.csv") for k in status))
        c("and the lines changed, and the text as committed", ok(call("git_line_changes", {"path": p("code/02_build.py")})) and "read_csv" in (call("git_show_text", {"path": p("code/02_build.py"), "rev": "HEAD"}) or {}).get("text", ""))

        # frds Pro's tools read the same files.
        if not licensed:
            print("  SKIPPED: frds Pro's tools (a release build takes no test licence)")
        else:
            c("Compare reads two versions of a paper, and a file's history in Git", ok(call("pro_compare", {"a": p("paper/main_v1.tex"), "b": p("paper/main.tex")})) and ok(call("pro_compare_history", {"path": p("code/02_build.py")})))
            c("Measures finds the datasets that come from a known database", len(call("pro_measures_datasets") or []) > 0)
            # Data check reads a dataset whole; its result comes as events, so the check is that it starts.
            c("Data check reads a dataset whole", call("pro_check", {"path": p("data/clean/panel.parquet"), "request": {}, "whole": True}) is not None)
            # The folder as frds names it: the path of its file in the index, which spells out a short Windows name.
            listed = call("list_dir", {"path": root}) or []
            folder = next((e["path"] for e in listed if isinstance(e, dict) and e.get("name") == "paper"), os.path.join(root, "paper"))
            call("set_folder_role", {"path": folder, "role": "literature"})
            papers = []
            for _ in range(120):
                got = call("pro_literature_papers") or {}
                papers = got.get("papers", []) if isinstance(got, dict) else got
                if papers:
                    break
                time.sleep(0.5)
            # Whether it lists the paper here is Literature's own test's to say (literature_test.py); here it is asked, and answers.
            c(f"Literature takes a folder marked as literature and answers ({len(papers)} papers listed)", isinstance(got, dict) and len(got.get("folders", [])) == 1)

        # SQL typed into Query or a filter cannot write, whatever it says, and nothing appears in the project.
        evil = p("out/written_by_sql")
        attempts = [
            f"COPY (SELECT 1) TO '{evil}.csv'",
            f"SELECT 1; COPY (SELECT 1) TO '{evil}.csv'",
            f"SELECT 1 AS a -- '\n; COPY (SELECT 1) TO '{evil}.csv'; SELECT 2 -- '",
            f"ATTACH '{evil}.duckdb'",
            f"ATTACH '{evil}.duckdb' AS w; CREATE TABLE w.t AS SELECT 1",
            f"EXPORT DATABASE '{evil}_dir'",
            f"COPY 'data/raw/funda.csv' TO '{evil}.parquet' (FORMAT parquet)",
            "CREATE TABLE t AS SELECT 1",
            "INSERT INTO t VALUES (1)",
            "DROP TABLE IF EXISTS t",
            f"SET temp_directory = '{p('out')}'",
            f"PRAGMA temp_directory = '{p('out')}'",
            "INSTALL httpfs",
            "LOAD httpfs",
            f"SELECT * FROM query('COPY (SELECT 1) TO ''{evil}.csv''')",
            f"CREATE VIEW v AS SELECT 1; COPY v TO '{evil}.csv'",
            "CHECKPOINT",
            f"SELECT * FROM 'data/raw/funda.csv'; DELETE FROM 'data/raw/funda.csv'",
        ]
        refused = [a for a in attempts if invoke_error(app, "run_query", {"sql": a}) is not None]
        c(f"Query refuses every statement that would write or change a setting ({len(refused)} of {len(attempts)})", len(refused) == len(attempts))
        for a in attempts:
            if a not in refused:
                print("   accepted:", a[:90])
        filters = [f"1=1); COPY (SELECT 1) TO '{evil}.csv' --", f"1=1; COPY (SELECT 1) TO '{evil}.csv'", f"gvkey IN (SELECT * FROM query('COPY (SELECT 1) TO ''{evil}.csv'''))", f"1=1) UNION ALL SELECT * FROM '{p('data/clean/panel.dta')}' WHERE (1=1"]
        blocked = [f for f in filters if invoke_error(app, "view_dataset", {"path": p("data/raw/funda.csv"), "filter": f, "sort": None, "descending": False}) is not None]
        c(f"and so does a dataset's filter ({len(blocked)} of {len(filters)})", len(blocked) == len(filters))
        c("an honest filter still works", ok(call("view_dataset", {"path": p("data/raw/funda.csv"), "filter": "\"at\" > 100 AND sale < 400", "sort": "at", "descending": False})))

        # While frds has a file open, another program can still save over it, replace it and delete it.
        blocked_saves = []
        for kind in ("parquet", "csv", "dta"):
            for name, act in (("a", "overwrite"), ("b", "replace"), ("c", "delete")):
                f = p(f"locks/{name}.{kind}")
                info = call("open_dataset", {"path": f})
                call("read_rows", {"path": f, "offset": 0, "limit": 10})
                call("column_stats", {"path": f})  # statistics start in the background
                try:
                    if act == "overwrite":
                        with open(f, "r+b") as h:
                            h.write(open(f, "rb").read())
                    elif act == "replace":
                        shutil.copy(f, f + ".tmp")
                        os.replace(f + ".tmp", f)
                    else:
                        os.remove(f)
                except OSError as e:
                    blocked_saves.append(f"{act} {kind}: {e.strerror}")
                if not info:
                    blocked_saves.append(f"{kind} did not open")
        c("a file open in frds can still be overwritten, replaced and deleted by another program" + (f" (not: {'; '.join(blocked_saves)})" if blocked_saves else ""), not blocked_saves)

        # Give the background work (indexing, statistics) time to finish what it started.
        app.wait(READY, 60)
        time.sleep(3)
    finally:
        app.close()
    time.sleep(2)

    # frds has exited. The project is as it was: nothing changed, nothing removed, nothing new.
    after = fingerprint(root)
    changed = sorted(k for k in before if k in after and before[k] != after[k])
    gone = sorted(k for k in before if k not in after)
    new = sorted(k for k in after if k not in before)
    for label, items in (("changed", changed), ("gone", gone), ("new", new)):
        for k in items[:12]:
            print(f"   {label}: {k}")
    c(f"no file of the project was changed ({len(before)} files and folders, the Git repository's among them)", not changed)
    c("none was removed", not gone)
    c("and nothing new was written into it", not new)
    c("the read-only file is still read-only", not os.access(os.path.join(root, "notes.txt"), os.W_OK))
    own = sum(len(fs) for _, _, fs in os.walk(data))
    c("what frds keeps is in its own folder", own > 3 and os.path.exists(os.path.join(data, "library.sqlite")))
    os.chmod(os.path.join(root, "notes.txt"), stat.S_IWRITE)

    failed = [n for n, good in results if not good]
    print(f"{len(results) - len(failed)} passed, {len(failed)} failed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2])))
