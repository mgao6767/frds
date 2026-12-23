"""End-to-end checks of Literature (frds Pro): a folder marked as literature
from its menu, its PDFs (and those in a folder inside it) read in the
background, the page's list, a paper's findings with the page they come
from, the grid, the line under a paper's title and
the tab beside a dataset, and the library (search, facets, briefs by a model, BibTeX
in and out, notes out, lookups at a server of the test's own); on made-up papers
in a folder of their own, sending nothing out.

    python -X utf8 e2e/literature_test.py <frds.exe> <scratch-folder>

Screenshots go to $FRDS_E2E_SHOTS when it is set.
"""

import http.server
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from driver import App  # noqa: E402
from shell_test import active_tab, invoke, invoke_error, tab_titles, tree_click  # noqa: E402
from compare_test import choose, expand, right_click  # noqa: E402

PAGE = "document.querySelector('.tab-body:not([hidden]) .lit')"
# A tab's settings, beside it (⚙ beside the tabs), and its buttons there.
SET = "document.querySelector('.view-settings')"
GEAR = "document.querySelector('.pane.current .tab-actions [aria-label=\"Settings for this tab\"]')"
FOCUS_BUTTON = "document.querySelector('.pane.current .tab-actions [aria-label=Focus]')"


def pdf(path, title, author, lines, year=None):
    """A one-page PDF of (size, bold, text) lines, top to bottom, or (size, bold, text, x, y) lines placed
    where given, with a title and author in its Info."""
    def esc(s):
        return s.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
    y, ops = 760, []
    for line in lines:
        size, bold, text = line[:3]
        if len(line) == 5:
            x, at = line[3], line[4]
        else:
            y -= size + 8 if bold else size + 4
            x, at = 72, y
        ops.append(f"BT /{'F2' if bold else 'F1'} {size} Tf 1 0 0 1 {x} {at} Tm ({esc(text)}) Tj ET")
    content = "\n".join(ops).encode("latin-1")
    objs = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 4 0 R /F2 5 0 R >> >> /Contents 6 0 R >>",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold >>",
        b"<< /Length %d >>\nstream\n" % len(content) + content + b"\nendstream",
        (f"<< /Title ({esc(title)}) /Author ({esc(author)})" + (f" /CreationDate (D:{year}0101000000)" if year else "") + " >>").encode("latin-1"),
    ]
    out, offsets = bytearray(b"%PDF-1.4\n"), []
    for i, o in enumerate(objs, 1):
        offsets.append(len(out))
        out += b"%d 0 obj\n" % i + o + b"\nendobj\n"
    xref = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objs) + 1)
    out += b"".join(b"%010d 00000 n \n" % o for o in offsets)
    out += b"trailer\n<< /Size %d /Root 1 0 R /Info %d 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (len(objs) + 1, len(objs), xref)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        f.write(out)


def columns(head, left, right, top=700):
    """A title across the page, then two columns side by side, each read top to bottom: (size, bold, text) lines."""
    out = [(s, b, t, 72, 750 - 22 * i) for i, (s, b, t) in enumerate(head)]
    for x, col in ((72, left), (320, right)):
        y = top
        for size, bold, text in col:
            y -= size + 8 if bold else size + 4
            out.append((size, bold, text, x, y))
    return out


def body(text):
    return [(10, False, t) for t in text]


def make_project(root):
    shutil.rmtree(root, ignore_errors=True)
    pdf(
        os.path.join(root, "papers", "cash_holdings.pdf"),
        "Cash Holdings and Credit Supply",
        "Jane Smith; Wei Zhang",
        year=2015,
        lines=[(16, True, "Cash Holdings and Credit Supply"), (10, False, "Jane Smith and Wei Zhang")]
        + body(["Abstract. We study how firms hold cash when banks lend less, using U.S. firms over three decades."])
        + [(12, True, "1. Introduction")]
        + body(["Firms hold cash to insure against shocks to the supply of credit from their banks.", "Prior work uses quoted prices from TAQ to study liquidity, which we do not."])
        + [(12, True, "2. Data and Sample")]
        + body([
            "We obtain stock returns from CRSP and accounting data from Compustat.",
            "Our sample period is from 1990 to 2015 and includes 45,210 firm-year observations.",
            "We exclude financial firms with SIC codes between 6000 and 6999 and utilities.",
            "Cash is CHE divided by AT, both from Compustat.",
        ])
        + [(12, True, "3. Results")]
        + body(["Cash holdings rise when credit supply falls, more so for small firms without bond ratings."]),
    )
    pdf(
        os.path.join(root, "papers", "older", "analyst_forecasts.pdf"),
        "Analyst Forecasts and Disclosure",
        "Li Chen",
        year=2019,
        lines=[(16, True, "Analyst Forecasts and Disclosure"), (10, False, "Li Chen")]
        + [(12, True, "1. Introduction")]
        + body(["Analysts revise their forecasts after firms disclose more about their plans for investment."])
        + [(12, True, "2. Data")]
        + body([
            "We collect analyst forecasts from I/B/E/S and stock returns from CRSP.",
            "The sample covers 2001 to 2019 and consists of 18,300 firm-quarter observations.",
        ]),
    )
    pdf(
        os.path.join(root, "papers", "theory.pdf"),
        "A Model of Precautionary Saving by Firms",
        "Ana Lopez",
        year=2005,
        lines=[(16, True, "A Model of Precautionary Saving by Firms"), (10, False, "Ana Lopez")]
        + [(12, True, "1. Introduction")]
        + body(["We build a model in which a firm saves cash because its future access to credit is uncertain.", "The model predicts that saving rises with the variance of credit supply shocks to the firm."]),
    )
    # Two columns: the data section is in the right one, its sentences running over lines, so it reads
    # right only if each column is read top to bottom before the next.
    pdf(
        os.path.join(root, "papers", "mergers.pdf"),
        "Merger Waves and Credit",
        "Sam Park",
        year=2010,
        lines=columns(
            [(16, True, "Merger Waves and Credit"), (10, False, "Sam Park")],
            [(12, True, "1. Introduction")]
            + body([
                "Mergers come in waves, and the waves",
                "follow the supply of credit to buyers.",
                "We ask whether cheaper credit makes",
                "buyers pay more for their targets.",
                "Buyers with banks that lend more pay",
                "higher premiums in the years after.",
            ]),
            [(12, True, "2. Data")]
            + body([
                "We collect deal terms from SDC",
                "Platinum and stock returns from CRSP.",
                "Our sample period is from 1985 to",
                "2010 and includes 3,214 deals by",
                "public buyers of public targets.",
            ]),
        ),
    )
    # A scan: a page with no text on it.
    pdf(os.path.join(root, "papers", "scanned.pdf"), "A Scanned Paper", "Old Author", [])
    os.makedirs(os.path.join(root, "data"), exist_ok=True)
    with open(os.path.join(root, "data", "crsp_msf.csv"), "w", encoding="utf-8") as f:
        f.write("permno,date,ret\n10001,2001-01-31,0.01\n10002,2001-01-31,-0.02\n")


class FakeModel(http.server.BaseHTTPRequestHandler):
    """An OpenAI-compatible model for the test: for the paper that says "We obtain stock returns from CRSP." it
    finds CRSP only mentioned, quoting the paper; for others it changes nothing.
    It counts the questions it is asked."""

    asked = 0
    briefed = 0

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        FakeModel.asked += 1
        system, user = body["messages"][0]["content"], body["messages"][1]["content"]
        mine = "fund holdings from Morningstar" in user
        if system.startswith("You check"):
            answer = {"databases": [{"id": "crsp", "use": "mentioned", "quote": "We obtain stock returns from CRSP and fund holdings from Morningstar."}] if mine else []}
        elif system.startswith("You are a senior scholar"):
            # A brief: of the cash paper, with a design it rests on; of the others, a theory paper's.
            FakeModel.briefed += 1
            brief = {"tldr": "", "kind": "theory", "jel": [], "jelPrinted": False, "topics": [], "question": "", "motivation": "",
                     "theory": {"framework": "", "mechanism": "", "hypotheses": []},
                     "data": {"sources": [], "sample": "", "unit": "", "observations": "", "periodFrom": 0, "periodTo": 0, "countries": []},
                     "strategy": {"designs": ["theory-model"], "identification": "Propositions proved from the model.", "specification": "", "measures": [{"name": "q", "definition": "the bank's lending"}]},
                     "results": [], "mechanisms": [], "robustness": [], "contribution": [], "limitations": [], "implications": ""}
            if mine:
                brief.update({"tldr": "Do firms hoard cash when their banks lend less? Yes: cash rises 4% of assets.", "kind": "empirical",
                              "jel": ["G32", "G21"], "jelPrinted": True, "topics": ["cash holdings", "credit supply"],
                              "question": "How much cash do firms hold when their banks lend less?", "motivation": "Credit shocks reach firms through their banks.",
                              "theory": {"framework": "Precautionary saving", "mechanism": "Firms save against future credit cuts.", "hypotheses": ["Cash rises after a credit cut"]},
                              "data": {"sources": ["CRSP", "Morningstar"], "sample": "US funds and firms", "unit": "Fund-year", "observations": "30,100 fund-years",
                                       "periodFrom": 1990, "periodTo": 2015, "countries": ["U.S."]},
                              "strategy": {"designs": ["difference-in-differences"], "identification": "Firms whose banks failed against those whose banks did not.",
                                           "specification": "", "measures": [{"name": "Cash", "definition": "Cash over assets"}]},
                              "results": [{"finding": "Firms hold more **cash** after their banks cut credit: $\\beta = 0.04$ on $D_{it}$.", "magnitude": "4% of assets"}],
                              "contribution": [{"literature": "Corporate cash holdings", "advance": "Credit supply as a cause."}],
                              "limitations": ["Bank failures may not be random."], "implications": "Credit supply shapes liquidity, as in Chen (2019); its index D_s^s(x) rises."})
            else:
                brief.update({"tldr": "A model of why firms hold cash.", "question": "Why do firms hold cash?"})
            answer = brief
        else:
            answer = {"databases": []}
        out = json.dumps({"choices": [{"message": {"content": json.dumps(answer)}}]}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(out)))
        self.end_headers()
        self.wfile.write(out)

    def log_message(self, *a):
        pass


class FakeLookup(http.server.BaseHTTPRequestHandler):
    """phds.io and Crossref for the test (a debug build sends lookups here, FRDS_E2E_LOOKUP): the theory
    paper is found as it is; the mergers paper only likely (another year), so it is offered to confirm.
    It keeps what it was asked."""
    asked = []

    def do_GET(self):
        FakeLookup.asked.append(self.path)
        from urllib.parse import parse_qs, urlparse
        u = urlparse(self.path)
        q = (parse_qs(u.query).get("q") or parse_qs(u.query).get("query.bibliographic") or [""])[0]
        if u.path.startswith("/phds/api/search"):
            found = []
            if "Precautionary" in q:
                found = [{"title": "A Model of Precautionary Saving by Firms", "authors": [{"given": "Ana", "family": "Lopez"}], "year": 2005, "journal": "Journal of Made-Up Finance", "doi": "10.1000/made.9"}]
            elif "Merger Waves" in q:
                found = [{"title": "Merger Waves and Credit", "authors": [{"given": "Sam", "family": "Park"}], "year": 2012, "journal": "Review of Made-Up Studies", "doi": "10.1000/made.8"}]
            body = {"papers": found}
        else:
            body = {"message": {"items": []}}
        out = json.dumps(body).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(out)))
        self.end_headers()
        self.wfile.write(out)

    def log_message(self, *a):
        pass


class FakeEmbed(http.server.BaseHTTPRequestHandler):
    """An embedding model for the test: a text's vector counts its words of each meaning, so
    "takeovers" is near a paper on mergers that never says it."""
    GROUPS = [{"cash", "liquidity", "saving"}, {"merger", "mergers", "takeover", "takeovers", "acquisition", "deals"}, {"analyst", "analysts", "forecasts"}, {"bank", "banks", "lending", "credit"}]
    asked = 0

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        FakeEmbed.asked += 1
        data = []
        for i, t in enumerate(body["input"]):
            words = set(re.findall(r"[a-z]+", t.lower()))
            data.append({"index": i, "embedding": [len(words & g) + 0.01 for g in FakeEmbed.GROUPS]})
        out = json.dumps({"data": data}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(out)))
        self.end_headers()
        self.wfile.write(out)

    def log_message(self, *a):
        pass


BIB = """@article{chen2019,
  title = {Analyst Forecasts and Disclosure},
  author = {Chen, Li},
  year = {2019},
  journal = {Journal of Made-Up Accounting},
  doi = {10.1000/made.7}
}
@article{wu2001,
  title = {Bank Lending over the Cycle},
  author = {Wu, Mei and Brown, Tom},
  year = {2001},
  journal = {Journal of Made-Up Banking},
  abstract = {Banks lend less in downturns, and least to small firms.}
}
"""


def library(app):
    return invoke(app, "pro_library") or {}


def lib_paper(app, title):
    return next((p for p in library(app).get("papers", []) if (p.get("title") or "").startswith(title)), None)


def lib_paper_by_id(app, id_):
    return next((p for p in library(app).get("papers", []) if p.get("id") == id_), {})


def to_library(app):
    """Literature from the toolbar: its library."""
    app.js("document.querySelector('.activity-item[aria-label=Literature]').click()")
    app.wait(f"!!{PAGE}?.querySelector('.lib-bar')", 15)


def papers(app):
    return invoke(app, "pro_literature_papers") or {}


def main(exe, scratch):
    root = os.path.join(scratch, "literature-project")
    data = os.path.join(scratch, "literature-data")
    shutil.rmtree(data, ignore_errors=True)
    make_project(root)
    keys = os.path.join(scratch, "literature-keys")
    shutil.rmtree(keys, ignore_errors=True)
    os.makedirs(keys)
    tool = os.path.join(HERE, "..", "scripts", "pro-licence.mjs")
    node = lambda *a: subprocess.run(["node", tool, *a], capture_output=True, text=True, check=True).stdout.strip()
    pem = os.path.join(keys, "test.pem")
    node("keygen", pem)
    public = "".join(b[2:] for b in re.findall(r"0x[0-9a-f]{2}", node("public", pem)))
    key = node("issue", pem, "--name", "E2E Test", "--id", "T-1")
    shots = os.environ.get("FRDS_E2E_SHOTS")
    tour_n = [0]

    def tour(name):
        """With $FRDS_E2E_TOUR set as well, what the user sees, wide and narrow, to look over."""
        if not (shots and os.environ.get("FRDS_E2E_TOUR")):
            return
        tour_n[0] += 1
        app.wait("false", 0.6)
        app.screenshot(os.path.join(shots, f"tour-{tour_n[0]:02d}-{name}-wide.png"))
        app.cdp("Emulation.setDeviceMetricsOverride", {"width": 900, "height": 650, "deviceScaleFactor": 1, "mobile": False})
        app.wait("false", 0.6)
        app.screenshot(os.path.join(shots, f"tour-{tour_n[0]:02d}-{name}-narrow.png"))
        app.cdp("Emulation.clearDeviceMetricsOverride")
        app.wait("false", 0.4)
    lookups = http.server.ThreadingHTTPServer(("127.0.0.1", 0), FakeLookup)
    threading.Thread(target=lookups.serve_forever, daemon=True).start()
    embeds = http.server.ThreadingHTTPServer(("127.0.0.1", 0), FakeEmbed)
    threading.Thread(target=embeds.serve_forever, daemon=True).start()
    # Papers in a folder outside the project, added to the library from its Sources.
    elsewhere = os.path.join(scratch, "literature-elsewhere")
    shutil.rmtree(elsewhere, ignore_errors=True)
    pdf(os.path.join(elsewhere, "bank_runs.pdf"), "Deposit Insurance and Bank Runs", "Ana Ruiz",
        [(16, True, "Deposit Insurance and Bank Runs"), (10, False, "Ana Ruiz")] + body(["Depositors run less where deposits are insured."]), year=2018)
    bib = os.path.join(scratch, "literature-import.bib")
    with open(bib, "w", encoding="utf-8") as f:
        f.write(BIB)
    out = os.path.join(scratch, "literature-export")
    shutil.rmtree(out, ignore_errors=True)
    os.makedirs(out)

    # The keychain is the computer's: keys a test makes go under a name of their own.
    env = {
            "FRDS_LICENCE_TEST_KEY": public,
            "FRDS_KEYRING_SERVICE": "frds-e2e-test",
            "FRDS_E2E_LOOKUP": f"http://127.0.0.1:{lookups.server_address[1]}",
            "FRDS_E2E_PICK_FILE": bib,
            "FRDS_E2E_PICK_FOLDER": out,
            "FRDS_E2E_PICK_SOURCE": elsewhere,
            "FRDS_E2E_EMBED": f"http://127.0.0.1:{embeds.server_address[1]}",
            # Today's backup made again after every change, so the test can restore what it did.
            "FRDS_E2E_BACKUP_SECS": "0",
    }
    app = App(exe, args=[root], data_dir=data, env=env)
    c = app.check
    ready = "/\\d+ files ·/.test(document.querySelector('.status-index')?.innerText || '')"
    try:
        app.wait(ready, 60)
        # The counts come as soon as scripts are linked, which can be before the side bar is drawn.
        app.wait("[...document.querySelectorAll('.tree-row .tree-name')].some(n => n.textContent === 'papers')", 30)
        items = right_click(app, "papers")
        c("without a licence, a folder is not offered as literature", not any("literature" in i for i in items))
        app.js("document.dispatchEvent(new KeyboardEvent('keydown', {key: 'Escape', bubbles: true, cancelable: true}))")
        invoke(app, "set_licence", {"key": key})
        # Publication details found by themselves are checked at the end: off until then.
        auto = {"phds": True, "crossref": True, "auto": False, "email": None, "openalexKey": None}
        invoke(app, "pro_library_lookup_settings_set", {"settings": auto})
        app.js("location.reload()")
        app.wait(ready, 60)

        items = right_click(app, "papers")
        c("with one, a folder's menu offers Use as literature folder", "Use as literature folder" in items)
        choose(app, "Use as literature folder")
        badge = "[...document.querySelectorAll('.tree-row')].find(r => r.querySelector('.tree-name')?.textContent === 'papers')?.querySelector('.role-badge')"
        c("the folder is marked in the side bar", app.wait(f"!!{badge}", 10))
        expand(app, "papers")
        c("and a folder inside it, faintly", app.wait("!![...document.querySelectorAll('.tree-row')].find(r => r.querySelector('.tree-name')?.textContent === 'older')?.querySelector('.role-badge.inherited')", 10))

        # Read in the background.
        done = False
        for _ in range(60):
            p = papers(app)
            if p.get("papers") and not any(x["pending"] for x in p["papers"]):
                done = True
                break
            app.wait("false", 0.5)
        c("all five papers are read, the one in the folder inside it too", done and len(p["papers"]) == 5)
        by = {os.path.basename(x["path"]): x for x in p.get("papers", [])}
        cash = by.get("cash_holdings.pdf", {})
        used = {d["id"] for d in cash.get("databases", [])}
        c("a paper's databases are found: CRSP and Compustat used", {"crsp", "compustat"} <= used)
        c("a database named only in passing (TAQ, in the introduction) is not counted as used", "taq" not in used)
        c("its title comes from the PDF", cash.get("title") == "Cash Holdings and Credit Supply")
        older = by.get("analyst_forecasts.pdf", {})
        c("the other paper uses I/B/E/S", "ibes" in {d["id"] for d in older.get("databases", [])})
        c("the theory paper uses no database", not by.get("theory.pdf", {}).get("databases", []))
        mergers = by.get("mergers.pdf", {})
        c("a two-column paper is read column by column: SDC and CRSP", {"sdc", "crsp"} <= {d["id"] for d in mergers.get("databases", [])})
        c("a PDF with no text is told to be a scan", by.get("scanned.pdf", {}).get("scanned") is True)

        # The page, from the toolbar.
        app.js("document.querySelector('.activity-item[aria-label=Literature]').click()")
        c("Literature opens on its library", app.wait(f"!!{PAGE}?.querySelector('.lib-bar')", 20))
        tour('list')
        c("with no Data or Grid view: only the library", not app.js(f"!!{PAGE}.querySelector('.lit-seg, .lit-grid, .lit-card')"))
        if shots:
            app.screenshot(os.path.join(shots, "literature-page.png"))
        # A paper opened from the side bar: its line shows the data it uses.
        tree_click(app, "cash_holdings.pdf")
        c("a paper opens in a tab of its own", app.wait("(document.querySelector('.tab.active .tab-title') || {}).innerText === 'cash_holdings.pdf' && !!document.querySelector('.tab-body:not([hidden]) .frds-pdf')", 15))
        c("the paper's line shows the data it uses", app.wait("/Data:/.test(document.querySelector('.tab-body:not([hidden]) .lit-line')?.innerText || '') && !!document.querySelector('.tab-body:not([hidden]) .lit-line .lit-chip')", 15))
        if shots:
            app.screenshot(os.path.join(shots, "literature-paper.png"))

        # A dataset: the database it comes from and the papers that use it.
        expand(app, "data")
        app.wait("[...document.querySelectorAll('.tree-row')].some(r => r.innerText.includes('crsp_msf.csv'))", 10)
        tree_click(app, "crsp_msf.csv")
        tab = "[...(document.querySelector('.tab-body:not([hidden])')?.querySelectorAll('.side-tabs button') || [])].find(b => b.innerText === 'Literature')"
        c("a dataset has a Literature tab", app.wait(f"!!{tab}", 20))
        app.js(f"{tab}.click()")
        panel = "document.querySelector('.tab-body:not([hidden]) .lit-panel')"
        c("which says it comes from CRSP and three papers use it", app.wait(f"/CRSP/.test({panel}?.innerText || '') && /3 of 5 papers/i.test({panel}?.innerText || '')", 20))
        if shots:
            app.screenshot(os.path.join(shots, "literature-dataset.png"))

        # A paper changed is read again, and the page open shows it by itself: it is told, it does not poll.
        to_library(app)
        app.wait(f"{PAGE}?.querySelectorAll('.lib-item').length === 5", 30)
        pdf(
            os.path.join(root, "papers", "cash_holdings.pdf"),
            "Cash Holdings and Credit Supply",
            "Jane Smith; Wei Zhang",
            [(16, True, "Cash Holdings and Credit Supply")]
            + body(["Abstract. We study how much cash firms hold when the banks they borrow from lend less to them."])
            + [(12, True, "1. Introduction")]
            + body(["Firms hold cash to insure against shocks to the supply of credit from their banks."])
            + [(12, True, "2. Data")]
            + body(["We obtain stock returns from CRSP and fund holdings from Morningstar.", "Our sample includes 30,100 fund-year observations."])
            + [(12, True, "5. Conclusion")]
            + body(["We conclude that firms hold more cash after their banks cut the credit they supply to them."]),
        )
        again = False
        for _ in range(60):
            cash = next((x for x in papers(app).get("papers", []) if x["path"].endswith("cash_holdings.pdf")), {})
            if "morningstar" in {d["id"] for d in cash.get("databases", [])}:
                again = True
                break
            app.wait("false", 0.5)
        c("a PDF changed on disk is read again", again)
        c("and the page open shows it, without being asked", app.wait(f"/Morningstar/.test({PAGE}.querySelector('.lib-side')?.innerText || '')", 15))

        # A model checks what the rules found (stage 2): a hosted one, the user's own, here a fake.
        model = http.server.ThreadingHTTPServer(("127.0.0.1", 0), FakeModel)
        threading.Thread(target=model.serve_forever, daemon=True).start()
        port = model.server_address[1]
        invoke(app, "pro_literature_model_hosted", {"kind": "openai", "endpoint": f"http://127.0.0.1:{port}/v1", "model": "fake-model", "key": "test-key-not-real"})
        checked = None
        for _ in range(60):
            checked = next((x for x in papers(app).get("papers", []) if x["path"].endswith("cash_holdings.pdf") and x.get("checked")), None)
            if checked:
                break
            app.wait("false", 0.5)
        c("a model set up checks the papers", bool(checked) and FakeModel.asked >= 1)
        c("and overturns a finding only with a quote from the paper", bool(checked) and "db:crsp" in checked.get("modelChanged", []) and "crsp" not in {d["id"] for d in checked.get("databases", [])})
        others = [x for x in papers(app).get("papers", []) if not x["path"].endswith("cash_holdings.pdf") and not x["scanned"]]
        c("a paper whose answers change nothing keeps the rules' findings", all(not x.get("modelChanged") for x in others))
        to_library(app)
        c("its settings are beside the tabs, as every tab's are", app.wait(f"!!{GEAR} && !!{FOCUS_BUTTON} && !{PAGE}.querySelector('.lib-bar [aria-label=Settings], .lib-bar [aria-label=Focus]')", 10))
        app.js(f"{GEAR}.click()")
        c("and which model is in use", app.wait(f"/Model: fake-model/.test({SET}?.innerText || '')", 15))
        tour('settings')
        app.js(f"(() => {{ const p = {SET}.querySelector('.lib-settings'); p.dataset.kept = '1'; {SET}.querySelector('.view-settings-body').scrollTop = 120; window.dispatchEvent(new CustomEvent('frds:focused', {{detail: {{on: false}}}})); }})()")
        c("the settings neither drawn again nor scrolled back when the library redraws", app.wait(f"(() => {{ const p = {SET}?.querySelector('.lib-settings'); const b = {SET}?.querySelector('.view-settings-body'); return !!p && p.dataset.kept === '1' && (b.scrollTop >= 100 || b.scrollHeight <= b.clientHeight + 100); }})()", 5))
        app.js(f"(() => {{ const d = {SET}.querySelector('input[type=email]'); d.focus(); d.value = 'a@b'; window.dispatchEvent(new CustomEvent('frds:focused', {{detail: {{on: false}}}})); }})()")
        c("a setting being typed keeps the keyboard when the library redraws", app.wait(f"document.activeElement === {SET}.querySelector('input[type=email]') && {SET}.querySelector('input[type=email]').value === 'a@b'", 5))
        app.js(f"{SET}.querySelector('input[type=email]').value = ''")
        app.js(f"{SET}.querySelector('.lib-model-pick').click()")
        c("its set-up lists the recommended models and the subscription in use", app.wait(f"/Llama 3.2 3B/.test({SET}?.querySelector('.lit-setup')?.innerText || '') && /In use: fake-model/.test({SET}.querySelector('.lit-setup').innerText)", 15))
        if shots:
            app.screenshot(os.path.join(shots, "literature-model.png"))
        def readable(path):
            # The search index's files are held open while the app runs.
            try:
                with open(path, "rb") as f:
                    return f.read().decode("latin-1")
            except PermissionError:
                return ""

        stored = "".join(readable(os.path.join(dp, f)) for dp, _, fs in os.walk(data) for f in fs if not os.path.join(dp, f).startswith(os.path.join(data, "webview")))
        c("the key is in no file of frds's", "test-key-not-real" not in stored)
        invoke(app, "pro_literature_model_off")
        back = next((x for x in papers(app).get("papers", []) if x["path"].endswith("cash_holdings.pdf")), {})
        c("without the model the rules' findings are back", not back.get("checked") and "crsp" in {d["id"] for d in back.get("databases", [])})
        app.js(f"[...{SET}.querySelectorAll('.lit-setup .lit-link')].find(b => b.innerText === 'Close')?.click()")
        c("the settings come back from choosing a model", app.wait(f"!!{SET}?.querySelector('.lib-model-pick')", 5))
        app.js("document.body.dispatchEvent(new KeyboardEvent('keydown', {key: 'Escape', bubbles: true, cancelable: true}))")
        c("Escape closes a tab's settings", app.wait(f"!{SET}", 5))
        # Papers added by hand or by DOI, from ＋.
        app.js(f"{PAGE}.querySelector('.lib-add').click()")
        app.js("[...document.querySelectorAll('.context-menu .menu-row')].find(b => /Add a paper/.test(b.innerText)).click()")
        app.wait(f"!!{PAGE}.querySelector('.lib-panel .lib-doi')", 5)
        app.js(f"(() => {{ const d = {PAGE}.querySelector('.lib-panel .lib-doi'); d.focus(); d.value = '10.1'; window.dispatchEvent(new CustomEvent('frds:focused', {{detail: {{on: false}}}})); }})()")
        c("a DOI being typed keeps the keyboard when the library redraws", app.wait(f"document.activeElement === {PAGE}.querySelector('.lib-panel .lib-doi') && {PAGE}.querySelector('.lib-panel .lib-doi').value === '10.1'", 5))
        app.js(f"{PAGE}.querySelector('.lib-panel [aria-label=Close]').click()")
        model.shutdown()

        # The library: every project's literature as one library of papers.
        to_library(app)
        items = f"{PAGE}?.querySelectorAll('.lib-item').length"
        c("the library lists the five papers", app.wait(f"{items} === 5", 30))
        theory = lib_paper(app, "A Model of Precautionary")
        c("a paper's record comes from its PDF: title and author", bool(theory) and any("Lopez" in a for a in theory.get("authors", [])))

        def search(q):
            app.js(f"(() => {{ const s = {PAGE}.querySelector('.lib-search'); s.value = {json.dumps(q)}; s.dispatchEvent(new Event('input')); }})()")

        search("Morningstar")
        c("a search finds a paper by its PDF's text", app.wait(f"{items} === 1 && /Cash Holdings/.test({PAGE}.querySelector('.lib-item').innerText)", 15))
        c("with the words matched marked in a passage", app.wait(f"/morningstar/i.test({PAGE}.querySelector('.lib-snippet b')?.innerText || '')", 5))
        search("author:Chen")
        c("author: finds a paper by its author", app.wait(f"{items} === 1 && /Analyst Forecasts/.test({PAGE}.querySelector('.lib-item').innerText)", 15))
        search("")
        app.wait(f"{items} === 5", 10)

        # A paper without a brief yet, and its PDF beside it.
        app.js(f"{PAGE}.querySelector('.lib-back')?.click(); [...{PAGE}.querySelectorAll('.lib-item')].find(b => /Cash Holdings/.test(b.innerText)).click()")
        c("a paper without a brief says so", app.wait(f"/No brief yet/.test({PAGE}?.querySelector('.lib-detail')?.innerText || '')", 15))
        app.js(f"{PAGE}.querySelector('.lib-open .lib-more > summary').click()")
        c("its menu shown whole, not cut off", app.wait(f"(() => {{ const m = {PAGE}.querySelector('.lib-more-menu'), o = {PAGE}.querySelector('.lib-open'); if (!m || !m.offsetParent) return false; const a = m.getBoundingClientRect(), b = o.getBoundingClientRect(); return a.left >= b.left && a.right <= b.right; }})()", 5))
        tour('menu')
        app.js(f"{PAGE}.querySelector('.lib-open .lib-more > summary').click()")
        c("it opens beside the list, the list kept", app.js(f"!!{PAGE}.querySelector('.lib-body.beside .lib-list') && !!{PAGE}.querySelector('.lib-body.beside .lib-open .lib-detail')"))
        app.js(f"{PAGE}.querySelector('.lib-open [aria-label=\\'Open on a page of its own\\']').click()")
        c("or on a page of its own", app.wait(f"!!{PAGE}.querySelector('.lib-body.reading .lib-detail') && !{PAGE}.querySelector('.lib-list')", 5))
        tour('page')
        app.js(f"{PAGE}.querySelector('.lib-open [aria-label=\\'Show beside the list\\']').click()")
        c("and back beside the list", app.wait(f"!!{PAGE}.querySelector('.lib-body.beside .lib-list')", 5))
        app.cdp("Emulation.setDeviceMetricsOverride", {"width": 900, "height": 650, "deviceScaleFactor": 1, "mobile": False})
        c("in a narrow window the paper still shows beside the papers, the facets set aside", app.wait(f"(() => {{ const o = {PAGE}.querySelector('.lib-open').getBoundingClientRect(), b = {PAGE}.querySelector('.lib-body').getBoundingClientRect(); return o.width >= 300 && o.right <= b.right + 1 && !{PAGE}.querySelector('.lib-body > .lib-side').offsetParent; }})()", 5))
        app.cdp("Emulation.setDeviceMetricsOverride", {"width": 640, "height": 650, "deviceScaleFactor": 1, "mobile": False})
        c("and narrower still, the paper alone", app.wait(f"(() => {{ const o = {PAGE}.querySelector('.lib-open').getBoundingClientRect(); return o.width >= 300 && !{PAGE}.querySelector('.lib-body > .lib-middle').offsetParent; }})()", 5))
        app.cdp("Emulation.clearDeviceMetricsOverride")
        app.wait(f"!!{PAGE}.querySelector('.lib-body > .lib-side')?.offsetParent", 5)
        drag = (f"(() => {{ const g = {PAGE}.querySelectorAll('.lib-body > .lib-gutter')[1], r = g.getBoundingClientRect(), x = r.left + 2, y = r.top + 50;"
                f" const ev = (t, x) => g.dispatchEvent(new PointerEvent(t, {{clientX: x, clientY: y, pointerId: 1, bubbles: true}}));"
                f" const w0 = {PAGE}.querySelector('.lib-middle').getBoundingClientRect().width;"
                f" ev('pointerdown', x); ev('pointermove', x + 80); ev('pointerup', x + 80);"
                f" return {PAGE}.querySelector('.lib-middle').getBoundingClientRect().width - w0; }})()")
        c("the list resized by dragging its edge", abs(app.js(drag) - 80) < 3)
        c("and kept at that width", "list" in (app.js("localStorage.getItem('frds.literature.sizes')") or ""))
        c("its PDF not open beside it until asked", app.js(f"!{PAGE}.querySelector('.lib .lit-pdf .frds-pdf')"))
        app.js(f"[...{PAGE}.querySelectorAll('.lib-seg .lit-button')].find(b => b.innerText === 'Both').click()")
        c("with its PDF", app.wait(f"!!{PAGE}.querySelector('.lib-detail') && !!{PAGE}.querySelector('.lib .lit-pdf .frds-pdf')", 20))
        app.js(f"(() => {{ const p = {PAGE}.querySelector('.lib .lit-pdf'); window.__pdfIn = p.parentNode; p.__seen = 0; new MutationObserver(() => p.__seen++).observe(p.parentNode, {{childList: true}}); window.dispatchEvent(new CustomEvent('frds:focused', {{detail: {{on: false}}}})); }})()")
        c("the PDF stays where it was read when the library redraws, not put back", app.wait(f"(() => {{ const p = {PAGE}.querySelector('.lib .lit-pdf'); return !!p && p.parentNode === window.__pdfIn && p.__seen === 0 && !!p.querySelector('.frds-pdf'); }})()", 5))
        tour('both')
        app.js(f"[...{PAGE}.querySelectorAll('.lib-seg .lit-button')].find(b => b.innerText === 'Brief').click()")
        c("and no lists, tags or notes", app.js(f"!{PAGE}.querySelector('.lib-new-list, .lib-note, .lib-tag')"))
        # Focus: Literature alone in the window; Escape gives frds back.
        app.js(f"{FOCUS_BUTTON}.click()")
        c("in focus, Literature has the window to itself", app.wait("!!document.querySelector('.app.focus') && getComputedStyle(document.querySelector('.toolbar')).display === 'none' && !!document.querySelector('.focus-bar .focus-exit')", 5))
        tour('focus')
        app.js("document.querySelector('.focus-bar .tab-gear').click()")
        app.wait(f"!!{SET}?.querySelector('.lib-settings')", 10)
        app.js("document.body.dispatchEvent(new KeyboardEvent('keydown', {key: 'Escape', bubbles: true, cancelable: true}))")
        c("in focus, Escape closes the settings first", app.wait(f"!{SET} && !!document.querySelector('.app.focus') && !!{PAGE}.querySelector('.lib-detail')", 5))
        app.js("document.body.dispatchEvent(new KeyboardEvent('keydown', {key: 'Escape', bubbles: true, cancelable: true}))")
        c("then the paper open", app.wait(f"!!document.querySelector('.app.focus') && !{PAGE}.querySelector('.lib-detail')", 5))
        app.js("document.body.dispatchEvent(new KeyboardEvent('keydown', {key: 'Escape', bubbles: true, cancelable: true}))")
        c("and then gives frds back", app.wait(f"!document.querySelector('.app.focus') && !!{FOCUS_BUTTON}", 5))

        # Papers briefed by the literature model (a fake, as above): grouped by facets, searched by
        # method, country, unit, type, years and JEL code, and read as a one-page brief.
        try:
            invoke(app, "pro_library_briefs", {"on": True})
            c("briefs need a model chosen first", False)
        except Exception:
            c("briefs need a model chosen first", True)
        model = http.server.ThreadingHTTPServer(("127.0.0.1", 0), FakeModel)
        threading.Thread(target=model.serve_forever, daemon=True).start()
        invoke(app, "pro_literature_model_hosted", {"kind": "openai", "endpoint": f"http://127.0.0.1:{model.server_address[1]}/v1", "model": "fake-model", "key": "test-key-not-real"})
        invoke(app, "pro_library_briefs", {"on": True})
        got = {}
        for _ in range(120):
            got = invoke(app, "pro_library").get("briefs", {})
            if got.get("total") and got.get("done") == got.get("total") and not got.get("running"):
                break
            app.wait("false", 0.5)
        c(f"every paper with a PDF is briefed ({got.get('done')} of {got.get('total')}), one question a paper", got.get("total", 0) >= 4 and got.get("done") == got.get("total") and FakeModel.briefed >= 3)
        def found(q):
            for _ in range(20):
                hits = [lib_paper_by_id(app, h["id"]) for h in invoke(app, "pro_library_search", {"query": q})]
                if hits:
                    return [g.get("title") for g in hits]
                app.wait("false", 0.5)
            return []
        c("method:did finds the paper whose brief rests on it", found("method:did") == ["Cash Holdings and Credit Supply"])
        c("country:us, unit:fund, type:empirical, period:2000-2010 and its JEL code find it", all(found(q) == ["Cash Holdings and Credit Supply"] for q in ("country:us", "unit:fund", "type:empirical", "period:2000-2010", "G32")))
        c("and a period outside its sample does not", found("period:2016-2020") == [])
        facet = lambda group, value: f"[...([...{PAGE}.querySelectorAll('.lib-facet')].find(f => f.querySelector('.lib-facet-name').textContent.startsWith({json.dumps(group)}))?.querySelectorAll('.lib-fv') || [])].find(b => b.innerText.includes({json.dumps(value)}))"
        c("the side groups papers by type, field, method and country, with counts", app.wait(f"!!({facet('Type', 'Theory')}) && !!({facet('Field', 'G3 Corporate finance')}) && /1/.test(({facet('Method', 'Difference in differences')})?.innerText || '') && !!({facet('Country', 'United States')})", 15))
        app.js(f"({facet('Method', 'Difference in differences')}).click()")
        c("picking a method shows the papers using it", app.wait(f"{items} === 1 && /Cash Holdings/.test({PAGE}.querySelector('.lib-item').innerText)", 10))
        app.js(f"({facet('Method', 'Difference in differences')}).click()")
        app.wait(f"{items} === 5", 10)
        app.js(f"({facet('Type', 'Theory')}).click()")
        c("and a type the papers of that type", app.wait(f"{items} >= 1 && ![...{PAGE}.querySelectorAll('.lib-item')].some(b => /Cash Holdings/.test(b.innerText))", 10))
        app.js(f"({facet('Type', 'Theory')}).click()")
        app.wait(f"{items} === 5", 10)
        app.js(f"({facet('Brief', 'With a brief')}).click()")
        c("the Brief facet shows the papers with a brief, and only those", app.wait(f"{items} >= 1 && {items} < 5 && [...{PAGE}.querySelectorAll('.lib-item')].every(b => b.querySelector('.lib-tldr'))", 10))
        tour('facets')
        c("its value is marked picked, apart from the places above it", app.js(f"({facet('Brief', 'With a brief')}).getAttribute('aria-checked') === 'true' && getComputedStyle({facet('Brief', 'With a brief')}).backgroundColor !== getComputedStyle({facet('Brief', 'Without a brief')}).backgroundColor && !{PAGE}.querySelector('.lib-scopes .lib-fv') && /Papers/i.test({PAGE}.querySelector('.lib-scopes .lib-side-title').textContent)"))
        app.js(f"({facet('Brief', 'With a brief')}).click()")
        app.wait(f"{items} === 5", 10)
        c("a briefed paper shows its one line in the list", app.wait(f"[...{PAGE}.querySelectorAll('.lib-item')].some(b => /cash rises 4% of assets/.test(b.querySelector('.lib-tldr')?.innerText || ''))", 10))
        app.js(f"{PAGE}.querySelector('.lib-back')?.click(); [...{PAGE}.querySelectorAll('.lib-item')].find(b => /Analyst/.test(b.innerText)).click()")
        app.wait(f"/Analyst/.test({PAGE}?.querySelector('.lib-detail')?.innerText || '')", 10)
        heads = f"[...{PAGE}.querySelectorAll('.lib-detail .lib-sec h3')].map(x => x.textContent).join('|')"
        c("a theory paper's brief has no empirical strategy or measures", app.wait(f"/Theory/.test({PAGE}.querySelector('.lib-detail .lib-kind')?.innerText || '') && !/strategy|Measures/i.test({heads})", 10))
        app.js(f"{PAGE}.querySelector('.lib-back')?.click(); [...{PAGE}.querySelectorAll('.lib-item')].find(b => /Cash Holdings/.test(b.innerText)).click()")
        detail = f"({PAGE}?.querySelector('.lib-detail')?.innerText || '')"
        c("a paper reads as its brief: question, data, strategy, results with their size, contribution, limitations", app.wait(
            f"['How much cash do firms hold', 'Fund-year', '1990–2015', 'United States', 'Difference in differences', '4% of assets', 'Corporate cash holdings', 'Bank failures may not be random'].every(x => {detail}.includes(x))", 15))
        c("maths a model wrote without dollar signs typeset too", app.wait(f"[...{PAGE}.querySelectorAll('.lib-detail .fx-math')].some(m => m.dataset.tex === 'D_s^s(x)' && m.querySelector('.katex'))", 10))
        c("its maths typeset and its bold shown, the paper's text never read as HTML", app.wait(f"!!{PAGE}.querySelector('.lib-results .katex') && {PAGE}.querySelector('.lib-results strong')?.textContent === 'cash' && !/\\$/.test({PAGE}.querySelector('.lib-results').textContent.replace(/\\$\\d/g, ''))", 10))
        tour('brief')
        if shots and os.environ.get("FRDS_E2E_TOUR"):
            app.js(f"{PAGE}.querySelector('.lib-open [aria-label=\\'Open on a page of its own\\']').click()")
            tour("brief-page")
            app.js(f"{PAGE}.querySelector('.lib-detail').scrollTop = 700")
            tour("brief-page-lower")
            app.js(f"{PAGE}.querySelector('.lib-open [aria-label=\\'Show beside the list\\']').click()")
        c("with no quotes from the paper", app.js(f"!{PAGE}.querySelector('.lib-detail .lit-quote')"))
        app.js(f"[...{PAGE}.querySelectorAll('.lib-detail .lib-chip')].find(b => /Difference in differences/.test(b.innerText) && b.tagName === 'BUTTON').click()")
        c("its method a facet picked", app.wait(f"{items} === 1", 10))
        app.js(f"[...{PAGE}.querySelectorAll('.lib-list-head .lit-link')].find(b => /Clear/.test(b.innerText)).click()")
        c("cleared in one click", app.wait(f"{items} === 5", 10))
        before = FakeModel.briefed
        invoke(app, "pro_library_briefs", {"on": False})
        invoke(app, "pro_library_briefs", {"on": True})
        app.wait("false", 2)
        c("a paper briefed is not asked again", FakeModel.briefed == before)
        # A paper's menu on a right click: its brief written again, now, though it has one.
        invoke(app, "pro_library_briefs", {"on": False})
        app.js(f"{PAGE}.querySelector('.lib-back')?.click(); (() => {{ const r = [...{PAGE}.querySelectorAll('.lib-item')].find(b => /Cash Holdings/.test(b.innerText)); const b = r.getBoundingClientRect(); r.dispatchEvent(new MouseEvent('contextmenu', {{bubbles: true, cancelable: true, clientX: b.left + 40, clientY: b.top + 10}})); }})()")
        c("a paper has a menu on a right click", app.wait(f"/Write its brief again/.test(document.querySelector('.context-menu')?.innerText || '') && /Copy BibTeX/.test(document.querySelector('.context-menu').innerText)", 5))
        before = FakeModel.briefed
        app.js("[...document.querySelectorAll('.context-menu .menu-row')].find(b => b.innerText === 'Write its brief again').click()")
        again = False
        for _ in range(40):
            if FakeModel.briefed > before:
                again = True
                break
            app.wait("false", 0.5)
        c("and its brief written again from it, with briefs off", again)
        c("the menu gone once used", app.js("!document.querySelector('.context-menu')"))
        app.js(f"[...{PAGE}.querySelectorAll('.lib-item')].find(b => /Cash Holdings/.test(b.innerText)).click()")
        c("a brief's text can be selected", app.wait(f"getComputedStyle({PAGE}.querySelector('.lib-detail .lib-sec p')).userSelect === 'text'", 10))
        c("a paper it cites that is in the library is linked to it", app.wait(f"{PAGE}.querySelector('.lib-detail a.lib-ref')?.classList.contains('in')", 10))
        app.js(f"{PAGE}.querySelector('.lib-detail a.lib-ref').click()")
        c("and opens it", app.wait(f"/Analyst Forecasts/.test({PAGE}.querySelector('.lib-detail h1')?.innerText || '')", 10))
        invoke(app, "pro_library_briefs", {"on": True})
        # The instructions to the model, read and changed in the settings; every brief written again.
        ins = invoke(app, "pro_library_brief_instructions")
        c("the settings give frds's instructions to the model", "senior scholar" in ins.get("frds", "") and ins.get("own") is None)
        invoke(app, "pro_library_brief_instructions_set", {"text": "You are a senior scholar. Keep every part short."})
        c("the user's own instructions are kept", invoke(app, "pro_library_brief_instructions").get("own") == "You are a senior scholar. Keep every part short.")
        app.wait("false", 1.1)
        invoke(app, "pro_library_briefs_again")
        again = False
        for _ in range(60):
            if FakeModel.briefed - before >= 4:
                again = True
                break
            app.wait("false", 0.5)
        c("and every brief written again with them", again)
        invoke(app, "pro_library_brief_instructions_set", {"text": None})
        invoke(app, "pro_library_briefs", {"on": False})
        invoke(app, "pro_literature_model_off")
        model.shutdown()
        if shots:
            app.screenshot(os.path.join(shots, "literature-library.png"))

        # What is typed stays while the library changes around it.
        cash = lib_paper(app, "Cash Holdings")
        app.js(f"{PAGE}.querySelector('.lib-back')?.click(); [...{PAGE}.querySelectorAll('.lib-item')].find(b => /Analyst Forecasts/.test(b.innerText)).click()")
        app.wait(f"/Analyst Forecasts/.test({PAGE}.querySelector('.lib-detail h1')?.innerText || '')", 10)
        app.js(f"[...{PAGE}.querySelectorAll('.lib-detail .lit-link')].find(b => b.textContent === 'Edit').click()")
        app.wait(f"!!{PAGE}.querySelector('.lib-detail .lib-form input')", 10)
        app.js(f"{PAGE}.querySelector('.lib-detail .lib-form input').value = 'half a title'")
        invoke(app, "pro_library_tags", {"id": cash["id"], "tags": ["liquidity"]})
        app.wait("false", 1.5)
        c("a form being filled in is kept while the page is drawn again", app.js(f"{PAGE}.querySelector('.lib-detail .lib-form input')?.value") == "half a title")
        tour('edit')
        app.js(f"[...{PAGE}.querySelectorAll('.lib-detail .lit-button')].find(b => b.innerText === 'Cancel').click()")

        # BibTeX in: a paper in the library filled in, a paper without a PDF added.
        app.js(f"{PAGE}.querySelector('.lib-add').click()")
        app.wait("[...document.querySelectorAll('.context-menu .menu-row')].some(b => /Import BibTeX/.test(b.innerText))", 10)
        app.js("[...document.querySelectorAll('.context-menu .menu-row')].find(b => /Import BibTeX/.test(b.innerText)).click()")
        c("a BibTeX file imported says what it did", app.wait(f"/1 new, 1 already/.test({PAGE}?.querySelector('.lib-flash')?.innerText || '')", 15))
        c("a paper without a PDF joins the library", app.wait(f"{items} === 6", 15))
        chen = lib_paper(app, "Analyst Forecasts")
        c("an entry for a paper there fills in what it lacked", bool(chen) and chen.get("doi") == "10.1000/made.7" and chen.get("venue") == "Journal of Made-Up Accounting")
        search("downturns")
        c("a paper without a PDF is searched by its abstract", app.wait(f"{items} === 1 && /Bank Lending/.test({PAGE}.querySelector('.lib-item').innerText)", 15))
        search("")
        app.wait(f"{items} === 6", 10)

        # Lookups: sent to the test's server, never out.
        for t in ("A Model of Precautionary", "Merger Waves"):
            app.js(f"{PAGE}.querySelector('.lib-back')?.click(); [...{PAGE}.querySelectorAll('.lib-item')].find(b => b.innerText.includes({json.dumps(t)})).querySelector('.lib-check').click()")
        app.js(f"[...{PAGE}.querySelectorAll('.lib-batch .lit-button')].find(b => b.innerText === 'Find publication details').click()")
        c("a lookup first says what is sent and where", app.wait(f"/phds.io, Crossref/.test({PAGE}.querySelector('.lib-panel')?.innerText || '') && /Precautionary/.test({PAGE}.querySelector('.lib-sends')?.innerText || '')", 10))
        tour('lookup')
        app.js(f"[...{PAGE}.querySelectorAll('.lib-panel .lit-button')].find(b => b.innerText === 'Find publication details for 2 papers').click()")
        done = False
        for _ in range(40):
            v = library(app)
            if not v.get("lookup", {}).get("running") and all(lib_paper(app, t).get("lookup") for t in ("A Model of Precautionary", "Merger Waves")):
                done = True
                break
            app.wait("false", 0.5)
        theory, mergers = lib_paper(app, "A Model of Precautionary"), lib_paper(app, "Merger Waves")
        c("a lookup is asked of phds.io by title", done and any(a.startswith("/phds/api/search") and "Precautionary" in a for a in FakeLookup.asked))
        c("a record that agrees fills in the paper: its journal and DOI, confirmed", theory.get("lookup") == "found" and theory.get("venue") == "Journal of Made-Up Finance" and theory.get("doiChecked"))
        c("one only likely is offered, not taken", mergers.get("lookup") == "offered" and not mergers.get("venue"))
        app.js(f"{PAGE}.querySelector('.lib-back')?.click(); [...{PAGE}.querySelectorAll('.lib-side-item')].find(b => /Details to confirm/.test(b.innerText))?.click()")
        app.wait(f"{items} === 1", 10)
        app.js(f"{PAGE}.querySelector('.lib-back')?.click(); {PAGE}.querySelector('.lib-item').click()")
        c("the paper shows the record offered", app.wait(f"/Review of Made-Up Studies/.test({PAGE}.querySelector('.lib-offer')?.innerText || '')", 15))
        tour('offer')
        app.js(f"[...{PAGE}.querySelectorAll('.lib-offer .lit-button')].find(b => b.innerText === 'It is').click()")
        c("and taken when confirmed", app.wait("false", 1.5) or (lib_paper(app, "Merger Waves") or {}).get("venue") == "Review of Made-Up Studies")
        c("no lookup sent an email or a PDF's text", all("mailto" not in a and "Morningstar" not in a for a in FakeLookup.asked))
        # Turned on, the papers lacking their details have them found without being asked.
        asked = len(FakeLookup.asked)
        invoke(app, "pro_library_lookup_settings_set", {"settings": {**auto, "auto": True}})
        found = False
        for _ in range(40):
            if any("Precautionary" not in a and "Merger" not in a for a in FakeLookup.asked[asked:]):
                found = True
                break
            app.wait("false", 0.5)
        c("publication details are found in the background once on", found)
        for _ in range(40):
            if not library(app).get("lookup", {}).get("running"):
                break
            app.wait("false", 0.5)
        app.js(f"{PAGE}.querySelector('.lib-back')?.click(); [...{PAGE}.querySelectorAll('.lib-side-item')].find(b => /All papers/.test(b.innerText)).click()")

        # A paper's details edited on the page, and kept from lookups.
        app.js(f"{PAGE}.querySelector('.lib-back')?.click(); [...{PAGE}.querySelectorAll('.lib-item')].find(b => /Bank Lending/.test(b.innerText)).click()")
        app.wait(f"/Bank Lending/.test({PAGE}.querySelector('.lib-detail h1')?.innerText || '')", 10)
        app.js(f"[...{PAGE}.querySelectorAll('.lib-detail .lit-link')].find(b => b.textContent === 'Edit').click()")
        app.wait(f"!!{PAGE}.querySelector('.lib-detail .lib-form')", 10)
        app.js(f"(() => {{ const f = [...{PAGE}.querySelectorAll('.lib-detail .lib-field')].find(l => l.innerText.startsWith('Year')).querySelector('input'); f.value = '2002'; }})()")
        app.js(f"[...{PAGE}.querySelectorAll('.lib-detail .lit-button')].find(b => b.innerText === 'Save').click()")
        wu = None
        for _ in range(20):
            wu = lib_paper(app, "Bank Lending")
            if wu and wu.get("year") == 2002:
                break
            app.wait("false", 0.5)
        c("a paper's details are edited on the page", bool(wu) and wu.get("year") == 2002 and wu.get("authors") == ["Wu, Mei", "Brown, Tom"] and wu.get("venue") == "Journal of Made-Up Banking")
        app.js(f"{PAGE}.querySelector('.lib-back')?.click(); (() => {{ const a = {PAGE}.querySelector('.lib-list-head input[type=checkbox]'); a.click(); }})()")
        c("all the papers shown are picked at once", app.wait(f"/6 selected/.test({PAGE}.querySelector('.lib-batch')?.innerText || '')", 5))
        app.js(f"[...{PAGE}.querySelectorAll('.lib-batch .lit-link')].find(b => b.innerText === 'Clear').click()")

        # Search by meaning: off at first, turned on in the settings, a model of the test's own.
        search("takeovers")
        c("without search by meaning, a word no paper has finds none", app.wait(f"{items} === 0", 10))
        search("")
        app.wait(f"{items} === 6", 10)
        app.js(f"{GEAR}.click()")
        c("the settings say what search by meaning downloads and that it runs here", app.wait(f"/146 MB/.test({SET}?.querySelector('.lib-meaning')?.innerText || '') && /nothing is sent/.test({SET}.querySelector('.lib-meaning').innerText)", 10))
        tour('meaning')
        app.js(f"{SET}.querySelector('input[type=email]').value = 'typed@example.org'")
        app.js(f"{SET}.querySelector('.lib-meaning input[type=checkbox]').click()")
        ready = False
        for _ in range(40):
            m = library(app).get("meaning", {})
            if m.get("on") and m.get("ready"):
                ready = True
                break
            app.wait("false", 0.5)
        c("turned on, the papers are given their vectors", ready and FakeEmbed.asked >= 1)
        c("and the settings say it is on", app.wait(f"/On: searches find papers by meaning/.test({SET}.querySelector('.lib-meaning')?.innerText || '') && {SET}.querySelector('.lib-meaning input').checked", 10))
        c("what was typed in the settings stays while it starts", app.js(f"{SET}.querySelector('input[type=email]').value") == "typed@example.org")
        # The settings beside a paper open: kept as frds changes around them, and closed first by Escape.
        app.js(f"[...{PAGE}.querySelectorAll('.lib-item')][0].click()")
        app.wait(f"!!{PAGE}.querySelector('.lib-detail')", 10)
        app.js(f"(() => {{ const p = {SET}.querySelector('.lib-settings'); p.dataset.kept = '2'; {SET}.querySelector('input[type=email]').value = 'kept@example.org'; }})()")
        for _ in range(2):
            app.js("document.body.dispatchEvent(new KeyboardEvent('keydown', {key: 'b', ctrlKey: true, bubbles: true, cancelable: true}))")
            app.wait("false", 0.5)
        c("a tab's settings are not drawn again as frds changes around them", app.wait(f"{SET}?.querySelector('.lib-settings')?.dataset.kept === '2' && {SET}.querySelector('input[type=email]').value === 'kept@example.org'", 5))
        app.js("document.body.dispatchEvent(new KeyboardEvent('keydown', {key: 'Escape', bubbles: true, cancelable: true}))")
        c("Escape closes the settings before the paper open", app.wait(f"!{SET} && !!{PAGE}.querySelector('.lib-detail')", 5))
        # The same settings as a page of frds's Settings, from ↗.
        app.js(f"{GEAR}.click()")
        app.wait(f"!!{SET}?.querySelector('.lib-settings')", 10)
        app.js(f"{SET}.querySelector('[aria-label=Settings]').click()")
        c("a tab's settings are also a page of frds's Settings", app.wait("!!document.querySelector('.tab-body:not([hidden]) .settings-pages button.on') && /Literature/.test(document.querySelector('.tab-body:not([hidden]) .settings-pages button.on').innerText) && !!document.querySelector('.tab-body:not([hidden]) .settings-page .lib-model-pick')", 15))
        tour('central-settings')
        app.js("document.querySelector('.activity-item[aria-label=Literature]').click()")
        app.wait(f"!!{PAGE}?.querySelector('.lib-search')", 10)
        search("takeovers")
        c("a search finds a paper that means it in other words", app.wait(f"{items} >= 1 && /Merger Waves/.test({PAGE}.querySelector('.lib-item').innerText) && /Matched by meaning/.test({PAGE}.querySelector('.lib-item').innerText)", 15))
        search("author:Park takeovers")
        c("a search with a field matches words only", app.wait(f"{items} === 0", 10))
        search("")
        invoke(app, "pro_library_meaning", {"on": False})
        search("takeovers")
        c("turned off, words only again", app.wait(f"{items} === 0", 10))
        search("")
        app.wait(f"{items} === 6", 10)
        embeds.shutdown()

        # A paper cited: its key, BibTeX and reference copied.
        lib_click = f"[...{PAGE}.querySelectorAll('.lib-item')].find(i => /Cash Holdings/.test(i.innerText)).click()"
        app.js(lib_click)
        app.wait(f"[...{PAGE}.querySelectorAll('.lib-detail .lit-button')].some(b => b.innerText === 'Cite')", 10)
        app.js(f"[...{PAGE}.querySelectorAll('.lib-detail .lit-button')].find(b => b.innerText === 'Cite').click()")
        c("a paper offers its citation to copy", app.wait(f"!!{PAGE}.querySelector('.lib-cite')", 10))
        tour('cite')
        cite = invoke(app, "pro_library_cite", {"id": cash["id"]})
        c("as a key kept from then on, BibTeX and an author-date reference", cite["key"] == invoke(app, "pro_library_cite", {"id": cash["id"]})["key"] and cite["bibtex"].startswith("@") and cite["key"] in cite["bibtex"] and "Cash Holdings and Credit Supply" in cite["reference"])
        app.js(f"[...{PAGE}.querySelectorAll('.lib-cite .lit-button')].find(b => b.innerText === 'BibTeX').click()")
        c("copying says so", app.wait(f"/BibTeX copied/.test({PAGE}.innerText)", 10))

        # Papers removed together: only those without a PDF.
        extra = invoke(app, "pro_library_add", {"reference": {"title": "A Paper Added to Remove", "authors": []}})
        gone = invoke(app, "pro_library_remove_many", {"ids": [extra, cash["id"]]})
        c("papers removed together are only those without a PDF", gone == 1 and lib_paper(app, "A Paper Added") is None and lib_paper(app, "Cash Holdings") is not None)

        # BibTeX and notes out, as new files in a folder picked.
        invoke(app, "pro_library_export", {"papers": [p["id"] for p in library(app)["papers"]], "name": "library"})
        bibs = [f for f in os.listdir(out) if f.endswith(".bib")]
        text = open(os.path.join(out, bibs[0]), encoding="utf-8").read() if bibs else ""
        c("the library exports as BibTeX", len(bibs) == 1 and text.count("@") == 6 and "10.1000/made.9" in text)
        n = invoke(app, "pro_library_export_notes")
        notes = [os.path.join(dp, f) for dp, _, fs in os.walk(out) for f in fs if f.endswith(".md")]
        c("and as notes, one a paper, linked", bool(n) and len(notes) >= 6 and any("[[" in open(x, encoding="utf-8").read() for x in notes))
        before = set(os.listdir(out))
        invoke(app, "pro_library_export", {"papers": [cash["id"]], "name": "library"})
        c("an export never writes over a file", len(set(os.listdir(out))) == len(before) + 1)
        lookups.shutdown()

        # The folder is the way in: a PDF put in it appears and is briefed, with nothing clicked.
        model = http.server.ThreadingHTTPServer(("127.0.0.1", 0), FakeModel)
        threading.Thread(target=model.serve_forever, daemon=True).start()
        invoke(app, "pro_literature_model_hosted", {"kind": "openai", "endpoint": f"http://127.0.0.1:{model.server_address[1]}/v1", "model": "fake-model", "key": "test-key-not-real"})
        invoke(app, "pro_library_briefs", {"on": True})
        pdf(os.path.join(root, "papers", "dropped.pdf"), "Dividends and Credit Lines", "Kim Lee",
            [(16, True, "Dividends and Credit Lines"), (10, False, "Kim Lee"), (12, True, "1. Introduction")]
            + body(["Firms with credit lines pay more of their earnings as dividends.", "We use data on credit lines from loan filings for every listed firm."]),
            year=2021)
        dropped = None
        for _ in range(90):
            dropped = lib_paper(app, "Dividends and Credit Lines")
            if dropped and dropped.get("tldr"):
                break
            app.wait("false", 0.5)
        c("a PDF put in the literature folder appears in the library", bool(dropped))
        c("and is briefed, with nothing clicked", bool(dropped) and bool(dropped.get("tldr")))
        invoke(app, "pro_library_briefs", {"on": False})
        invoke(app, "pro_literature_model_off")
        model.shutdown()

        # Sources: where the papers come from, each shown, picked, left out for now, added and stopped.
        to_library(app)
        side = f"{PAGE}.querySelector('.lib-side .lib-sources')"
        # A paper still open beside the list takes the side bar's room.
        app.js(f"{PAGE}.querySelector('.lib-back')?.click()")
        c("the side bar lists the library's sources", app.wait(f"{side}?.querySelector('.lib-src')?.getClientRects().length > 0", 15))
        names = app.js(f"[...{side}.querySelectorAll('.lib-src')].map(b => b.innerText.replace(/\\s+/g, ' ').trim())") or []
        c("this project's literature folder, named and placed, first", bool(names) and names[0].startswith("papers This project"), names)
        c("and the papers imported from BibTeX", any(n.startswith("Imported") for n in names))
        fits = f"[...{side}.querySelectorAll('.lib-src')].every(b => b.scrollWidth <= b.clientWidth + 1)"
        c("each source fits the side bar", app.js(fits))
        app.js(f"{side}.querySelector('.lib-sources-manage').click()")
        sources = f"{SET}?.querySelector('.lib-sources-set')"
        c("Manage… opens the library's settings at Sources, first", app.wait(f"!!{sources} && {SET}.querySelector('.settings-section') === {sources}", 10))
        tour('sources')
        # A folder outside every project, added from there.
        app.js(f"[...{sources}.querySelectorAll('.lit-button')].find(b => b.innerText === 'Add folder…').click()")
        c("Add folder… says what it did", app.wait(f"/bank_runs|literature-elsewhere/.test(document.querySelector('.lib-flash')?.innerText || '') && /is in the library/.test(document.querySelector('.lib-flash')?.innerText || '')", 15))
        place = None
        for _ in range(60):
            place = next((x for x in library(app).get("sources", []) if x["kind"] == "place"), None)
            if place and place["papers"] == 1 and lib_paper(app, "Deposit Insurance"):
                break
            app.wait("false", 0.5)
        c("a folder outside the project is a source of its own, not in a project", bool(place) and place["projects"] == [] and place["on"])
        c("and its paper is read into the library", bool(lib_paper(app, "Deposit Insurance")))
        c("the settings list it, with its path", app.wait(f"[...{sources}.querySelectorAll('.lib-src-path')].some(p => /literature-elsewhere/.test(p.innerText))", 10))
        app.js("document.body.dispatchEvent(new KeyboardEvent('keydown', {key: 'Escape', bubbles: true, cancelable: true}))")
        app.wait(f"!{SET}", 5)
        # Picked in the side bar, as a facet's value is: only its papers.
        app.js(f"[...{side}.querySelectorAll('.lib-src')].find(b => /literature-elsewhere/.test(b.innerText)).click()")
        c("a source picked shows only its papers", app.wait(f"{items} === 1 && /Deposit Insurance/.test({PAGE}.querySelector('.lib-item').innerText)", 10))
        c("marked as picked", app.js(f"[...{side}.querySelectorAll('.lib-src')].find(b => /literature-elsewhere/.test(b.innerText)).getAttribute('aria-checked') === 'true'"))
        app.js(f"[...{side}.querySelectorAll('.lit-link')].find(b => b.innerText === 'Clear').click()")
        all_n = len(library(app)["papers"])
        c("Clear shows every source's papers again", app.wait(f"{items} === {all_n}", 10))
        # Left out for now: hidden, not briefed, kept.
        kept = invoke(app, "library_count")
        invoke(app, "pro_library_source_on", {"key": place["key"], "on": False})
        c("a source left out takes its papers out of the list", app.wait(f"{items} === {all_n - 1}", 10) and lib_paper(app, "Deposit Insurance") is None)
        c("but keeps them", invoke(app, "library_count") == kept)
        c("the side bar no longer lists it", app.wait(f"![...{side}.querySelectorAll('.lib-src')].some(b => /literature-elsewhere/.test(b.innerText))", 10))
        c("and briefs leave it out", (library(app).get("briefs") or {}).get("total") == all_n - 1 - sum(1 for p in library(app)["papers"] if p["copies"] == 0))
        c("Sources (Manage…) still lists it, switched off", any(x["key"] == place["key"] and not x["on"] for x in library(app).get("sources", [])))
        app.js(f"{side}.querySelector('.lib-sources-manage').click()")
        c("saying it is left out", app.wait(f"[...({SET}?.querySelectorAll('.lib-src-row.off') || [])].some(r => /literature-elsewhere/.test(r.innerText) && /Left out/.test(r.innerText) && !r.querySelector('input').checked)", 10))
        how = app.js(f"{SET}.querySelector('.lib-src-how')?.innerText || ''")
        c("Sources tells the two apart: switched off for now, nothing lost; Stop using forgets the folder", "nothing is lost" in how and "forget a folder" in how)
        c("the switch says what it means", "Switch on to bring" in (app.js(f"[...{SET}.querySelectorAll('.lib-src-row')].find(r => /literature-elsewhere/.test(r.innerText)).querySelector('input').title") or ""))
        tour('sources-left-out')
        app.js(f"[...{SET}.querySelectorAll('.lib-src-row')].find(r => /literature-elsewhere/.test(r.innerText)).querySelector('input').click()")
        c("switched on, it says the papers are back", app.wait("/is back in the library: 1 paper/.test(document.querySelector('.lib-flash')?.innerText || '')", 10))
        app.js("document.body.dispatchEvent(new KeyboardEvent('keydown', {key: 'Escape', bubbles: true, cancelable: true}))")
        app.wait(f"!{SET}", 5)
        c("put back, its paper is back at once", app.wait(f"{items} === {all_n}", 10) and bool(lib_paper(app, "Deposit Insurance")))
        again = invoke(app, "pro_library_source_add")
        c("a folder added twice is said to be there already", bool(again) and again["already"] is True)
        # In Chinese: the side bar's sources and Sources' words fit, none cut off.
        s0 = invoke(app, "get_settings")
        invoke(app, "set_settings", {"settings": {**s0, "language": "zh-CN"}})

        def reload_to_library():
            """The window loaded again (asked while it loads, it may not answer), then the library, by
            its activity in either language."""
            app.js("location.reload()")
            for _ in range(120):
                try:
                    if app.js("document.readyState === 'complete' && !!document.querySelector('.activity-item')"):
                        break
                except KeyError:
                    pass
                time.sleep(0.5)
            app.js("[...document.querySelectorAll('.activity-item')].find(a => /Literature|文献/.test(a.getAttribute('aria-label') || '')).click()")
            app.wait(f"!!{PAGE}?.querySelector('.lib-bar')", 20)

        reload_to_library()
        app.wait(f"!!{side}?.querySelector('.lib-src')", 15)
        c("in Chinese, the side bar names its sources", app.js(f"/来源/.test({side}.innerText) && /管理…/.test({side}.innerText)"))
        c("and each source fits", app.js(fits))
        app.js(f"{side}.querySelector('.lib-sources-manage').click()")
        app.wait(f"!!{sources}", 10)
        c("Sources tells the two apart in Chinese", app.js(f"/关闭/.test({sources}.innerText) && /停止使用/.test({sources}.innerText) && /重新扫描/.test({sources}.innerText)"))
        cut = f"[...{sources}.querySelectorAll('button, .setting-text > div:first-child')].filter(b => b.scrollWidth > b.clientWidth + 1).length"
        c("no button or name in Sources is cut off in Chinese", app.js(cut) == 0)
        tour('sources-zh')
        app.js("document.body.dispatchEvent(new KeyboardEvent('keydown', {key: 'Escape', bubbles: true, cancelable: true}))")
        invoke(app, "set_settings", {"settings": {**s0, "language": s0.get("language")}})
        reload_to_library()
        app.wait(f"!!{side}?.querySelector('.lib-src')", 15)

        # Stopped: asked first, then the folder no longer used, its paper kept without the PDF.
        app.js(f"{side}.querySelector('.lib-sources-manage').click()")
        app.wait(f"!!{sources}", 10)
        row = f"[...{sources}.querySelectorAll('.lib-src-row')].find(r => /literature-elsewhere/.test(r.innerText))"
        app.js(f"[...{row}.querySelectorAll('.lit-link')].find(b => b.innerText === 'Stop using').click()")
        c("Stop using asks first, saying what happens and what to do instead", app.wait(f"/forgets this folder/.test({row}?.querySelector('.lib-src-sure')?.innerText || '') && /switch it off instead/.test({row}.querySelector('.lib-src-sure').innerText)", 5))
        tour('sources-stop-using')
        app.js(f"[...{row}.querySelectorAll('.lit-button')].find(b => b.innerText === 'Cancel').click()")
        c("Cancel leaves it", app.wait(f"!{row}.querySelector('.lib-src-sure') && !!{row}", 5))
        app.js(f"[...{row}.querySelectorAll('.lit-link')].find(b => b.innerText === 'Stop using').click()")
        app.wait(f"!!{row}?.querySelector('.lib-src-sure')", 5)
        app.js(f"[...{row}.querySelectorAll('.lit-button')].find(b => b.innerText === 'Stop using it').click()")
        c("stopped, it says where its papers went", app.wait("/Stopped using literature-elsewhere\\. Its paper is under Without a PDF/.test(document.querySelector('.lib-flash')?.innerText || '')", 10))
        c("stopped, it is no longer a source", app.wait(f"!{row}", 10) and not any(x["kind"] == "place" for x in library(app).get("sources", [])))
        gone_pdf = None
        for _ in range(30):
            gone_pdf = lib_paper(app, "Deposit Insurance")
            if gone_pdf and gone_pdf["copies"] == 0:
                break
            app.wait("false", 0.5)
        c("its paper stays, without the PDF", bool(gone_pdf) and gone_pdf["copies"] == 0)
        c("and the folder is left as it was", os.path.exists(os.path.join(elsewhere, "bank_runs.pdf")))
        app.js("document.body.dispatchEvent(new KeyboardEvent('keydown', {key: 'Escape', bubbles: true, cancelable: true}))")
        app.wait(f"!{SET}", 5)

        # Taken off: the papers go.
        # As the window names it (the scratch folder may be given by its short name).
        invoke(app, "set_folder_role", {"path": papers(app)["folders"][0], "role": None})
        c("a folder no longer literature takes its papers off", app.wait("false", 0.5) or not papers(app).get("papers"))
    finally:
        app.close()
    passes, failures = app.passes, list(app.failures)

    # The library's file damaged between runs: frds starts, says so, changes nothing, and mends it from the backup.
    file = next(os.path.join(dp, "papers.sqlite") for dp, _, fs in os.walk(data) if "papers.sqlite" in fs)
    with open(file, "wb") as f:
        f.write(b"damaged " * 512)
    app = App(exe, args=[root], data_dir=data, env=env)
    c = app.check
    try:
        # The page may still be loading when first asked.
        for _ in range(30):
            try:
                app.wait(ready, 60)
                break
            except KeyError:
                app.wait("false", 1)
        app.js("document.querySelector('.activity-item[aria-label=Literature]').click()")
        c("frds starts with the library's file damaged, and the library says so", app.wait("/could not be opened/.test(document.body.innerText) && /papers-damaged/.test(document.body.innerText)", 30))
        c("the file is left as it was", open(file, "rb").read() == b"damaged " * 512)
        c("and nothing can be changed meanwhile", invoke_error(app, "pro_library_add", {"reference": {"title": "x", "authors": []}}) is not None)
        app.js("[...document.querySelectorAll('.lib-broken .lit-button')].find(b => /Restore the backup/.test(b.innerText)).click()")
        c("restored from the backup, the papers are back", app.wait("document.querySelectorAll('.lib-item').length >= 6", 30))
        kept = [f for f in os.listdir(os.path.dirname(file)) if f.startswith("papers-damaged-")]
        c("and the damaged file is kept beside it", bool(kept) and open(os.path.join(os.path.dirname(file), kept[0]), "rb").read() == b"damaged " * 512)


        # Without Pro, the papers are still the person's to take.
        invoke(app, "remove_licence")
        c("without Pro, the library's papers are counted", (invoke(app, "library_count") or 0) >= 6)
        c("but Pro's commands refuse", invoke_error(app, "pro_library") is not None)
        shutil.rmtree(out, ignore_errors=True)
        os.makedirs(out)
        n = invoke(app, "library_keep")
        files = os.listdir(out)
        c("and exported whole, as BibTeX and notes", (n or 0) >= 6 and "library.bib" in files and sum(f.endswith(".md") for f in files) >= 6)
    finally:
        app.close()
    passes += app.passes
    failures += app.failures
    print(f"{passes} passed, {len(failures)} failed")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], sys.argv[2]))
