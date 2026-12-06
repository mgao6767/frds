"""The papers the book of measures cites, as Crossref has them: the authors'
full names, the volume, the issue and the pages, by DOI.

    python scripts/measures-papers.py

Reads every `doi` in pro/measures/entries and writes
pro/measures/papers.json. A DOI already in the file is not asked for again;
one Crossref does not have is left out, and the entry's own authors, year and
journal are shown. Asks slowly, since Crossref refuses a client that hurries,
and under a client name that says nothing of the project.
"""
import io
import json
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request

ROOT = os.path.join(os.path.dirname(__file__), "..", "pro", "measures")
OUT = os.path.join(ROOT, "papers.json")
papers = json.load(io.open(OUT, encoding="utf-8")) if os.path.exists(OUT) else {}
dois = set()
for name in os.listdir(os.path.join(ROOT, "entries")):
    dois.update(re.findall(r'^doi = "([^"]+)"', io.open(os.path.join(ROOT, "entries", name), encoding="utf-8").read(), re.M))


def proper(name):
    """A name Crossref has in capitals (older records), in ordinary case."""
    if not name or name != name.upper() or len(re.sub(r"[^A-Za-z]", "", name)) < 3:
        return name
    return re.sub(r"[^\W\d_]+", lambda m: m.group(0)[0] + m.group(0)[1:].lower(), name)


def tidy(author):
    """An author with the given names and the surname apart, in ordinary case."""
    given, family = proper(author.get("given", "").strip()), proper(author.get("family", "").strip())
    # Some records have the whole name as the surname.
    if not given and " " in family:
        given, family = family.rsplit(" ", 1)
    return {"given": given, "family": family}


def save():
    for v in papers.values():
        v["authors"] = [tidy(a) for a in v.get("authors", [])]
    io.open(OUT, "w", encoding="utf-8", newline="\n").write(json.dumps({k: papers[k] for k in sorted(papers)}, ensure_ascii=False, indent=1) + "\n")


for doi in sorted(dois):
    if doi.lower() in papers:
        continue
    url = "https://api.crossref.org/works/" + urllib.parse.quote(doi, safe="/")
    for attempt in range(4):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "curl"}), timeout=60) as r:
                m = json.load(r)["message"]
            authors = [{"given": a.get("given", ""), "family": a.get("family", a.get("name", ""))} for a in m.get("author", [])]
            papers[doi.lower()] = {k: v for k, v in {"authors": authors, "volume": m.get("volume"), "issue": m.get("issue"), "pages": m.get("page")}.items() if v}
            print("found", doi)
            save()
            break
        except urllib.error.HTTPError as e:
            if e.code == 404:
                print("not at Crossref", doi)
                break
            time.sleep(20 * (attempt + 1))
        except Exception:
            time.sleep(10)
    time.sleep(1.5)

save()
print(len(papers), "of", len(dois), "papers")
