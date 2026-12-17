"""End-to-end checks of Git in frds: the side bar's badges, the viewer's
changed-line marks and the lineage graph's (frds Lite), and Compare's history,
versions and changes since a tag (frds Pro), on a repository made with the
`git` program from made-up files. Nothing under `.git` may change.

    python -X utf8 e2e/git_test.py <frds.exe> <scratch-folder>

Skipped, saying so, where there is no `git` program. Screenshots go to
$FRDS_E2E_SHOTS when it is set.
"""

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from driver import App  # noqa: E402
from shell_test import invoke, tab_titles  # noqa: E402
from compare_test import PAGE, choose, docx, expand, page_text, right_click, write  # noqa: E402


def git(root, *args):
    env = dict(os.environ, GIT_AUTHOR_DATE="2026-01-01T00:00:00", GIT_COMMITTER_DATE="2026-01-01T00:00:00")
    subprocess.run(["git", *args], cwd=root, check=True, capture_output=True, env=env)


def commit(root, message):
    git(root, "add", "-A")
    git(root, "commit", "-q", "-m", message)


def snapshot(root):
    """Every file under .git: its bytes' hash and modified time."""
    out = {}
    for d, _, files in os.walk(os.path.join(root, ".git")):
        for f in files:
            p = os.path.join(d, f)
            with open(p, "rb") as fh:
                out[p] = (hashlib.sha1(fh.read()).hexdigest(), os.stat(p).st_mtime_ns)
    return out


def remove(root):
    """A folder and all in it, Git's read-only object files too."""
    import stat

    def writable(func, path, _):
        os.chmod(path, stat.S_IWRITE)
        func(path)

    if os.path.exists(root):
        shutil.rmtree(root, onexc=writable)


def make_repo(root):
    remove(root)
    os.makedirs(root)
    git(root, "init", "-q", "-b", "main")
    git(root, "config", "user.name", "Test Author")
    git(root, "config", "user.email", "test@example.com")
    git(root, "config", "core.autocrlf", "false")
    now = time.time()
    write(os.path.join(root, ".gitignore"), "*.log\n", now)
    write(os.path.join(root, "code", "a.do"), "use raw.dta, clear\ngen x = 1\nsave clean.dta, replace\n", now)
    write(os.path.join(root, "code", "gone.do"), "display 1\n", now)
    os.makedirs(os.path.join(root, "paper"))
    docx(os.path.join(root, "paper", "draft.docx"), [("Heading1", "Introduction"), ("", "The sample ends in 2020.")], now)
    write(os.path.join(root, "data", "firms.csv"), "gvkey,at\n1,10\n2,20\n", now)
    commit(root, "First draft of the cleaning")
    write(os.path.join(root, "code", "a.do"), "use raw.dta, clear\ngen x = 1\ngen y = 2\nsave clean.dta, replace\n", now)
    docx(os.path.join(root, "paper", "draft.docx"), [("Heading1", "Introduction"), ("", "The sample ends in 2023.")], now)
    commit(root, "Add y; extend the sample")
    git(root, "mv", "code/a.do", "code/clean.do")
    commit(root, "Rename the cleaning script")
    git(root, "tag", "submitted")
    # Since the tag: a changed line, a new script, a deleted one, an ignored log.
    write(os.path.join(root, "code", "clean.do"), "use raw.dta, clear\ngen x = 10\ngen y = 2\nsave clean.dta, replace\n", now)
    write(os.path.join(root, "code", "new.do"), "display 2\n", now)
    os.remove(os.path.join(root, "code", "gone.do"))
    write(os.path.join(root, "code", "run.log"), "log\n", now)
    # A later time: Git takes a file of the same size and time as unchanged.
    write(os.path.join(root, "data", "firms.csv"), "gvkey,at\n1,10\n2,25\n", now + 60)


def row(name):
    return f"[...document.querySelectorAll('.sidebar .tree-row')].find(r => r.querySelector('.tree-name')?.textContent === {json.dumps(name)})"


def main(exe, scratch):
    if shutil.which("git") is None:
        print("skipped: no git program to make the test repository with")
        return 0
    root = os.path.join(scratch, "git-project")
    data = os.path.join(scratch, "git-data")
    shutil.rmtree(data, ignore_errors=True)
    make_repo(root)
    keys = os.path.join(scratch, "git-keys")
    shutil.rmtree(keys, ignore_errors=True)
    os.makedirs(keys)
    tool = os.path.join(HERE, "..", "scripts", "pro-licence.mjs")
    node = lambda *a: subprocess.run(["node", tool, *a], capture_output=True, text=True, check=True).stdout.strip()
    pem = os.path.join(keys, "test.pem")
    node("keygen", pem)
    public = "".join(b[2:] for b in re.findall(r"0x[0-9a-f]{2}", node("public", pem)))
    key = node("issue", pem, "--name", "E2E Test", "--id", "T-1")
    shots = os.environ.get("FRDS_E2E_SHOTS")
    before = snapshot(root)

    app = App(exe, args=[root], data_dir=data, env={"FRDS_LICENCE_TEST_KEY": public})
    c = app.check
    try:
        app.wait("/\\d+ files ·/.test(document.querySelector('.status-index')?.innerText || '')", 60)
        invoke(app, "set_licence", {"key": key})
        app.js("location.reload()")
        app.wait("/\\d+ files ·/.test(document.querySelector('.status-index')?.innerText || '')", 60)
        expand(app, "code")
        app.wait(f"!!{row('clean.do')}", 10)

        # frds Lite: badges, folder dots, ignored files left alone.
        badge = lambda name: f"{row(name)}?.querySelector('.git-badge')?.textContent || ''"
        c("a file changed since the last commit is marked M in the side bar", app.wait(f"({badge('clean.do')}) === 'M'", 20))
        c("a new file not yet in Git is marked U", app.js(badge("new.do")) == "U")
        c("an ignored file is not marked", app.js(badge("run.log")) == "")
        c("a folder holding changed files has a dot", app.js(f"!!{row('code')}?.querySelector('.git-dot')"))
        c("an unchanged file has no mark", app.js(badge("draft.docx")) == "" if app.js(f"!!{row('draft.docx')}") else True)
        if shots:
            app.screenshot(os.path.join(shots, "git-badges.png"))

        # The viewer's marks.
        app.js(f"{row('clean.do')}.dispatchEvent(new MouseEvent('dblclick', {{bubbles: true}}))")
        view = "document.querySelector('.tab-body:not([hidden]) .text-view')"
        c("the viewer marks the line changed since the last commit", app.wait(f"{view}?.querySelector('.line[data-line=\"2\"] .git-gutter.git-line-changed') !== null && !{view}.querySelector('.line[data-line=\"1\"] .git-gutter.git-line-changed')", 20))
        if shots:
            app.screenshot(os.path.join(shots, "git-gutter.png"))
        app.js(f"{view}.querySelector('.git-line-changed').click()")
        c("a click on a mark compares the file with its last commit", app.wait(f"/1 changed/.test({PAGE}?.querySelector('.cmp-count')?.innerText || '')", 20))
        c("its header says the left side is the last commit", app.js(f"/@ [0-9a-f]{{7}}/.test({PAGE}.querySelector('.cmp-files > div').innerText)"))

        # The lineage graph marks a changed script.
        app.js("window.__TAURI_INTERNALS__.invoke('plugin:event|emit', {event: 'menu', payload: 'open-lineage'})")
        c("the lineage graph marks the changed script", app.wait("[...document.querySelectorAll('.lineage-node')].some(n => /clean\\.do/.test(n.innerText) && n.querySelector('.git-badge'))", 30))

        # frds Pro: the file's history in Compare with….
        right_click(app, "clean.do")
        choose(app, "Compare with…")
        c("Compare with… shows the file's history in Git", app.wait(f"/History in Git/i.test({PAGE}?.innerText || '') && /Rename the cleaning script/.test({PAGE}.innerText)", 20))
        txt = page_text(app)
        c("uncommitted changes first", "Uncommitted changes" in txt and txt.index("Uncommitted changes") < txt.index("Rename the cleaning script"))
        c("commits before the rename, under its name then", "Add y; extend the sample" in txt and "then code/a.do" in txt)
        if shots:
            app.screenshot(os.path.join(shots, "compare-history.png"))
        app.js(f"[...{PAGE}.querySelectorAll('.cmp-commit')].find(r => /Add y/.test(r.innerText)).querySelector('.cmp-link').click()")
        c("Open shows the file as it was, read only, in a tab named for the commit", app.wait("[...document.querySelectorAll('.tab .tab-title')].some(t => /^clean\\.do @ [0-9a-f]{7}$/.test(t.innerText)) && /As at/.test(document.querySelector('.tab-body:not([hidden]) .version-view .banner')?.innerText || '')", 20))
        c("with the text it had then", app.wait("/gen y = 2/.test(document.querySelector('.tab-body:not([hidden]) .version-view')?.innerText || '') && /gen x = 1/.test(document.querySelector('.tab-body:not([hidden]) .version-view').innerText)", 10))
        app.js("[...document.querySelectorAll('.tab')].find(t => /^Compare · clean\\.do|clean\\.do ↔/.test(t.querySelector('.tab-title')?.innerText || ''))?.click()")
        app.wait(f"!!{PAGE}?.querySelector('.cmp-commit')", 10)
        app.js(f"[...{PAGE}.querySelectorAll('.cmp-commit')].find(r => /First draft/.test(r.innerText)).click()")
        c("a commit before the rename compares with the file now", app.wait(f"/changed/.test({PAGE}?.querySelector('.cmp-count')?.innerText || '') && /First draft/.test({PAGE}.querySelector('.cmp-files').innerText)", 20))

        # The Word document's history.
        expand(app, "paper")
        app.wait(f"!!{row('draft.docx')}", 10)
        right_click(app, "draft.docx")
        choose(app, "Compare with…")
        app.wait(f"/First draft/.test({PAGE}?.innerText || '')", 20)
        app.js(f"[...{PAGE}.querySelectorAll('.cmp-commit')].find(r => /First draft/.test(r.innerText)).click()")
        c("a Word document's first commit against now, word by word", app.wait(f"[...{PAGE}.querySelectorAll('span.a')].some(s => s.innerText === '2023')", 20))

        # The toolbar's Compare: two versions of one file.
        app.js("document.querySelector('.activity-item[aria-label=Compare]').click()")
        app.wait(f"{PAGE}?.querySelectorAll('.cmp-panel').length === 2", 20)
        panel = lambda i: f"{PAGE}.querySelectorAll('.cmp-panel')[{i}]"
        prow = lambda i, name: f"[...{panel(i)}.querySelectorAll('.tree-row')].find(r => r.querySelector('.tree-name')?.textContent === {json.dumps(name)})"
        for i in (0, 1):
            app.wait(f"!!{prow(i, 'code')}", 10)
            app.js(f"{prow(i, 'code')}.dispatchEvent(new MouseEvent('click', {{bubbles: true}}))")
            app.wait(f"!!{prow(i, 'clean.do')}", 10)
            app.js(f"{prow(i, 'clean.do')}.dispatchEvent(new MouseEvent('click', {{bubbles: true}}))")
        c("the same file on both sides waits for another version", app.wait(f"{PAGE}.querySelector('.cmp-go').disabled && /same file/.test({PAGE}.innerText)", 10))
        c("each panel offers the file's versions", app.wait(f"!{panel(0)}.querySelector('.cmp-version').hidden && {panel(0)}.querySelectorAll('.cmp-version option').length >= 4", 20))
        app.js(f"(() => {{ const s = {panel(0)}.querySelector('.cmp-version select'); s.value = [...s.options].find(o => /First draft/.test(o.text)).value; s.dispatchEvent(new Event('change')); }})()")
        c("a version on one side, Compare is ready", app.wait(f"!{PAGE}.querySelector('.cmp-go').disabled", 10))
        app.js(f"{PAGE}.querySelector('.cmp-go').click()")
        c("two versions of one file compared", app.wait(f"/changed/.test({PAGE}?.querySelector('.cmp-count')?.innerText || '') && /First draft/.test({PAGE}.querySelector('.cmp-files').innerText)", 20))
        app.js(f"[...{PAGE}.querySelectorAll('.cmp-button')].find(b => /Choose other files/.test(b.innerText)).click()")

        # Changes since the tag.
        app.wait(f"!!{PAGE}?.querySelector('.cmp-modes')", 10)
        app.js(f"[...{PAGE}.querySelectorAll('.cmp-modes button')].find(b => /Changes since/.test(b.innerText)).click()")
        c("Changes since… starts at the last tag", app.wait(f"/submitted/.test({PAGE}?.querySelector('select:not([hidden])')?.selectedOptions[0]?.text || '')", 20))
        c("listing what changed since: modified, added, deleted", app.wait(f"(() => {{ const t = [...{PAGE}.querySelectorAll('.cmp-change')].map(b => b.innerText.replace(/\\s+/g, ' ')); return t.some(x => /^M code.clean\\.do/.test(x)) && t.some(x => /^A code.new\\.do/.test(x)) && t.some(x => /^D code.gone\\.do/.test(x)); }})()", 20))
        c("and not the ignored log", "run.log" not in page_text(app))
        if shots:
            app.screenshot(os.path.join(shots, "compare-since.png"))
        app.js(f"[...{PAGE}.querySelectorAll('.cmp-change')].find(b => /clean\\.do/.test(b.innerText)).click()")
        c("a click compares the file at the tag with now", app.wait(f"/1 changed/.test({PAGE}?.querySelector('.cmp-count')?.innerText || '')", 20))
        app.js(f"[...{PAGE}.querySelectorAll('.cmp-button')].find(b => /Choose other files/.test(b.innerText)).click()")
        app.wait(f"!!{PAGE}?.querySelector('.cmp-change')", 20)
        app.js(f"[...{PAGE}.querySelectorAll('.cmp-change')].find(b => /gone\\.do/.test(b.innerText)).click()")
        c("a deleted file compares with nothing", app.wait(f"/1 deleted/.test({PAGE}?.querySelector('.cmp-count')?.innerText || '') && /\\(none\\)/.test({PAGE}.querySelector('.cmp-files').innerText)", 20))
        # A CSV file at the tag: data now, but at a commit compared as text, as before.
        app.js(f"[...{PAGE}.querySelectorAll('.cmp-button')].find(b => /Choose other files/.test(b.innerText)).click()")
        app.wait(f"!!{PAGE}?.querySelector('.cmp-change')", 20)
        c("a CSV file changed since the tag can be compared", app.js(f"[...{PAGE}.querySelectorAll('.cmp-change')].some(b => /firms\\.csv/.test(b.innerText) && !b.disabled)"))
        app.js(f"[...{PAGE}.querySelectorAll('.cmp-change')].find(b => /firms\\.csv/.test(b.innerText)).click()")
        c("and is compared at the tag as text", app.wait(f"/1 changed/.test({PAGE}?.querySelector('.cmp-count')?.innerText || '')", 20))

        c("nothing under .git changed", snapshot(root) == before)

        # A commit made elsewhere: the badges go when the window gets the focus.
        commit(root, "Commit the changes")
        app.js("window.dispatchEvent(new Event('focus'))")
        c("after a commit, the badges go", app.wait(f"({badge('clean.do')}) === '' && !{row('code')}?.querySelector('.git-dot')", 20))
        time.sleep(1)
    finally:
        app.close()
    print(f"{app.passes} passed, {len(app.failures)} failed")
    return 1 if app.failures else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], sys.argv[2]))
