// The smallest helpers shared by the plugins shipped with frds, apart from
// dom.ts so that a plugin using only these does not bundle Markdown and maths.

export function el<K extends keyof HTMLElementTagNameMap>(tag: K, cls?: string, text?: string): HTMLElementTagNameMap[K] {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text !== undefined) e.textContent = text;
  return e;
}

/** Add a stylesheet once per document. */
export function style(id: string, css: string) {
  if (document.getElementById(id)) return;
  const s = el("style");
  s.id = id;
  s.textContent = css;
  document.head.appendChild(s);
}

/**
 * Wrap each occurrence of the words in `<mark>` and scroll to the first.
 * Earlier marks are removed first, so this can run again with new words.
 */
export function markWords(root: HTMLElement, words: string[]): number {
  root.querySelectorAll("mark.fx-find").forEach((m) => m.replaceWith(...Array.from(m.childNodes)));
  root.normalize();
  const ws = words.map((w) => w.toLowerCase()).filter((w) => w.length > 1);
  if (!ws.length) return 0;
  const re = new RegExp(ws.map((w) => w.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")).join("|"), "gi");
  const texts: Text[] = [];
  // Typeset maths and drawn blocks are left whole: a mark inside them would break their layout.
  const walk = document.createTreeWalker(root, NodeFilter.SHOW_TEXT, {
    acceptNode: (n) => (n.parentElement?.closest(".fx-math, .fx-block") ? NodeFilter.FILTER_REJECT : NodeFilter.FILTER_ACCEPT),
  });
  for (let n = walk.nextNode(); n; n = walk.nextNode()) texts.push(n as Text);
  let count = 0;
  for (const t of texts) {
    const s = t.data;
    re.lastIndex = 0;
    if (!re.test(s)) continue;
    re.lastIndex = 0;
    const frag = document.createDocumentFragment();
    let last = 0;
    for (let m = re.exec(s); m; m = re.exec(s)) {
      frag.append(s.slice(last, m.index));
      const mark = el("mark", "fx-find", m[0]);
      frag.append(mark);
      last = m.index + m[0].length;
      count++;
    }
    frag.append(s.slice(last));
    t.replaceWith(frag);
  }
  root.querySelector("mark.fx-find")?.scrollIntoView({ block: "center" });
  return count;
}
