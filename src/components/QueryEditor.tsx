import { KeyboardEvent, MutableRefObject, useEffect, useImperativeHandle, useLayoutEffect, useMemo, useRef, useState } from "react";
import { datasetMeta } from "../api";
import { highlight, loadPlugins } from "../plugins/host";

/** Words of DuckDB's SQL offered as they are typed. */
const KEYWORDS = [
  "SELECT", "FROM", "WHERE", "GROUP BY", "ORDER BY", "HAVING", "LIMIT", "OFFSET", "DISTINCT", "AS", // i18n-ignore
  "JOIN", "LEFT JOIN", "INNER JOIN", "FULL JOIN", "CROSS JOIN", "ON", "USING", "UNION ALL", "WITH", // i18n-ignore
  "AND", "OR", "NOT", "IN", "IS NULL", "IS NOT NULL", "BETWEEN", "LIKE", "ILIKE", // i18n-ignore
  "CASE", "WHEN", "THEN", "ELSE", "END", "OVER", "PARTITION BY", "QUALIFY", "DESC", "ASC", // i18n-ignore
  "COUNT", "SUM", "AVG", "MIN", "MAX", "MEDIAN", "STDDEV", "QUANTILE_CONT", "COALESCE", "CAST",
  "YEAR", "MONTH", "DATE_TRUNC", "LAG", "LEAD", "ROW_NUMBER", "DESCRIBE", "SUMMARIZE",
  "read_csv", "read_parquet",
]; // i18n-ignore: SQL is code

/** DuckDB's own: not offered when the query runs elsewhere (`files` false). */
const LOCAL_ONLY = new Set(["read_csv", "read_parquet", "DESCRIBE", "SUMMARIZE", "QUALIFY"]); // i18n-ignore: SQL is code

const MOST = 8;
/** A file named in the query: a quoted string ending in a file's extension. */
const FILE = /'((?:[^']|'')+\.[A-Za-z0-9]{1,8})'/g;

/** Words DuckDB keeps for itself: a column so named is quoted. */
const RESERVED = new Set(
  ("all analyse analyze and any array as asc asymmetric both case cast check collate column constraint create default deferrable desc " + // i18n-ignore
    "describe distinct do else end except false fetch for foreign from grant group having in initially intersect into lateral leading " + // i18n-ignore
    "limit not null offset on only or order pivot placing primary qualify references returning select show some summarize symmetric " + // i18n-ignore
    "table then to trailing true union unique unpivot using variadic when where window with").split(" "), // i18n-ignore
);

/** A column's name as SQL takes it, quoted when it is not a plain identifier or is a word SQL keeps. */
function asSql(name: string): string {
  return /^[A-Za-z_][A-Za-z0-9_]*$/.test(name) && !RESERVED.has(name.toLowerCase()) ? name : `"${name.replace(/"/g, '""')}"`;
}

interface Offer {
  items: string[];
  pick: number;
  /** Where the word being typed starts. */
  from: number;
  /** Where the caret was when offered: moving it elsewhere closes the offer. */
  at: number;
  /** Whether one was chosen with the arrow keys: only then does Enter take it, rather than start a line. */
  moved: boolean;
  top: number;
  left: number;
}

interface Props {
  value: string;
  onChange: (sql: string) => void;
  onRun: () => void;
  placeholder?: string;
  /** More words to offer, such as a remote server's tables and columns, offered as given. */
  names?: () => string[];
  /** Offer the columns of the local files the query names (DuckDB's words too); true unless false. */
  files?: boolean;
  /** Filled with a way to put text where the caret is, and to focus the editor. */
  control?: MutableRefObject<QueryEditorControl | null>;
}

export interface QueryEditorControl {
  insert(text: string): void;
  focus(): void;
}

/** SQL typed over its own colours, with the columns of the files it names and SQL's words offered as they are typed. */
export default function QueryEditor({ value, onChange, onRun, placeholder, names, files = true, control }: Props) {
  const area = useRef<HTMLTextAreaElement>(null);
  const shown = useRef<HTMLPreElement>(null);
  const [offer, setOffer] = useState<Offer | null>(null);

  useImperativeHandle(
    control,
    () => ({
      insert(text: string) {
        const ta = area.current;
        if (!ta) return;
        // Read from the box itself, as it is now, rather than as last drawn.
        const start = ta.selectionStart ?? ta.value.length;
        const end = ta.selectionEnd ?? start;
        onChange(ta.value.slice(0, start) + text + ta.value.slice(end));
        setOffer(null);
        const at = start + text.length;
        requestAnimationFrame(() => {
          ta.focus();
          ta.setSelectionRange(at, at);
        });
      },
      focus() {
        area.current?.focus();
      },
    }),
    [onChange],
  );

  // SQL's colours come from the highlighter plugin, which may still be loading at start.
  const [ready, setReady] = useState(false);
  useEffect(() => {
    loadPlugins().then(() => setReady(true), () => {});
  }, []);
  const lines = useMemo(() => (ready ? highlight(value, "sql") : null), [value, ready]);

  // The columns of every file the query names, read from the files' headers.
  const [columns, setColumns] = useState<string[]>([]);
  const known = useRef(new Map<string, string[]>());
  useEffect(() => {
    if (!files) return;
    const named = [...new Set([...value.matchAll(FILE)].map((m) => m[1].replace(/''/g, "'")))].filter((f) => !/[*?]/.test(f));
    let live = true;
    const timer = window.setTimeout(async () => {
      for (const f of named) {
        if (known.current.has(f)) continue;
        try {
          known.current.set(f, (await datasetMeta(f)).variables.map((v) => v.name));
        } catch {
          // Not (yet) a file: asked again once the query changes.
        }
      }
      if (live) setColumns([...new Set(named.flatMap((f) => known.current.get(f) ?? []))]);
    }, 300);
    return () => {
      live = false;
      window.clearTimeout(timer);
    };
  }, [value, files]);

  const sync = () => {
    const pre = shown.current;
    const ta = area.current;
    if (!pre || !ta) return;
    // The colours leave room for the box's scroll bars, so both scroll as far.
    const style = getComputedStyle(ta);
    const bars = (a: number, b: number, c: string, d: string) => Math.max(0, a - b - parseFloat(c) - parseFloat(d));
    pre.style.right = `${bars(ta.offsetWidth, ta.clientWidth, style.borderLeftWidth, style.borderRightWidth)}px`;
    pre.style.bottom = `${bars(ta.offsetHeight, ta.clientHeight, style.borderTopWidth, style.borderBottomWidth)}px`;
    pre.scrollTop = ta.scrollTop;
    pre.scrollLeft = ta.scrollLeft;
  };
  useLayoutEffect(sync, [value]);
  useEffect(() => {
    const ta = area.current;
    if (!ta) return;
    const watch = new ResizeObserver(() => sync());
    watch.observe(ta);
    return () => watch.disconnect();
  }, []);

  /** Offers what may finish the word before the caret, below it. */
  const look = (text: string, caret: number) => {
    const ta = area.current;
    const before = text.slice(0, caret);
    const word = /[A-Za-z_][A-Za-z0-9_]*$/.exec(before)?.[0] ?? "";
    const inString = (before.match(/'/g)?.length ?? 0) % 2 === 1;
    if (!ta || word.length < 1 || inString) return setOffer(null);
    const low = word.toLowerCase();
    const lowerCase = word === low;
    const cols = columns.filter((c) => c.toLowerCase().startsWith(low) && c !== word);
    // Names may come quoted ("Firm"): matched on what is inside the quotes.
    const extra = (names?.() ?? []).filter((n) => {
      const bare = n.replace(/^"/, "").toLowerCase();
      return bare.startsWith(low) && bare !== low;
    });
    const words = KEYWORDS.filter((k) => (files || !LOCAL_ONLY.has(k)) && k.toLowerCase().startsWith(low) && k.toLowerCase() !== low).map((k) =>
      lowerCase && k === k.toUpperCase() ? k.toLowerCase() : k,
    );
    const items = [...new Set([...cols.map(asSql), ...extra, ...words])].slice(0, MOST);
    if (!items.length) return setOffer(null);
    // Where the caret is: lines and characters are of one size in the editor's type.
    const style = getComputedStyle(ta);
    const lineHeight = parseFloat(style.lineHeight) || parseFloat(style.fontSize) * 1.4;
    const probe = document.createElement("span");
    probe.style.font = style.font;
    probe.textContent = "0".repeat(10);
    document.body.appendChild(probe);
    const ch = probe.getBoundingClientRect().width / 10;
    probe.remove();
    const row = before.split("\n").length - 1;
    // Columns as shown: a tab reaches the next stop of 4.
    let col = 0;
    for (const c of before.slice(before.lastIndexOf("\n") + 1, before.length - word.length)) col = c === "\t" ? col + 4 - (col % 4) : col + 1;
    setOffer({
      items,
      pick: 0,
      from: caret - word.length,
      at: caret,
      moved: false,
      top: parseFloat(style.paddingTop) + parseFloat(style.borderTopWidth) + (row + 1) * lineHeight - ta.scrollTop,
      left: parseFloat(style.paddingLeft) + parseFloat(style.borderLeftWidth) + col * ch - ta.scrollLeft,
    });
  };

  const take = (item: string) => {
    const ta = area.current;
    if (!ta || !offer) return;
    const next = value.slice(0, offer.from) + item + value.slice(offer.at);
    onChange(next);
    setOffer(null);
    const at = offer.from + item.length;
    requestAnimationFrame(() => {
      ta.focus();
      ta.setSelectionRange(at, at);
    });
  };

  const onKeyDown = (e: KeyboardEvent<HTMLTextAreaElement>) => {
    if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) {
      e.preventDefault();
      setOffer(null);
      onRun();
      return;
    }
    if (!offer) return;
    if (e.key === "ArrowDown" || e.key === "ArrowUp") {
      e.preventDefault();
      const n = offer.items.length;
      setOffer({ ...offer, pick: (offer.pick + (e.key === "ArrowDown" ? 1 : n - 1)) % n, moved: true });
    } else if (e.key === "Tab" || (e.key === "Enter" && offer.moved)) {
      e.preventDefault();
      take(offer.items[offer.pick]);
    } else if (e.key === "Enter") {
      // A word typed in full (DESC, OR) is not to be lengthened: Enter starts a line.
      setOffer(null);
    } else if (e.key === "Escape") {
      e.preventDefault();
      e.stopPropagation();
      setOffer(null);
    }
  };

  return (
    <div className="query-input">
      <pre ref={shown} className="query-shown mono" aria-hidden="true">
        {lines
          ? lines.map((line, i) => (
              <span key={i}>
                {line.map((t, j) => (t.kind === "plain" ? t.text : <span key={j} className={`tok-${t.kind}`}>{t.text}</span>))}
                {"\n"}
              </span>
            ))
          : value + "\n"}
      </pre>
      <textarea
        ref={area}
        className="mono"
        placeholder={placeholder}
        value={value}
        wrap="off"
        // Tall enough for the query, from 5 lines to 16; it can still be dragged taller.
        rows={Math.min(16, Math.max(5, value.split("\n").length + 1))}
        spellCheck={false}
        autoComplete="off"
        aria-autocomplete="list"
        onChange={(e) => {
          onChange(e.target.value);
          look(e.target.value, e.target.selectionStart);
        }}
        onKeyDown={onKeyDown}
        onScroll={() => {
          sync();
          setOffer(null);
        }}
        onBlur={() => setOffer(null)}
        onClick={() => setOffer(null)}
        // The caret moved away from the word (Home, End, arrows, a selection): the offer no longer fits.
        onSelect={(e) => {
          const ta = e.currentTarget;
          setOffer((o) => (o && ta.selectionStart === o.at && ta.selectionEnd === o.at ? o : null));
        }}
      />
      {offer && (
        <ul className="query-offer" role="listbox" style={{ top: offer.top, left: offer.left }}>
          {offer.items.map((item, i) => (
            <li
              key={item}
              role="option"
              aria-selected={i === offer.pick}
              className={i === offer.pick ? "on mono" : "mono"}
              onMouseDown={(e) => {
                e.preventDefault();
                take(item);
              }}
            >
              {item}
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}
