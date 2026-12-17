import { KeyboardEvent, useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";
import { datasetMeta } from "../api";
import { highlight, loadPlugins } from "../plugins/host";

/** Words of DuckDB's SQL offered as they are typed. */
const KEYWORDS = [
  "SELECT", "FROM", "WHERE", "GROUP BY", "ORDER BY", "HAVING", "LIMIT", "OFFSET", "DISTINCT", "AS",
  "JOIN", "LEFT JOIN", "INNER JOIN", "FULL JOIN", "CROSS JOIN", "ON", "USING", "UNION ALL", "WITH",
  "AND", "OR", "NOT", "IN", "IS NULL", "IS NOT NULL", "BETWEEN", "LIKE", "ILIKE",
  "CASE", "WHEN", "THEN", "ELSE", "END", "OVER", "PARTITION BY", "QUALIFY", "DESC", "ASC",
  "COUNT", "SUM", "AVG", "MIN", "MAX", "MEDIAN", "STDDEV", "QUANTILE_CONT", "COALESCE", "CAST",
  "YEAR", "MONTH", "DATE_TRUNC", "LAG", "LEAD", "ROW_NUMBER", "DESCRIBE", "SUMMARIZE",
  "read_csv", "read_parquet",
]; // i18n-ignore: SQL is code

const MOST = 8;
/** A file named in the query: a quoted string ending in a file's extension. */
const FILE = /'((?:[^']|'')+\.[A-Za-z0-9]{1,8})'/g;

/** A column's name as SQL takes it, quoted when it is not a plain identifier. */
function asSql(name: string): string {
  return /^[A-Za-z_][A-Za-z0-9_]*$/.test(name) ? name : `"${name.replace(/"/g, '""')}"`;
}

interface Offer {
  items: string[];
  pick: number;
  /** Where the word being typed starts. */
  from: number;
  top: number;
  left: number;
}

interface Props {
  value: string;
  onChange: (sql: string) => void;
  onRun: () => void;
  placeholder?: string;
}

/** SQL typed over its own colours, with the columns of the files it names and SQL's words offered as they are typed. */
export default function QueryEditor({ value, onChange, onRun, placeholder }: Props) {
  const area = useRef<HTMLTextAreaElement>(null);
  const shown = useRef<HTMLPreElement>(null);
  const [offer, setOffer] = useState<Offer | null>(null);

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
    const files = [...new Set([...value.matchAll(FILE)].map((m) => m[1].replace(/''/g, "'")))].filter((f) => !/[*?]/.test(f));
    let live = true;
    const timer = window.setTimeout(async () => {
      for (const f of files) {
        if (known.current.has(f)) continue;
        try {
          known.current.set(f, (await datasetMeta(f)).variables.map((v) => v.name));
        } catch {
          known.current.set(f, []);
        }
      }
      if (live) setColumns([...new Set(files.flatMap((f) => known.current.get(f) ?? []))]);
    }, 300);
    return () => {
      live = false;
      window.clearTimeout(timer);
    };
  }, [value]);

  const sync = () => {
    if (shown.current && area.current) {
      shown.current.scrollTop = area.current.scrollTop;
      shown.current.scrollLeft = area.current.scrollLeft;
    }
  };
  useLayoutEffect(sync, [value]);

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
    const words = KEYWORDS.filter((k) => k.toLowerCase().startsWith(low) && k.toLowerCase() !== low).map((k) =>
      lowerCase && k === k.toUpperCase() ? k.toLowerCase() : k,
    );
    const items = [...new Set([...cols.map(asSql), ...words])].slice(0, MOST);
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
    const col = before.length - before.lastIndexOf("\n") - 1 - word.length;
    setOffer({
      items,
      pick: 0,
      from: caret - word.length,
      top: parseFloat(style.paddingTop) + parseFloat(style.borderTopWidth) + (row + 1) * lineHeight - ta.scrollTop,
      left: parseFloat(style.paddingLeft) + parseFloat(style.borderLeftWidth) + col * ch - ta.scrollLeft,
    });
  };

  const take = (item: string) => {
    const ta = area.current;
    if (!ta || !offer) return;
    const caret = ta.selectionStart;
    const next = value.slice(0, offer.from) + item + value.slice(caret);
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
      setOffer({ ...offer, pick: (offer.pick + (e.key === "ArrowDown" ? 1 : n - 1)) % n });
    } else if (e.key === "Enter" || e.key === "Tab") {
      e.preventDefault();
      take(offer.items[offer.pick]);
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
