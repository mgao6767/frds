// Right-click menus. Anything can open one with useContextMenu().show(event, items).

import { createContext, KeyboardEvent, MouseEvent as ReactMouseEvent, ReactNode, useCallback, useContext, useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";

import { Icon, type IconName } from "./Icon";

export type MenuItem =
  /** `code`: a name within the label (a column's, say), set apart from the words around it. */
  | { label: string; onClick: () => void; disabled?: boolean; hint?: string; shortcut?: string; icon?: IconName; code?: string }
  /** A submenu, opened by pointing at it or with the right arrow. */
  | { label: string; items: MenuItem[]; disabled?: boolean; hint?: string; icon?: IconName }
  | "separator";

const isSub = (it: MenuItem): it is { label: string; items: MenuItem[]; disabled?: boolean; hint?: string } => it !== "separator" && "items" in it;

interface Open {
  x: number;
  y: number;
  items: MenuItem[];
}

const Ctx = createContext<{ show: (e: ReactMouseEvent | MouseEvent, items: MenuItem[]) => void } | null>(null);

export function useContextMenu() {
  const c = useContext(Ctx);
  if (!c) throw new Error("useContextMenu outside its provider");
  return c;
}

/** Show a menu from outside React (a plugin's page): set by the provider while it is mounted. */
export let showMenuAt: ((x: number, y: number, items: MenuItem[]) => void) | null = null;

export function ContextMenuProvider({ children }: { children: ReactNode }) {
  const [menu, setMenu] = useState<Open | null>(null);
  const show = useCallback((e: ReactMouseEvent | MouseEvent, items: MenuItem[]) => {
    e.preventDefault();
    e.stopPropagation();
    // Drop separators at the ends and doubled ones, left by items not shown.
    const tidy = items.filter((it, i, all) => it !== "separator" || (i > 0 && i < all.length - 1 && all[i - 1] !== "separator"));
    setMenu({ x: e.clientX, y: e.clientY, items: tidy });
  }, []);
  useEffect(() => {
    showMenuAt = (x, y, items) => show(new MouseEvent("contextmenu", { clientX: x, clientY: y }), items);
    return () => {
      showMenuAt = null;
    };
  }, [show]);
  // The same value while a menu opens and closes, so only the menu itself is drawn again.
  const value = useMemo(() => ({ show }), [show]);
  return (
    <Ctx.Provider value={value}>
      {children}
      {menu && <Menu {...menu} onClose={() => setMenu(null)} />}
    </Ctx.Provider>
  );
}

/** A menu, or (with `onBack`) a submenu drawn inside its parent's box. */
function Menu({ x, y, items, onClose, onBack, left }: Open & { onClose: () => void; onBack?: () => void; left?: number }) {
  const box = useRef<HTMLDivElement>(null);
  const [pos, setPos] = useState({ x, y });
  const [cursor, setCursor] = useState(onBack ? 0 : -1);
  // The submenu open, and whether it has the keyboard.
  const [sub, setSub] = useState<{ i: number; x: number; y: number; left: number; keys: boolean } | null>(null);
  const icons = items.some((it) => it !== "separator" && !!it.icon);
  const usable = items.map((it, i) => (it !== "separator" && !it.disabled ? i : -1)).filter((i) => i >= 0);

  // Keep the menu on screen; a submenu that would run off the right opens to the left of its row.
  useLayoutEffect(() => {
    const r = box.current!.getBoundingClientRect();
    const nx = onBack && x + r.width > window.innerWidth - 4 && left !== undefined ? left - r.width : x;
    setPos({ x: Math.max(4, Math.min(nx, window.innerWidth - r.width - 4)), y: Math.max(4, Math.min(y, window.innerHeight - r.height - 4)) });
    box.current!.focus();
  }, [x, y, left, onBack]);

  const openSub = (i: number, row: HTMLElement, keys: boolean) => {
    const r = row.getBoundingClientRect();
    setSub({ i, x: r.right - 2, y: r.top - 4, left: r.left + 2, keys });
  };

  useEffect(() => {
    if (onBack) return;
    const away = (e: Event) => {
      if (!box.current?.contains(e.target as Node)) onClose();
    };
    window.addEventListener("mousedown", away, true);
    window.addEventListener("blur", onClose);
    window.addEventListener("resize", onClose);
    window.addEventListener("wheel", away, true);
    return () => {
      window.removeEventListener("mousedown", away, true);
      window.removeEventListener("blur", onClose);
      window.removeEventListener("resize", onClose);
      window.removeEventListener("wheel", away, true);
    };
  }, [onClose, onBack]);

  const row = (i: number) => box.current?.querySelector<HTMLElement>(`:scope > [data-i="${i}"]`) ?? null;

  const run = (i: number) => {
    const it = items[i];
    if (it === "separator" || it.disabled) return;
    if (isSub(it)) {
      const r = row(i);
      if (r) openSub(i, r, true);
      return;
    }
    onClose();
    it.onClick();
  };

  const onKey = (e: KeyboardEvent) => {
    const at = usable.indexOf(cursor);
    const it = items[cursor];
    if (e.key === "Escape") onClose();
    else if (e.key === "ArrowLeft" && onBack) onBack();
    else if (e.key === "ArrowRight" && it && isSub(it) && !it.disabled) run(cursor);
    else if (e.key === "ArrowDown") setCursor(usable[(at + 1) % usable.length]);
    else if (e.key === "ArrowUp") setCursor(usable[(at - 1 + usable.length) % usable.length]);
    else if (e.key === "Enter" && cursor >= 0) run(cursor);
    else return;
    e.preventDefault();
    e.stopPropagation();
  };

  return (
    <div
      ref={box}
      className="popover context-menu"
      role="menu"
      tabIndex={-1}
      style={{ left: pos.x, top: pos.y }}
      onKeyDown={onKey}
      onContextMenu={(e) => e.preventDefault()}
    >
      {items.map((it, i) =>
        it === "separator" ? (
          <div key={i} className="menu-sep" />
        ) : (
          <div
            key={i}
            role="menuitem"
            aria-disabled={it.disabled}
            data-i={i}
            className={`menu-row${it.disabled ? " disabled" : ""}${cursor === i ? " cursor" : ""}`}
            title={it.hint}
            onMouseEnter={(e) => {
              setCursor(it.disabled ? -1 : i);
              if (isSub(it) && !it.disabled) openSub(i, e.currentTarget, false);
              else setSub(null);
            }}
            onClick={() => run(i)}
          >
            <span className="menu-label">
              {/* In a menu with icons, every row keeps the icon's place, so the names share one edge. */}
              {icons && <span className="menu-icon">{it.icon && <Icon name={it.icon} small />}</span>}
              {"code" in it && it.code && it.label.includes(it.code) ? (
                <>
                  {it.label.slice(0, it.label.indexOf(it.code))}
                  <code className="var-name">{it.code}</code>
                  {it.label.slice(it.label.indexOf(it.code) + it.code.length)}
                </>
              ) : (
                it.label
              )}
            </span>
            {isSub(it) ? <span className="muted menu-shortcut">▸</span> : it.shortcut && <span className="muted menu-shortcut">{it.shortcut}</span>}
          </div>
        ),
      )}
      {sub && isSub(items[sub.i]) && (
        <Menu
          key={`${sub.i}-${sub.keys}`}
          x={sub.x}
          y={sub.y}
          left={sub.left}
          items={(items[sub.i] as { items: MenuItem[] }).items}
          onClose={onClose}
          onBack={() => {
            setSub(null);
            box.current?.focus();
          }}
        />
      )}
    </div>
  );
}
