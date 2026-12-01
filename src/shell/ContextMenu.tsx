// Right-click menus. Anything can open one with useContextMenu().show(event, items).

import { createContext, KeyboardEvent, MouseEvent as ReactMouseEvent, ReactNode, useContext, useEffect, useLayoutEffect, useRef, useState } from "react";

export type MenuItem =
  | { label: string; onClick: () => void; disabled?: boolean; hint?: string; shortcut?: string }
  | "separator";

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

export function ContextMenuProvider({ children }: { children: ReactNode }) {
  const [menu, setMenu] = useState<Open | null>(null);
  const show = (e: ReactMouseEvent | MouseEvent, items: MenuItem[]) => {
    e.preventDefault();
    e.stopPropagation();
    // Drop separators at the ends and doubled ones, left by items not shown.
    const tidy = items.filter((it, i, all) => it !== "separator" || (i > 0 && i < all.length - 1 && all[i - 1] !== "separator"));
    setMenu({ x: e.clientX, y: e.clientY, items: tidy });
  };
  return (
    <Ctx.Provider value={{ show }}>
      {children}
      {menu && <Menu {...menu} onClose={() => setMenu(null)} />}
    </Ctx.Provider>
  );
}

function Menu({ x, y, items, onClose }: Open & { onClose: () => void }) {
  const box = useRef<HTMLDivElement>(null);
  const [pos, setPos] = useState({ x, y });
  const [cursor, setCursor] = useState(-1);
  const usable = items.map((it, i) => (it !== "separator" && !it.disabled ? i : -1)).filter((i) => i >= 0);

  // Keep the menu on screen.
  useLayoutEffect(() => {
    const r = box.current!.getBoundingClientRect();
    setPos({ x: Math.min(x, window.innerWidth - r.width - 4), y: Math.min(y, window.innerHeight - r.height - 4) });
    box.current!.focus();
  }, [x, y]);

  useEffect(() => {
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
  }, [onClose]);

  const run = (i: number) => {
    const it = items[i];
    if (it === "separator" || it.disabled) return;
    onClose();
    it.onClick();
  };

  const onKey = (e: KeyboardEvent) => {
    const at = usable.indexOf(cursor);
    if (e.key === "Escape") onClose();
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
            className={`menu-row${it.disabled ? " disabled" : ""}${cursor === i ? " cursor" : ""}`}
            title={it.hint}
            onMouseEnter={() => setCursor(it.disabled ? -1 : i)}
            onClick={() => run(i)}
          >
            <span>{it.label}</span>
            {it.shortcut && <span className="muted menu-shortcut">{it.shortcut}</span>}
          </div>
        ),
      )}
    </div>
  );
}
