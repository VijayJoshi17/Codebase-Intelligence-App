import { type KeyboardEvent, type PointerEvent, useEffect, useState } from "react";
import { safeStorage } from "../lib/format";

export const SIDEBAR_DEFAULT = 264;
const MIN = 200;
const MAX = 520;
const STORAGE_KEY = "codeintel.sidebarWidth";

const clamp = (w: number) => Math.round(Math.min(MAX, Math.max(MIN, w)));

/** The sidebar width (saved per browser) and a setter that keeps it in bounds. */
export function useSidebarWidth(): [number, (w: number) => void] {
  const [width, setWidth] = useState(() => clamp(safeStorage.get<number>(STORAGE_KEY, SIDEBAR_DEFAULT)));
  useEffect(() => {
    safeStorage.set(STORAGE_KEY, width);
  }, [width]);
  return [width, (w) => setWidth(clamp(w))];
}

/** Drag handle on the sidebar's right edge. Double-click resets; arrow keys resize when focused. */
export function SidebarResizer({ width, onResize }: { width: number; onResize: (w: number) => void }) {
  const [dragging, setDragging] = useState(false);

  useEffect(() => {
    // Keep the resize cursor and stop text selection everywhere while dragging.
    document.body.classList.toggle("resizing", dragging);
    return () => document.body.classList.remove("resizing");
  }, [dragging]);

  const onPointerDown = (e: PointerEvent<HTMLDivElement>) => {
    if (e.button !== 0) return;
    e.preventDefault();
    e.currentTarget.setPointerCapture(e.pointerId);
    setDragging(true);
  };
  const onPointerMove = (e: PointerEvent<HTMLDivElement>) => {
    if (dragging) onResize(e.clientX);
  };
  const stop = (e: PointerEvent<HTMLDivElement>) => {
    if (e.currentTarget.hasPointerCapture(e.pointerId)) e.currentTarget.releasePointerCapture(e.pointerId);
    setDragging(false);
  };
  const onKeyDown = (e: KeyboardEvent<HTMLDivElement>) => {
    const step = e.shiftKey ? 48 : 16;
    if (e.key === "ArrowLeft") onResize(width - step);
    else if (e.key === "ArrowRight") onResize(width + step);
    else if (e.key === "Home") onResize(MIN);
    else if (e.key === "End") onResize(MAX);
    else return;
    e.preventDefault();
  };

  return (
    <div
      className={`sidebar-resizer${dragging ? " dragging" : ""}`}
      role="separator"
      aria-orientation="vertical"
      aria-label="Resize sidebar"
      aria-valuemin={MIN}
      aria-valuemax={MAX}
      aria-valuenow={width}
      tabIndex={0}
      title="Drag to resize · double-click to reset"
      onPointerDown={onPointerDown}
      onPointerMove={onPointerMove}
      onPointerUp={stop}
      onPointerCancel={stop}
      onDoubleClick={() => onResize(SIDEBAR_DEFAULT)}
      onKeyDown={onKeyDown}
    />
  );
}
