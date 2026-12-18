import { useEffect, useRef, useState, type ReactNode } from "react";

/** A grid that renders only the rows in view (datasets can hold 100k images) and asks for more near the end. */
export function VirtualGrid<T>({ items, cell = 156, gap = 8, height, render, onEnd, label }: {
  items: T[];
  cell?: number;
  gap?: number;
  height: string;
  render: (item: T, index: number) => ReactNode;
  onEnd?: () => void;
  label: string;
}) {
  const ref = useRef<HTMLDivElement>(null);
  const [size, setSize] = useState({ w: 800, h: 600 });
  const [top, setTop] = useState(0);

  useEffect(() => {
    const el = ref.current;
    if (!el) return;
    const update = () => setSize({ w: el.clientWidth || 800, h: el.clientHeight || 600 });
    update();
    const ro = new ResizeObserver(update);
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  const cols = Math.max(1, Math.floor((size.w + gap) / (cell + gap)));
  const w = (size.w - gap * (cols - 1)) / cols;
  const rowH = w + gap;
  const rows = Math.ceil(items.length / cols);
  const first = Math.max(0, Math.floor(top / rowH) - 2);
  const last = Math.min(rows, Math.ceil((top + size.h) / rowH) + 2);

  useEffect(() => {
    if (onEnd && rows && last >= rows - 1) onEnd();
  }, [last, rows, onEnd]);

  const cells: ReactNode[] = [];
  for (let r = first; r < last; r++) {
    for (let c = 0; c < cols; c++) {
      const i = r * cols + c;
      if (i >= items.length) break;
      cells.push(
        <div key={i} role="listitem" style={{ position: "absolute", top: r * rowH, left: c * (w + gap), width: w, height: w }}>
          {render(items[i], i)}
        </div>,
      );
    }
  }
  return (
    <div ref={ref} role="list" aria-label={label} onScroll={(e) => setTop(e.currentTarget.scrollTop)} className="relative overflow-y-auto" style={{ height }}>
      <div style={{ height: rows * rowH, position: "relative" }}>{cells}</div>
    </div>
  );
}
