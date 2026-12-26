import { useInfiniteQuery } from "@tanstack/react-query";
import clsx from "clsx";
import { useEffect, useRef, useState } from "react";
import { useTranslation } from "react-i18next";

import { ann, queueParts } from "../lib/annotate";

/** The annotation page's column of thumbnails (virtualised), the current item highlighted. */
export function Strip({ datasetId, walk, current, onPick }: { datasetId: number; walk?: string; current: number; onPick: (id: number) => void }) {
  const { t } = useTranslation();
  const items = useInfiniteQuery({
    queryKey: ["ann", "items", datasetId, walk ?? "all", "strip"],
    queryFn: ({ pageParam }) => ann.items(datasetId, { ...queueParts(walk), after: pageParam, limit: 200 }),
    initialPageParam: null as number | null,
    getNextPageParam: (last) => last.next,
  });
  const all = items.data?.pages.flatMap((p) => p.items) ?? [];
  const ref = useRef<HTMLDivElement>(null);
  const ROW = 92;
  const [top, setTop] = useState(0);
  const [h, setH] = useState(600);
  const idx = all.findIndex((i) => i.id === current);
  useEffect(() => {
    const el = ref.current;
    if (!el) return;
    setH(el.clientHeight);
    if (idx >= 0 && (idx * ROW < el.scrollTop || (idx + 1) * ROW > el.scrollTop + el.clientHeight)) el.scrollTop = Math.max(0, idx * ROW - el.clientHeight / 2);
  }, [idx]);
  const first = Math.max(0, Math.floor(top / ROW) - 3), last = Math.min(all.length, Math.ceil((top + h) / ROW) + 3);
  useEffect(() => {
    if (last >= all.length - 5 && items.hasNextPage && !items.isFetchingNextPage) void items.fetchNextPage();
  }, [last, all.length, items]);
  return (
    <div ref={ref} onScroll={(e) => setTop(e.currentTarget.scrollTop)} className="relative w-28 shrink-0 overflow-y-auto bg-panel" aria-label={t("data.items")} role="list">
      <div style={{ height: all.length * ROW, position: "relative" }}>
        {all.slice(first, last).map((it, k) => (
          <div key={it.id} role="listitem" style={{ position: "absolute", top: (first + k) * ROW, left: 6, right: 6, height: ROW - 6 }}>
            <button type="button" onClick={() => onPick(it.id)} title={it.name} aria-current={it.id === current}
              className={clsx("relative h-full w-full overflow-hidden rounded-md border-2 bg-inner p-0", it.id === current ? "border-accent" : "border-transparent")}>
              <img src={ann.imageUrl(it.id, 128)} alt="" loading="lazy" className="h-full w-full object-cover" />
              {it.kind === "video" && <span className="absolute bottom-1 left-1 rounded bg-black/70 px-1 text-[10px] text-white">▶ {it.frames}</span>}
              <span className={clsx("absolute top-1 right-1 h-2 w-2 rounded-full", { unlabeled: "bg-line2", in_progress: "bg-blue", done: "bg-accent", reviewed: "bg-gold" }[it.status])} />
            </button>
          </div>
        ))}
      </div>
    </div>
  );
}
