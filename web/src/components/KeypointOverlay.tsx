import type { KptInstance } from "../lib/api";
import { kpColor } from "../lib/keypoints";

/** An image with keypoint instances drawn over it: box, skeleton edges and points (points under ``minScore`` are
 * drawn hollow; their confidence is in the tooltip). Coordinates are original image pixels. */
export function KeypointOverlay({ src, width, height, instances, edges, minScore = 0, highlight = null }: {
  src: string; width: number; height: number; instances: KptInstance[]; edges: [number, number][]; minScore?: number; highlight?: number | null;
}) {
  const r = Math.max(width, height) / 150;
  return (
    <div className="relative" data-testid="kpt-overlay">
      <img src={src} alt="" className="block h-auto w-full" />
      <svg viewBox={`0 0 ${width} ${height}`} className="absolute inset-0 h-full w-full">
        {instances.map((it, n) => {
          const [bx, by, bw, bh] = it.box;
          const pts = it.keypoints;
          return (
            <g key={n} opacity={highlight == null || highlight === n ? 1 : 0.35} data-testid="kpt-overlay-instance">
              <rect x={bx} y={by} width={bw} height={bh} fill="none" stroke="#5bd1ff" strokeWidth={r / 3} />
              <text x={bx + r / 2} y={by - r / 2} fontSize={r * 2.4} fill="#5bd1ff">#{it.index + 1}</text>
              {edges.map(([a, b], j) => (pts[a] && pts[b] && pts[a].score >= minScore && pts[b].score >= minScore
                ? <line key={j} x1={pts[a].x} y1={pts[a].y} x2={pts[b].x} y2={pts[b].y} stroke={kpColor(a)} strokeWidth={r / 2.5} /> : null))}
              {pts.map((p, i) => (
                <circle key={i} cx={p.x} cy={p.y} r={r} fill={p.score >= minScore ? kpColor(i) : "none"} stroke={kpColor(i)} strokeWidth={r / 3}>
                  <title>{`${p.name} ${p.score.toFixed(2)}`}</title>
                </circle>
              ))}
            </g>
          );
        })}
      </svg>
    </div>
  );
}
