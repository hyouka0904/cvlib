import type { Detection } from "../lib/api";

const COLORS = ["#4FD1C5", "#F5B84B", "#8FA7FF", "#F38BA8", "#B7E07A", "#C9A3FF", "#FF9F68", "#7FD8F5"];

const pairs = (flat: number[]) => flat.reduce<string[]>((out, v, i) => (i % 2 ? out : [...out, `${v},${flat[i + 1]}`]), []).join(" ");

/** Image with its detections drawn as an SVG overlay in image coordinates; instance segmentation
 * results also show each mask outline (filled), with the box dashed. */
export function DetectionView({ src, width, height, detections, highlight }: { src: string; width: number; height: number; detections: Detection[]; highlight?: number | null }) {
  const stroke = Math.max(2, Math.round(Math.max(width, height) / 400));
  const font = Math.max(12, Math.round(Math.max(width, height) / 50));
  return (
    <div className="relative w-full overflow-hidden rounded-xl bg-inner">
      <img src={src} alt="" className="block h-auto w-full" />
      <svg viewBox={`0 0 ${width} ${height}`} className="absolute inset-0 h-full w-full" role="img" aria-label={`${detections.length} detections`}>
        {detections.map((d, i) => {
          const [x1, y1, x2, y2] = d.box;
          const c = COLORS[d.label % COLORS.length];
          const dim = highlight != null && highlight !== i;
          const label = `${d.name} ${(d.score * 100).toFixed(0)}`;
          return (
            <g key={i} opacity={dim ? 0.25 : 1}>
              {d.polygon && d.polygon.length >= 6 && (
                <polygon points={pairs(d.polygon)} fill={c} fillOpacity={0.35} stroke={c} strokeWidth={stroke} strokeLinejoin="round" />
              )}
              <rect x={x1} y={y1} width={x2 - x1} height={y2 - y1} fill="none" stroke={c} strokeWidth={d.polygon ? stroke / 2 : stroke} strokeDasharray={d.polygon ? `${stroke * 3} ${stroke * 2}` : undefined} />
              <rect x={x1} y={Math.max(0, y1 - font * 1.3)} width={label.length * font * 0.6 + font * 0.6} height={font * 1.3} fill={c} />
              <text x={x1 + font * 0.3} y={Math.max(0, y1 - font * 1.3) + font} fontSize={font} fill="#0B1A19" fontFamily="Space Grotesk, sans-serif">{label}</text>
            </g>
          );
        })}
      </svg>
    </div>
  );
}
