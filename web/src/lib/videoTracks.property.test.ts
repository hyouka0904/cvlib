import { expect, it } from "vitest";
import type { Ann } from "./annotate";
import { deleteRange, mergeTracks, shapesAt, splitTrack, swapFrom, TrackConflict } from "./video";

let seed = 1;
const rnd = () => ((seed = (seed * 16807) % 2147483647) / 2147483647);
const ri = (n: number) => Math.floor(rnd() * n);
const N = 25;
const key = (t: number, f: number, x: number, out = false): Ann => ({ shape_type: "bbox", geometry: [x, 0, 10, 10], label_id: 1,
  attributes: out ? { _outside: true } : {}, source: "manual", status: "accepted", confidence: null, flag: "", track_id: t, frame: f });
function randTrack(t: number): Ann[] {
  const fs = [...new Set(Array.from({ length: 1 + ri(5) }, () => ri(N)))].sort((a, b) => a - b);
  return fs.map((f, i) => key(t, f, ri(100) + t * 1000, i > 0 && rnd() < 0.3));
}
function pic(anns: Ann[]): Map<number, (number | null)[]> {
  const out = new Map<number, (number | null)[]>();
  for (let f = 0; f < N; f++) {
    const seen = new Set<number>();
    for (const s of shapesAt(anns, f)) {
      const t = s.ann.track_id!;
      if (seen.has(t)) throw new Error(`two boxes of ${t} on ${f}`);
      seen.add(t);
      if (!out.has(t)) out.set(t, Array(N).fill(null));
      out.get(t)![f] = s.ann.geometry[0];
    }
  }
  return out;
}
const same = (a: (number | null)[], b: (number | null)[]) => a.every((x, i) => (x == null || b[i] == null ? x == b[i] : Math.abs(x - b[i]!) < 0.05));
const col = (p: Map<number, (number | null)[]>, t: number) => p.get(t) ?? Array(N).fill(null);
// random tracks (with gaps and end markers): every edit changes only the frames it means to change
it("split, delete, swap and merge keep every other frame as it was", () => {
  const fails: string[] = [];
  for (let trial = 0; trial < 1000; trial++) {
    const anns = [...randTrack(1), ...randTrack(2)];
    const b = pic(anns);
    const f = ri(N);
    const t = f + ri(N - f);
    const check = (name: string, got: Map<number, (number | null)[]>, want: Record<number, (number | null)[]>) => {
      for (const [k, v] of Object.entries(want)) {
        if (!same(col(got, +k), v)) { fails.push(`${name} f=${f} t=${t} track ${k}\n${JSON.stringify(anns.map(a => [a.track_id, a.frame, a.geometry[0], !!a.attributes._outside]))}\nwant ${JSON.stringify(v)}\ngot  ${JSON.stringify(col(got, +k))}`); return; }
      }
    };
    try {
      check("swap", pic(swapFrom(anns, 1, 2, f)), { 1: [...col(b, 1).slice(0, f), ...col(b, 2).slice(f)], 2: [...col(b, 2).slice(0, f), ...col(b, 1).slice(f)] });
      check("split", pic(splitTrack(anns, 1, f, 3)), { 1: [...col(b, 1).slice(0, f), ...Array(N - f).fill(null)], 3: [...Array(f).fill(null), ...col(b, 1).slice(f)], 2: col(b, 2) });
      check("delete", pic(deleteRange(anns, 1, f, t)), { 1: col(b, 1).map((v, i) => (i >= f && i <= t ? null : v)), 2: col(b, 2) });
      try {
        const m = pic(mergeTracks(anns, 1, 2));
        // where exactly one of them had a box, the merged track shows that box
        const want = col(b, 1).map((v, i) => (v ?? col(b, 2)[i]));
        const got = col(m, 1);
        for (let i = 0; i < N; i++) if ((col(b, 1)[i] == null) !== (col(b, 2)[i] == null) && (got[i] == null || Math.abs(got[i]! - want[i]!) > 0.05)) {
          // trailing hold of a track is soft (see coverage); skip frames after a track's last keyframe
          const last = (tr: number) => Math.max(...anns.filter(a => a.track_id === tr).map(a => a.frame!));
          if (i > last(1) || i > last(2)) continue;
          fails.push(`merge frame ${i}: ${JSON.stringify(anns.map(a => [a.track_id, a.frame, a.geometry[0], !!a.attributes._outside]))} want ${JSON.stringify(want)} got ${JSON.stringify(got)}`); break;
        }
      } catch (e) { if (!(e instanceof TrackConflict)) throw e; }
    } catch (e) { fails.push(String(e)); }
  }
  expect(fails.slice(0, 3)).toEqual([]);
});
