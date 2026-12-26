// Labelled stretches of a video (video classification): a tag with ``geometry [first frame, last frame]``, both included.
// Stretches do not overlap, and a video with stretches has no class of its own (the server refuses anything else).
import { imageClass, type Ann } from "./annotate";

export const isCut = (a: Ann): boolean => a.shape_type === "tag" && a.geometry.length === 2;
export const cutsOf = (anns: Ann[]): Ann[] => anns.filter(isCut).sort((a, b) => a.geometry[0] - b.geometry[0]);
const others = (anns: Ann[]) => anns.filter((a) => a.shape_type !== "tag");

/** A new stretch between two frames, in either order. Suggestions it covers give way, and so does the class of the whole
 * video; a stretch somebody labelled does not: it is returned as ``inTheWay``. */
export function addCut(anns: Ann[], a: number, b: number, labelId: number): { anns: Ann[]; start: number } | { inTheWay: Ann } {
  const [first, last] = a <= b ? [a, b] : [b, a];
  const hits = (c: Ann) => c.geometry[0] <= last && c.geometry[1] >= first;
  const cuts = cutsOf(anns), inTheWay = cuts.find((c) => c.status === "accepted" && hits(c));
  if (inTheWay) return { inTheWay };
  const made: Ann = { shape_type: "tag", geometry: [first, last], label_id: labelId, attributes: {}, flag: "", source: "manual", status: "accepted", confidence: null };
  return { anns: [...others(anns), ...cuts.filter((c) => !hits(c)), made], start: first };
}

/** Move the start (``side`` 0) or end (1) of the stretch that starts at ``start``, as far as its neighbours let it. */
export function moveCut(anns: Ann[], start: number, side: 0 | 1, frame: number): Ann[] {
  const cuts = cutsOf(anns), k = cuts.findIndex((c) => c.geometry[0] === start);
  if (k < 0) return anns;
  const [first, last] = cuts[k].geometry;
  const to = side ? Math.max(first, Math.min(frame, (cuts[k + 1]?.geometry[0] ?? Infinity) - 1)) : Math.min(last, Math.max(frame, (cuts[k - 1]?.geometry[1] ?? -1) + 1));
  if (to === cuts[k].geometry[side]) return anns;
  return anns.map((a) => (a === cuts[k] ? { ...a, geometry: side ? [first, to] : [to, last] } : a));
}

/** Give a stretch its class. A suggestion that already said so is accepted and keeps where it came from. */
export const labelCut = (anns: Ann[], start: number, labelId: number): Ann[] => anns.map((a) => (!isCut(a) || a.geometry[0] !== start ? a
  : a.label_id === labelId ? { ...a, status: "accepted" } : { ...a, label_id: labelId, status: "accepted", source: "manual", confidence: null, attributes: {} }));
export const removeCut = (anns: Ann[], start: number): Ann[] => anns.filter((a) => !isCut(a) || a.geometry[0] !== start);
export const acceptCuts = (anns: Ann[]): Ann[] => anns.map((a) => (isCut(a) && a.status === "pending" ? { ...a, status: "accepted" } : a));
export const rejectCuts = (anns: Ann[]): Ann[] => anns.filter((a) => !(isCut(a) && a.status === "pending"));

/** Whether a file of a classification project can be finished: one class, or labelled (or suggested) stretches. */
export const canFinish = (anns: Ann[], classes: { id: number }[]): boolean => imageClass(anns, classes).accepted.length === 1 || anns.some(isCut);
/** The next beginning or end of a stretch after (``dir`` 1) or before the frame. */
export const nextEdge = (anns: Ann[], frame: number, dir: 1 | -1): number | undefined => {
  const edges = [...new Set(cutsOf(anns).flatMap((c) => c.geometry))].sort((a, b) => a - b);
  return dir > 0 ? edges.find((e) => e > frame) : edges.reverse().find((e) => e < frame);
};
