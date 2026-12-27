/** Deciding between two people's labels, one object after the other. */
import type { ActionDifferences, Differences, Take } from "./annotate";

type Either = Differences | ActionDifferences;

export type Choice = "first" | "second" | "none";
export type Choices = Record<number, Choice>;

/** What can be chosen for a row: a side that has nothing there cannot be taken. */
export const options = (row: Differences["rows"][number]): Choice[] =>
  row.first != null && row.second != null ? ["first", "second", "none"] : row.first != null ? ["first", "none"] : ["second", "none"];

/** The next row that is not decided yet, after ``from`` and then from the top; null when all are. */
export function nextOpen(d: Either, made: Choices, from = -1): number | null {
  const open = d.rows.flatMap((r, i) => (r.differs && !made[i] ? [i] : []));
  return open.find((i) => i > from) ?? open[0] ?? null;
}

/** The frames of a video on which one of the two put something. */
export const labelledFrames = (d: Either): number[] =>
  d.whole ? [...new Set([...d.first.annotations, ...d.second.annotations].flatMap((x) => (x.shape_type === "tag" ? [] : [x.frame ?? 0])))].sort((a, b) => a - b) : [];

/** Everything of one side; what only the other one has is left out. */
export const all = (d: Either, side: "first" | "second"): Choices =>
  Object.fromEntries(d.rows.flatMap((r, i) => (r.differs ? [[i, r[side] != null ? side : "none"]] : [])));

/** The shapes to keep. Objects that are the same in both come from the first. */
export function taken(d: Either, made: Choices): Take {
  const out = { first: [] as number[], second: [] as number[] };
  d.rows.forEach((r, i) => {
    const side = r.differs ? made[i] : "first";
    if (side === "first" || side === "second") { const id = r[side]; if (id != null) out[side].push(id); }
  });
  return out;
}
