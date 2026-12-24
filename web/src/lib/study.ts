import type { NodeChange, StudyParts, VariantSpec } from "./api";

export class StudyTextError extends Error {}

const value = (text: string): unknown => {
  try {
    return JSON.parse(text);
  } catch {
    return text;
  }
};

/** `name: key=value key=value` per line. Beside settings of the recipe a line may take another recipe (`recipe=...`) or replace a
 * node (`node:act.type=my_file.ReLU node:act.args.slope=0.1`). */
export function parseVariants(text: string): Record<string, VariantSpec> {
  const out: Record<string, VariantSpec> = {};
  for (const raw of text.split("\n")) {
    const line = raw.trim();
    if (!line) continue;
    const m = /^(.+?):\s+(\S.*)$/.exec(line);
    if (!m) throw new StudyTextError(line);
    const v: VariantSpec = {};
    // a value may hold spaces inside brackets or quotes: [0.5, 2.0]
    for (const word of m[2].match(/(?:"[^"]*"|\[[^\]]*\]|\{[^}]*\}|\S)+/g) ?? []) {
      const at = word.indexOf("=");
      if (at < 1) throw new StudyTextError(line);
      const [key, given] = [word.slice(0, at), word.slice(at + 1)];
      const node = /^node:([^.]+)\.(type|args\.(.+))$/.exec(key);
      if (key === "recipe") v.recipe = given;
      else if (node) {
        const change: NodeChange = ((v.nodes ??= {})[node[1]] ??= {});
        if (node[2] === "type") change.type = given;
        else (change.args ??= {})[node[3]] = value(given);
      } else if (key.startsWith("node:")) throw new StudyTextError(line);
      else (v.set ??= []).push(word);
    }
    const name = m[1].trim();
    if (out[name]) throw new StudyTextError(line);
    out[name] = v;
  }
  return out;
}

/** What can be ticked to be taken out, group by group. */
export function removable(p: StudyParts): { group: "nodes" | "losses" | "augment" | "settings"; items: { without: string; label: string; detail: string; problem: string }[] }[] {
  const text = (v: unknown) => (typeof v === "string" ? v : JSON.stringify(v));
  return [
    { group: "nodes" as const, items: p.nodes.map((n) => ({ without: n.without, label: n.id, detail: [n.type, ...n.out].join(" · "), problem: n.problem })) },
    { group: "losses" as const, items: p.losses.map((l) => ({ without: l.without, label: l.name, detail: `× ${l.weight}`, problem: "" })) },
    { group: "augment" as const, items: p.augment.map((a) => ({ without: a.without, label: a.name, detail: text(a.value), problem: "" })) },
    { group: "settings" as const, items: p.settings.filter((s) => s.without).map((s) => ({ without: s.without!, label: s.key, detail: text(s.value), problem: "" })) },
  ].filter((g) => g.items.length > 0);
}

/** The variants of the ticked parts: one each. Two parts of the same name keep their kind in it. */
export function withoutVariants(ticked: string[], name: (part: string) => string): Record<string, VariantSpec> {
  const out: Record<string, VariantSpec> = {};
  for (const part of ticked) {
    const short = name(part.replace(/^(node|loss|aug):/, ""));
    out[out[short] ? name(part) : short] = { without: [part] };
  }
  return out;
}
