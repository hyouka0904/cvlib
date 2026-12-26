/** Who sits at this browser: a name, no account. Every save carries it, so that the items know who labelled them. */
const KEY = "cvlib.annotator";
/** Stands for the items assigned to nobody. */
export const NOBODY = "-";

export const annotator = (): string => {
  try { return localStorage.getItem(KEY) ?? ""; } catch { return ""; }
};
export const setAnnotator = (name: string) => {
  const v = cleanName(name);
  try { if (v) localStorage.setItem(KEY, v); else localStorage.removeItem(KEY); } catch { /* a browser without storage: nobody's name */ }
  return v;
};
/** As the server stores it: no double spaces, at most 60 characters, never "-". */
export const cleanName = (name: string) => {
  const v = [...name.split(/\s+/).filter(Boolean).join(" ")].slice(0, 60).join("").trim();
  return v === NOBODY ? "" : v;
};
/** Header values hold ASCII only. */
export const annotatorHeader = (): Record<string, string> => { const v = annotator(); return v ? { "x-annotator": encodeURIComponent(v) } : {}; };
/** Names typed with commas or on lines of their own, each once. */
export const nameList = (text: string) => [...new Set(text.split(/[,，、\n]/).map(cleanName).filter(Boolean))];
