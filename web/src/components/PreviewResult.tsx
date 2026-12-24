import { useState } from "react";
import { useTranslation } from "react-i18next";

import type { InputPreview } from "../lib/api";
import { Modal } from "./Modal";

/** The first samples that a training would send into the model (cvlib.engine.preview). */
export function PreviewResult({ preview }: { preview: InputPreview }) {
  const { t } = useTranslation();
  const [big, setBig] = useState<number | null>(null);
  const src = (i: number) => `data:image/png;base64,${preview.tiles[i].image}`;
  return (
    <div data-testid="preview" className="rounded-lg border border-line2 p-3 text-[13px]">
      <p className="m-0 font-bold">{t("pv.title")}</p>
      <p className="mt-1 mb-2 break-words text-xs text-muted">{t("pv.what")}{preview.batch && <> <span className="font-mono">{preview.batch}</span></>}</p>
      <ul className="m-0 grid list-none grid-cols-2 gap-2 p-0 sm:grid-cols-4">
        {preview.tiles.map((x, i) => (
          <li key={i} className="min-w-0">
            {x.image && <button type="button" className="block w-full" onClick={() => setBig(i)}><img src={src(i)} alt={t("pv.sample", { n: i + 1 })} className="block max-h-40 w-full rounded bg-inner object-contain" /></button>}
            <span className="block break-words text-xs text-muted">{x.text}</span>
          </li>
        ))}
      </ul>
      {preview.notes.map((n) => <p key={n} className="mt-2 mb-0 break-words text-gold">{n}</p>)}
      {big != null && <Modal open onOpenChange={(o) => !o && setBig(null)} title={t("pv.sample", { n: big + 1 })} wide><img src={src(big)} alt="" className="w-full rounded-lg [image-rendering:pixelated]" /><p className="mb-0 mt-2 text-sm">{preview.tiles[big].text}</p></Modal>}
    </div>
  );
}
