// A button that chooses a file or folder on the machine cvlib runs on: with the desktop's own window in the app, else
// in a dialog that shows that machine's folders.
import { useQuery } from "@tanstack/react-query";
import clsx from "clsx";
import { useEffect, useState } from "react";
import { useTranslation } from "react-i18next";

import { api, type FileKind } from "../lib/api";
import { appWindow } from "../lib/desktop";
import { Modal } from "./Modal";
import { Button, ErrorBox, Loading, compactCls } from "./ui";

/** ``kind`` "folder" chooses a folder, anything else a file; ``orFolder``: both are fine. */
export function Browse({ kind, orFolder = false, value, onPick, className }: { kind: FileKind; orFolder?: boolean; value?: string; onPick: (path: string) => void; className?: string }) {
  const { t } = useTranslation();
  const [open, setOpen] = useState(false);
  const native = async (k: FileKind) => {
    const found = await window.pywebview!.api!.pick(k, false).catch(() => []);
    if (found[0]) onPick(found[0]);
  };
  const cls = clsx(compactCls, "shrink-0 whitespace-nowrap", className);
  const local = appWindow()?.local;
  return (
    <>
      <button type="button" className={cls} onClick={() => (appWindow()?.local ? void native(kind) : setOpen(true))}>{t(local && orFolder ? "files.file" : "files.browse")}</button>
      {local && orFolder && kind !== "folder" && <button type="button" className={cls} onClick={() => void native("folder")}>{t("files.folder")}</button>}
      {open && <FileDialog kind={kind} orFolder={orFolder || kind === "folder"} start={value} onClose={() => setOpen(false)} onPick={(p) => { setOpen(false); onPick(p); }} />}
    </>
  );
}

function FileDialog({ kind, orFolder, start, onClose, onPick }: { kind: FileKind; orFolder: boolean; start?: string; onClose: () => void; onPick: (path: string) => void }) {
  const { t } = useTranslation();
  const [path, setPath] = useState(() => start || localStorage.getItem("cvlib.folder") || "");
  const [typed, setTyped] = useState(path);
  const q = useQuery({ queryKey: ["files", path, kind], queryFn: () => api.files(path, kind), retry: false, staleTime: 0, placeholderData: (p) => p });
  const at = q.data;
  useEffect(() => { if (at && !q.isPlaceholderData) { setTyped(at.path); localStorage.setItem("cvlib.folder", at.path); } }, [at, q.isPlaceholderData]);
  const join = (name: string) => (at!.path.endsWith(at!.separator) ? at!.path + name : at!.path + at!.separator + name);
  const row = "flex min-h-9 w-full items-center gap-2 rounded-md px-2 text-left text-sm hover:bg-hover";
  return (
    <Modal open onOpenChange={(o) => { if (!o) onClose(); }} title={t(kind === "folder" ? "files.title_folder" : "files.title")}>
      <div className="flex flex-col gap-3">
        <form className="flex gap-2" onSubmit={(e) => { e.preventDefault(); setPath(typed); }}>
          <input value={typed} onChange={(e) => setTyped(e.target.value)} aria-label={t("files.path")} spellCheck={false} className={clsx(compactCls, "min-w-0 flex-1 font-mono")} />
          <Button type="submit">{t("files.go")}</Button>
        </form>
        <div className="flex flex-wrap gap-1.5">
          {at?.parent && <button type="button" className={compactCls} onClick={() => setPath(at.parent!)}>↑ {t("files.up")}</button>}
          {at?.places.map((p) => <button key={p.path} type="button" className={compactCls} onClick={() => setPath(p.path)}>{p.name === "home" ? t("files.home") : p.name}</button>)}
        </div>
        {q.error ? <ErrorBox error={q.error} /> : !at ? <Loading /> : (
          <ul aria-label={at.path} className="m-0 h-[45vh] list-none overflow-y-auto rounded-lg border border-line p-1">
            {at.folders.map((n) => <li key={`d${n}`}><button type="button" className={row} onClick={() => setPath(join(n))}><span aria-hidden>📁</span><span className="truncate">{n}</span></button></li>)}
            {at.files.map((n) => <li key={`f${n}`}>{kind === "folder" ? <span className="flex min-h-8 items-center px-2 text-sm text-muted">{n}</span>
              : <button type="button" className={row} onClick={() => onPick(join(n))}><span aria-hidden>📄</span><span className="truncate">{n}</span></button>}</li>)}
            {at.folders.length + at.files.length === 0 && <li className="p-3 text-sm text-muted">{t("files.empty")}</li>}
            {at.more && <li className="p-3 text-sm text-gold">{t("files.more")}</li>}
          </ul>
        )}
        {orFolder && <Button variant="primary" disabled={!at || !!q.error} onClick={() => onPick(at!.path)}>{t("files.use")}</Button>}
      </div>
    </Modal>
  );
}
