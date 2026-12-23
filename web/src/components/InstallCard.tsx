import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useState } from "react";
import { useTranslation } from "react-i18next";

import { api } from "../lib/api";
import { Button, Card, ErrorBox, inputCls } from "./ui";

/** Version, update and added packages of an installation made by the installer (cvlib/selfinstall.py). */
export function InstallCard() {
  const { t } = useTranslation();
  const qc = useQueryClient();
  const [name, setName] = useState("");
  const info = useQuery({ queryKey: ["install"], queryFn: api.install, refetchInterval: (q) => (q.state.data?.busy ? 2000 : false) });
  const latest = useMutation({ mutationFn: api.latestVersion });
  const change = useMutation({
    mutationFn: (c: { action: "update" | "add" | "remove"; pkg?: string }) => api.changeInstall(c.action, c.pkg),
    onSuccess: (d, c) => { qc.setQueryData(["install"], d); if (c.action === "add") setName(""); },
  });
  const d = info.data;
  if (!d) return null;
  if (!d.managed) return <Card title={t("install.title")}><p className="m-0 text-sm text-muted">{t("install.unmanaged")}</p></Card>;
  const busy = !!d.busy || change.isPending;
  const newer = latest.data && latest.data.version !== d.installed;
  return (
    <Card title={t("install.title")}>
      <div className="flex flex-col gap-4 text-sm">
        <div className="flex flex-wrap items-center gap-3">
          <span className="num">cvlib {d.version}</span>
          <span className="flex-1 text-muted">{t("install.managed")}</span>
          <Button disabled={busy || latest.isPending} onClick={() => latest.mutate()}>{t("install.check")}</Button>
        </div>
        {d.installed !== d.version ? <p role="status" className="m-0 text-accent">{t("install.restart", { v: d.installed })}</p>
          : latest.data && !busy && (
            <p role="status" className="m-0 flex flex-wrap items-center gap-3">
              {newer ? t("install.available", { v: latest.data.version }) : t("install.newest")}
              {newer && <Button variant="primary" onClick={() => change.mutate({ action: "update" })}>{t("install.update")}</Button>}
            </p>)}
        {latest.error && <ErrorBox error={latest.error} />}
        <form className="flex flex-col gap-2" onSubmit={(e) => { e.preventDefault(); change.mutate({ action: "add", pkg: name }); }}>
          <label htmlFor="in-pkg">{t("install.packages")} <span className="text-xs text-muted">{t("install.packages_hint")}</span></label>
          {d.packages.length > 0 && (
            <ul className="m-0 flex list-none flex-wrap gap-2 p-0">
              {d.packages.map((p) => (
                <li key={p} className="flex items-center gap-1 rounded-lg bg-inner px-2.5 py-1"><span className="num">{p}</span>
                  <button type="button" disabled={busy} aria-label={t("install.remove", { name: p })} className="px-1 text-muted hover:text-text disabled:opacity-40" onClick={() => change.mutate({ action: "remove", pkg: p })}>✕</button></li>
              ))}
            </ul>)}
          <span className="flex gap-2">
            <input id="in-pkg" className={inputCls} placeholder={t("install.package")} value={name} onChange={(e) => setName(e.target.value)} />
            <Button type="submit" className="shrink-0" disabled={busy || !name.trim()}>{t("install.add")}</Button>
          </span>
        </form>
        {busy && <p role="status" className="m-0 text-accent">{t(d.busy === "update" ? "install.updating" : "install.working")}</p>}
        {change.error && <ErrorBox error={change.error} />}
        {d.result && !d.result.ok && !busy && <div role="alert"><p className="m-0 text-red">{t("install.failed")}</p><pre className="mb-0 mt-1 max-h-60 overflow-auto whitespace-pre-wrap rounded-lg bg-inner p-3 text-xs">{d.result.text}</pre></div>}
      </div>
    </Card>
  );
}
