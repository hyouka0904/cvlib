// One or two 3-D files, side by side from the same place.
import { useMemo, useState } from "react";
import { useTranslation } from "react-i18next";
import { useSearchParams } from "react-router-dom";

import { Browse } from "../components/Browse";
import { Link, Shape3D } from "../components/Shape3D";
import { Button, Card, Empty, PageHeader } from "../components/ui";
import { sourceName, sourcesOf, viewerUrl, type Source } from "../lib/scenes";

const label = (s: Source) => ("path" in s ? sourceName(s) : `#${s.job} · ${sourceName(s)}`);

export function Shapes() {
  const { t } = useTranslation();
  const [params, setParams] = useSearchParams();
  const sources = sourcesOf(params);
  const [linked, setLinked] = useState(true);
  const link = useMemo(() => new Link(), []);
  const show = (list: Source[]) => setParams(new URLSearchParams(viewerUrl(...list).split("?")[1]));
  return (
    <>
      <PageHeader title={t("three.page")} subtitle={t("three.subtitle")}>
        {sources.length === 2 && <label className="flex items-center gap-2 text-sm"><input type="checkbox" checked={linked} onChange={(e) => setLinked(e.target.checked)} />{t("three.together")}</label>}
        {sources.length > 0 && <Button onClick={() => show(sources.slice(0, -1))}>{t("three.remove")}</Button>}
        {sources.length < 2 && <Browse kind="shape" onPick={(path) => show([...sources, { path }])} />}
      </PageHeader>
      {!sources.length ? <Card><Empty>{t("three.none")}</Empty></Card> : (
        <Card>
          <div className={`grid gap-4 ${sources.length > 1 ? "lg:grid-cols-2" : ""}`}>
            {sources.map((s, i) => <Shape3D key={`${i}${JSON.stringify(s)}`} sources={[s]} title={label(s)} link={linked ? link : undefined} className="h-[70vh]" />)}
          </div>
        </Card>
      )}
    </>
  );
}
