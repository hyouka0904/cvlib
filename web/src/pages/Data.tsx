import { useTranslation } from "react-i18next";

import { Card, Empty, PageHeader } from "../components/ui";

export function Data() {
  const { t } = useTranslation();
  return (
    <>
      <PageHeader title={t("data.title")} />
      <Card><Empty><div className="mb-2 text-text">{t("data.soon")}</div><div>{t("data.hint")}</div></Empty></Card>
    </>
  );
}
