import { useTranslation } from "react-i18next";

import { useConflict } from "../lib/conflict";
import { Modal } from "./Modal";
import { Button, Loading } from "./ui";

/** Somebody else changed the open item: keep mine or take theirs. It cannot be put off, as the save waits for it. */
export function ConflictDialog() {
  const { t } = useTranslation();
  const { asked, loading } = useConflict();
  return (
    <Modal open={asked != null || loading} onOpenChange={() => undefined} title={t("conflict.title")}>
      {!asked && <Loading />}
      {asked && <p className="mt-0 text-sm">{asked.by ? t("conflict.by", { name: asked.by }) : t("conflict.by_unknown")} {t("conflict.text")}</p>}
      {asked && <div className="flex justify-end gap-2">
        <Button onClick={() => asked.answer(true)}>{t("conflict.mine")}</Button>
        <Button variant="primary" autoFocus onClick={() => asked.answer(false)}>{t("conflict.theirs")}</Button>
      </div>}
    </Modal>
  );
}
