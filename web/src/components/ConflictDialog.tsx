import { useTranslation } from "react-i18next";

import { useConflict } from "../lib/conflict";
import { Modal } from "./Modal";
import { Button } from "./ui";

/** Somebody else changed the open item: keep mine or take theirs. It cannot be put off, as the save waits for it. */
export function ConflictDialog() {
  const { t } = useTranslation();
  const asked = useConflict((s) => s.asked);
  return (
    <Modal open={asked != null} onOpenChange={() => undefined} title={t("conflict.title")}>
      <p className="mt-0 text-sm">{asked?.by ? t("conflict.by", { name: asked.by }) : t("conflict.by_unknown")} {t("conflict.text")}</p>
      <div className="flex justify-end gap-2">
        <Button onClick={() => asked?.answer(true)}>{t("conflict.mine")}</Button>
        <Button variant="primary" autoFocus onClick={() => asked?.answer(false)}>{t("conflict.theirs")}</Button>
      </div>
    </Modal>
  );
}
