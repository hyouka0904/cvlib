import * as Dialog from "@radix-ui/react-dialog";
import type { ReactNode } from "react";
import { useTranslation } from "react-i18next";

import { IconX } from "./icons";

export function Modal({ open, onOpenChange, title, children, wide = false }: { open: boolean; onOpenChange: (o: boolean) => void; title: string; children: ReactNode; wide?: boolean }) {
  const { t } = useTranslation();
  return (
    <Dialog.Root open={open} onOpenChange={onOpenChange}>
      <Dialog.Portal>
        <Dialog.Overlay className="fixed inset-0 z-20 bg-black/50" />
        <Dialog.Content
          aria-describedby={undefined}
          className={`fixed top-1/2 left-1/2 z-30 max-h-[90vh] -translate-x-1/2 -translate-y-1/2 overflow-y-auto rounded-[14px] border border-line bg-panel p-6 shadow-2xl ${wide ? "w-[min(760px,calc(100vw-24px))]" : "w-[min(520px,calc(100vw-24px))]"}`}
        >
          <div className="mb-4 flex items-center">
            <Dialog.Title className="m-0 text-lg font-bold">{title}</Dialog.Title>
            <Dialog.Close aria-label={t("common.close")} className="ml-auto rounded-lg p-2 text-muted hover:bg-hover"><IconX /></Dialog.Close>
          </div>
          {children}
        </Dialog.Content>
      </Dialog.Portal>
    </Dialog.Root>
  );
}
