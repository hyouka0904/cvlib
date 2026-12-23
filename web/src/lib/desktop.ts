// The window of `cvlib app` (cvlib/app/window.py): its functions exist only there, in a browser they are missing.
import { useEffect, useState } from "react";

interface Bridge { pick(kind: string, multiple: boolean): Promise<string[]> }
interface App { local: boolean; home(): void }

declare global {
  interface Window { pywebview?: { api?: Bridge }; __cvlibApp?: App }
}

export const appWindow = (): App | undefined => (window.pywebview?.api ? window.__cvlibApp : undefined);

/** The app's functions, which are put into the page a moment after it was loaded. */
export function useAppWindow(): App | undefined {
  const [app, setApp] = useState(appWindow);
  useEffect(() => {
    if (app) return;
    let tries = 0;
    const h = window.setInterval(() => { const a = appWindow(); if (a) setApp(a); if (a || ++tries > 20) window.clearInterval(h); }, 500);
    return () => window.clearInterval(h);
  }, [app]);
  return app;
}
