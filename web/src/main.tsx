import { StrictMode } from "react";
import { createRoot } from "react-dom/client";

import "./i18n";
import "./lib/theme";
import "./styles.css";
import { App } from "./App";

// A page of the version before an update is gone from the server: load the new version, once per missing file
window.addEventListener("vite:preloadError", (e) => {
  const missing = String((e as unknown as { payload?: Error }).payload?.message ?? "");
  if (sessionStorage.getItem("cvlib.reloaded") === missing) return;
  sessionStorage.setItem("cvlib.reloaded", missing);
  e.preventDefault();
  window.location.reload();
});

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <App />
  </StrictMode>,
);
