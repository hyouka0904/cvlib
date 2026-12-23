// Runs in every page of the app window: a lost connection, the questions of ssh, and what is not saved yet.
(() => {
  if (window.__cvlibApp) return;
  const zh = /^zh/i.test(document.documentElement.lang || navigator.language);
  const T = zh ? {
    lost: "和 {m} 的連線中斷。工作仍在那台主機上繼續，未儲存的變更留在此頁。", lostHere: "本機的 cvlib 伺服器已結束。工作仍會繼續。",
    again: "重新連線", home: "回到起始頁", noGui: "那台主機的 cvlib 還沒有建置圖形介面。請在它的資料夾執行：cd web && npm ci && npm run build", trying: "正在重新連線…", ok: "確定", cancel: "取消",
    unsaved: "還有未儲存的變更，仍要離開？", answer: "回答",
  } : {
    lost: "The connection to {m} was lost. Its jobs go on; what you have not saved stays on this page.", lostHere: "The cvlib server on this computer has ended. Jobs go on.",
    again: "Reconnect", home: "Start page", noGui: "The graphical interface of cvlib was not built on that machine. In its folder run: cd web && npm ci && npm run build", trying: "Reconnecting…", ok: "OK", cancel: "Cancel",
    unsaved: "Something is not saved yet. Leave anyway?", answer: "Answer",
  };
  const api = () => window.pywebview && window.pywebview.api;
  const unsaved = () => { const e = new Event("beforeunload", { cancelable: true }); window.dispatchEvent(e); return e.defaultPrevented; };
  const el = (tag, props, ...children) => { const e = Object.assign(document.createElement(tag), props); e.append(...children); return e; };

  // a question of ssh as a form; `done` gets the text, or null when the user gives up
  const question = (p, done) => {
    const input = el("input", { type: p.secret ? "password" : "text", autocomplete: "off", ariaLabel: T.answer });
    const form = el("form", { className: "cvlib-question" }, el("pre", { textContent: p.text }));
    if (p.kind !== "none") form.append(input, el("div", {}, el("button", { textContent: T.ok }), el("button", { type: "button", textContent: T.cancel, onclick: () => done(null) })));
    form.onsubmit = (e) => { e.preventDefault(); done(input.value); input.value = ""; };
    setTimeout(() => input.focus(), 50);
    return form;
  };

  const box = el("div", { role: "alert" });
  const root = el("div", {});
  const shadow = root.attachShadow({ mode: "open" });
  shadow.append(el("style", { textContent: `
    div[role=alert]{position:fixed;z-index:99999;left:50%;top:12px;transform:translateX(-50%);max-width:min(720px,92vw);background:#3a1d22;color:#ffe3e3;border:1px solid #ff6b6b;border-radius:12px;padding:12px 16px;font:14px/1.5 system-ui,sans-serif;box-shadow:0 8px 30px #0009}
    button{margin:8px 8px 0 0;padding:6px 14px;border-radius:8px;border:1px solid #ff9c9c;background:transparent;color:inherit;font:inherit;cursor:pointer}
    input{display:block;width:100%;box-sizing:border-box;margin-top:6px;padding:8px;border-radius:8px;border:1px solid #ff9c9c;background:#0006;color:inherit;font:inherit}
    pre{white-space:pre-wrap;margin:8px 0 0;font:13px/1.5 ui-monospace,monospace}` }), box);

  // a link to a picture in a new tab would open the browser, which does not have the key
  document.addEventListener("click", (e) => {
    const a = e.target.closest && e.target.closest("a[target=_blank]");
    if (!a || a.origin !== location.origin) return;
    e.preventDefault();
    const close = () => { full.remove(); document.removeEventListener("keydown", key, true); };
    const key = (k) => { if (k.key === "Escape") { k.stopPropagation(); close(); } };
    const full = el("div", { onclick: close, role: "dialog" }, el("img", { src: a.href, alt: "", style: "max-width:100%;max-height:100%" }));
    full.style.cssText = "position:fixed;inset:0;z-index:99998;background:#000d;display:flex;align-items:center;justify-content:center;cursor:zoom-out";
    document.addEventListener("keydown", key, true);
    document.body.append(full);
  }, true);

  const gui = () => !!document.getElementById("root"); // else the server's hint that the GUI was not built
  let shown = "";
  const overlay = (s) => {
    const key = JSON.stringify([s.lost, s.busy, s.error, s.prompt && s.prompt.id]);
    if (key === shown) return;
    shown = key;
    box.replaceChildren();
    if (!s.lost && gui()) { root.remove(); return; }
    if (!s.lost) {
      box.append(T.noGui, el("div", {}, el("button", { textContent: T.home, onclick: () => app.home() })));
      document.body.append(root);
      return;
    }
    box.append(s.local ? T.lostHere : T.lost.replace("{m}", s.machine));
    if (s.error) box.append(el("pre", { textContent: s.error }));
    if (s.prompt) box.append(question(s.prompt, (a) => void api().answer(s.prompt.id, a)));
    else if (s.busy) box.append(el("div", { textContent: T.trying }));
    else box.append(el("div", {}, el("button", { textContent: T.again, onclick: () => void api().reconnect() }), el("button", { textContent: T.home, onclick: () => app.home() })));
    document.body.append(root);
  };

  const app = window.__cvlibApp = {
    zh, question, onState: null, local: false,
    home: () => { if (!unsaved() || window.confirm(T.unsaved)) void api().home(); },
  };
  let was = null;
  const look = async () => {
    try {
      const s = await api().state();
      app.local = s.local;
      if (app.onState) app.onState(s);
      else {
        overlay(s);
        const now = unsaved();
        if (now !== was) { was = now; await api().unsaved(now); }
      }
    } catch { /* the window is closing, or the functions are not there yet */ }
    setTimeout(look, 600);
  };
  look();
})();
