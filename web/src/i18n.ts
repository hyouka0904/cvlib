import i18n from "i18next";
import { initReactI18next } from "react-i18next";

import en from "./locales/en.json";
import zhTW from "./locales/zh-TW.json";

export const LANGS = { en: "English", "zh-TW": "繁體中文" } as const;
export type Lang = keyof typeof LANGS;

function initialLang(): Lang {
  const saved = localStorage.getItem("cvlib.lang");
  if (saved === "en" || saved === "zh-TW") return saved;
  const asked = new URLSearchParams(location.search).get("lang"); // chosen on the start page of the desktop app
  if (asked === "en" || asked === "zh-TW") return asked;
  return navigator.language.toLowerCase().startsWith("zh") ? "zh-TW" : "en";
}

i18n.use(initReactI18next).init({
  resources: { en: { translation: en }, "zh-TW": { translation: zhTW } },
  lng: initialLang(),
  fallbackLng: "en",
  interpolation: { escapeValue: false },
});

export function setLang(lang: Lang) {
  localStorage.setItem("cvlib.lang", lang);
  document.documentElement.lang = lang;
  void i18n.changeLanguage(lang);
}

document.documentElement.lang = i18n.language;
export default i18n;
