import { create } from "zustand";

export type Theme = "dark" | "light";

function apply(theme: Theme) {
  document.documentElement.classList.toggle("light", theme === "light");
}

const initial: Theme = localStorage.getItem("cvlib.theme") === "light" ? "light" : "dark";
apply(initial);

export const useTheme = create<{ theme: Theme; set: (t: Theme) => void; toggle: () => void }>((set, get) => ({
  theme: initial,
  set: (theme) => {
    localStorage.setItem("cvlib.theme", theme);
    apply(theme);
    set({ theme });
  },
  toggle: () => get().set(get().theme === "dark" ? "light" : "dark"),
}));
