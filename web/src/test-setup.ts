import { beforeEach } from "vitest";
import "@testing-library/jest-dom/vitest";
import { configure } from "@testing-library/react";

// pages load on first use, which takes more than the usual second on a busy machine
configure({ asyncUtilTimeout: 10_000 });

// the guided tour starts on a first visit; tests that want it clear this key
beforeEach(() => localStorage.setItem("cvlib.tour.done", "1"));
