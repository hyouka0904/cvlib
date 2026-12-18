import { beforeEach } from "vitest";
import "@testing-library/jest-dom/vitest";

// the guided tour starts on a first visit; tests that want it clear this key
beforeEach(() => localStorage.setItem("cvlib.tour.done", "1"));
