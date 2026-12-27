import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { beforeEach, describe, expect, it, vi } from "vitest";

import { setLang } from "../i18n";
import type { ActionResults, ActionRun, ActionSegment } from "../lib/actions";
import type { ClassificationReport } from "../lib/api";
import { ActionDataset } from "../pages/ActionDataset";
import contract from "../contract.json";
import { fitsProject, type TaskOptions } from "../lib/options";
import { ActionPanel, LabelPanel, RecogniseDialog, useActionLabels } from "./ActionPanels";
import { ClassificationReportView } from "./ClassificationReport";

const project = { id: 1, name: "moves", task: "action", labels: [{ id: 1, name: "wave", color: "#f00", attributes: [] }, { id: 2, name: "sit", color: "#0f0", attributes: [] }], tags: [], created_at: 1, datasets: [{ id: 3, project_id: 1, name: "default", created_at: 1 }] };
const sent: { method: string; path: string; body: unknown }[] = [];
let segments: object[] = [];
let overview: object = {};

beforeEach(() => {
  setLang("en");
  localStorage.clear();
  sent.length = 0;
  segments = [{ id: 11, source_id: 1, track_id: 2, start_frame: 0, end_frame: 9, label_id: 2 }];
  vi.stubGlobal("fetch", vi.fn(async (url: string, init?: RequestInit) => {
    const path = url.split("?")[0], method = init?.method ?? "GET";
    if (method !== "GET") {
      sent.push({ method, path, body: init?.body ? JSON.parse(String(init.body)) : undefined });
      return new Response(method === "DELETE" ? null : "{}", { status: method === "DELETE" ? 204 : 200, headers: { "content-type": "application/json" } });
    }
    const body = path === "/api/annotate/projects" ? [project] : path.endsWith("/actions/segments") ? { source: null, segments }
      : path.endsWith("/actions") ? overview : path === "/api/jobs" ? { jobs: [], next: null }
        : path === "/api/pose-jobs" ? [{ id: 5, name: "walk", node: "json", tracker: "tracker", skeleton: "kite", sequences: [{ name: "a", frames: 60, fps: 10 }, { name: "b", frames: 30, fps: 15 }] }] : [];
    return new Response(JSON.stringify(body), { headers: { "content-type": "application/json" } });
  }));
});
const show = (el: React.ReactNode) => {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  client.setQueryData(["project-options"], contract.project_options); // the dataset page waits for them
  return render(<QueryClientProvider client={client}><MemoryRouter>{el}</MemoryRouter></QueryClientProvider>);
};

function Labels({ frame, track = 1 }: { frame: number; track?: number | null }) {
  const labels = useActionLabels(5, "a", "json", 3);
  return <LabelPanel labels={labels} job={5} seq="a" node="json" track={track} frame={frame} span={{ start: 0, end: 59 }} fps={10} onJump={() => undefined} />;
}

const tasks = contract.project_options.tasks as Record<string, TaskOptions>;

describe("action labels", () => {
  it("saves a segment of the selected track with both frames and the class", async () => {
    show(<Labels frame={12} />);
    fireEvent.click(await screen.findByTestId("act-start-here"));
    fireEvent.change(screen.getByTestId("act-end"), { target: { value: "30" } });
    expect(screen.getByTestId("act-save")).toBeDisabled(); // no class yet
    fireEvent.click(screen.getByRole("radio", { name: "wave" }));
    expect(screen.getByText(/1\.20–3\.10 s/)).toBeInTheDocument();
    fireEvent.click(screen.getByTestId("act-save"));
    await waitFor(() => expect(sent).toHaveLength(1));
    expect(sent[0]).toEqual({ method: "POST", path: "/api/annotate/datasets/3/actions/segments", body: { track_id: 1, start_frame: 12, end_frame: 30, label_id: 1, job_id: 5, node: "json", sequence: "a" } });
  });
  it("remembers the dataset a link opened", async () => {
    const { unmount } = show(<Labels frame={0} />); // opened with dataset 3 in the address
    await screen.findByTestId("act-start-here");
    unmount();
    function Plain() { const l = useActionLabels(5, "a", "json", null); return <span data-testid="now">{l.current?.name}</span>; }
    show(<Plain />);
    await waitFor(() => expect(screen.getByTestId("now")).toHaveTextContent("moves / default"));
  });
  it("refuses an end before the start", async () => {
    show(<Labels frame={12} />);
    fireEvent.click(await screen.findByTestId("act-start-here"));
    fireEvent.change(screen.getByTestId("act-end"), { target: { value: "5" } });
    fireEvent.click(screen.getByRole("radio", { name: "wave" }));
    expect(screen.getByTestId("act-save")).toBeDisabled();
  });
  it("edits a saved segment on its own track and deletes it", async () => {
    show(<Labels frame={12} />);
    fireEvent.click(await screen.findByRole("button", { name: "Edit" }));
    expect(screen.getByTestId("act-track")).toHaveTextContent("#2");
    fireEvent.change(screen.getByTestId("act-end"), { target: { value: "15" } });
    fireEvent.click(screen.getByTestId("act-save"));
    await waitFor(() => expect(sent[0]).toEqual({ method: "PUT", path: "/api/annotate/actions/segments/11", body: { track_id: 2, start_frame: 0, end_frame: 15, label_id: 2 } }));
    fireEvent.click(screen.getByRole("button", { name: /Delete the segment of track #2/ }));
    await waitFor(() => expect(sent[1]?.method).toBe("DELETE"));
  });
});

const seg = (a: number, b: number, action: string | null, more = {}): ActionSegment => ({ start_frame: a, end_frame: b, start_time: a / 10, end_time: (b + 1) / 10, class: action ? 0 : null, action, score: action ? 0.93 : null, reason: action ? null : "low_score", candidate: action ? null : "sit", candidate_score: action ? null : 0.41, ...more });
const results = { node: "actions", file: "actions.jsonl", csv: "actions.csv", meta_file: "actions.meta.json",
  meta: { classes: ["wave", "sit"], rules: { threshold: 0.6 }, sequence: {}, source: { job: 5, node: "json", file: "p", sha256: "x" }, model: { job: 8, recipe: "r" } },
  tracks: [1, 2].map((id) => ({ video: "a.mp4", sequence: "a", track_id: id, fps: 10, first_frame: 0, last_frame: 19, segments: id === 1 ? [seg(0, 9, "wave"), seg(10, 19, null)] : [seg(0, 19, "sit")] })) } as unknown as ActionResults;
const run: ActionRun = { id: 9, name: "actions-5", status: "done", sequence: "a", stale: false, outputs: [{ node: "actions", file: "actions.jsonl", csv: "actions.csv", meta: "actions.meta.json" }] };

describe("recognised actions", () => {
  const panel = (track: number | null, frame: number, r = run) => <ActionPanel runs={[r]} usable={[r]} run={r} results={results} error={null} track={track} frame={frame} onRun={() => undefined} onChoose={() => undefined} onJump={() => undefined} />;
  it("shows the selected track's action and range on the current frame", () => {
    const { unmount } = show(panel(1, 9));
    expect(screen.getByTestId("action-name")).toHaveTextContent("wave93.0%");
    expect(screen.getByTestId("action-range")).toHaveTextContent("frames 0–9 · 0.00–1.00 s");
    expect(screen.getByTestId("act-csv")).toHaveAttribute("href", "/api/jobs/9/files/outputs/actions.csv");
    unmount();
    show(panel(2, 9));
    expect(screen.getByTestId("action-name")).toHaveTextContent("sit"); // another track, the same frame
  });
  it("says why a stretch is unknown, and warns about changed poses", () => {
    show(panel(1, 10, { ...run, stale: true }));
    expect(screen.getByTestId("action-name")).toHaveTextContent("Unknown");
    expect(screen.getByText(/Score below the threshold \(best: sit 41%\)/)).toBeInTheDocument();
    expect(screen.getByText(/pose result has changed/)).toBeInTheDocument();
  });
});

describe("action report", () => {
  it("links a misclassified window to its video, track and frames", () => {
    const p = { score: 0.8, true_score: 0.2, top: [[1, 0.8]] as [number, number][], job: 5, sequence: "a", file: "a.mp4" };
    const report = { task: "action", classes: [{ id: 1, name: "wave" }, { id: 2, name: "sit" }], metrics: { top1: 0.5, macro_f1: 0.33, segment_top1: 1 }, per_class: [{ index: 0, id: 1, name: "wave", support: 2, predicted: 1, precision: 1, recall: 0.5, f1: 0.67 }],
      confusion: [[1, 1], [0, 0]], num_samples: 2, num_segments: 1, best_metric: "macro_f1", train_counts: [4, 4], train_segments: [2, 2], val_segments: [1, 0], train_groups: 3, val_groups: 1, val_skipped: { no_keypoints: 1 },
      predictions: [{ ...p, index: 0, true: 0, pred: 0, track_id: 1, start_frame: 0, end_frame: 9 }, { ...p, index: 1, true: 0, pred: 1, track_id: 2, start_frame: 20, end_frame: 29 }] } as unknown as ClassificationReport;
    show(<ClassificationReportView jobId={8} report={report} />);
    const table = screen.getByTestId("act-windows");
    expect(within(table).getAllByRole("link")).toHaveLength(1);
    expect(within(table).getByRole("link")).toHaveAttribute("href", "/tracking/5?seq=a&track=2&frame=20&start=20&end=29");
    expect(screen.getByTestId("act-split")).toHaveTextContent("3 for training, 1 for validation. 1 segment(s)");
    expect(screen.getByText("2 / 1")).toBeInTheDocument(); // windows / segments
  });
});

describe("action dataset", () => {
  it("lists labelled videos with their recording, joins copies by group, and offers the unlabelled ones", async () => {
    overview = { sources: [{ id: 1, dataset_id: 3, job_id: 5, node: "json", sequence: "a", video_path: "/v/a.mp4", group: "", fps: 10, frames: 60, step: 1, state: "changed", recording: 1, segments: 4 }], recordings: 1, segments: 4,
      classes: [{ label_id: 1, name: "wave", segments: 4, seconds: 3.2, recordings: 1 }], warnings: [{ kind: "recordings", count: 1 }, { kind: "changed", job: 5, sequence: "a" }] };
    const d = { id: 3, project_id: 1, name: "default", created_at: 1, project, status_counts: {}, items: 1, pending: 0, errors: 0, snapshots: [] } as never;
    show(<ActionDataset d={d} />);
    expect(await screen.findByTestId("act-warnings")).toHaveTextContent("Labels from 1 recording(s)");
    fireEvent.change(screen.getByLabelText("Group of a"), { target: { value: "take 1" } });
    fireEvent.blur(screen.getByLabelText("Group of a"));
    await waitFor(() => expect(sent[0]).toEqual({ method: "PATCH", path: "/api/annotate/actions/sources/1", body: { group: "take 1" } }));
    fireEvent.click(screen.getByRole("button", { name: "Accept new result" }));
    await waitFor(() => expect(sent[1].body).toEqual({ accept: true }));
    const links = within(await screen.findByTestId("act-pose-jobs")).getAllByRole("link");
    expect(links.map((a) => a.getAttribute("href"))).toEqual(["/tracking/5?seq=b&dataset=3"]);
  });
  it("trains with action recipes only", () => {
    expect(fitsProject("action", tasks.action, true)).toBe(true);
    expect(fitsProject("keypoint", tasks.action, true)).toBe(false);
    expect(fitsProject("action", tasks.detect)).toBe(false);
  });
});

describe("recognise dialog", () => {
  it("can queue again after it was closed with its button", async () => {
    const ok = (b: unknown) => new Response(JSON.stringify(b), { headers: { "content-type": "application/json" } });
    vi.stubGlobal("fetch", vi.fn(async (url: string) => {
      const path = url.split("?")[0];
      return ok(path === "/api/recipes" ? [{ id: "r", task: "action" }] : path === "/api/jobs" ? { jobs: [{ id: 4, name: "m", kind: "train", status: "done", recipe_id: "r" }], next: null }
        : path.endsWith("/run") ? { jobs: [{ id: 9 }] } : { spec: {} });
    }));
    const onQueued = vi.fn();
    show(<RecogniseDialog open onClose={() => undefined} onQueued={onQueued} job={5} seq="a" node="json" several={false} />);
    await waitFor(() => expect(screen.getByTestId("act-queue")).toBeEnabled());
    fireEvent.click(screen.getByTestId("act-queue"));
    expect(await screen.findByText("#9")).toBeInTheDocument();
    expect(onQueued).toHaveBeenCalledOnce();
    fireEvent.click(screen.getAllByRole("button", { name: "Close" }).at(-1)!);
    await waitFor(() => expect(screen.getByTestId("act-queue")).toBeEnabled());
  });
});
