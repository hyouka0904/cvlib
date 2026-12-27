import { QueryClient, QueryClientProvider, useQueryClient } from "@tanstack/react-query";
import { lazy, type ReactNode } from "react";
import { BrowserRouter, Route, Routes } from "react-router-dom";

import { Layout } from "./components/Layout";
import { useLiveConnection } from "./lib/live";

// Every page is a file of its own: the first one is there sooner, and the drawing libraries load where they are used
const Compare = lazy(() => import("./pages/Compare").then((m) => ({ default: m.Compare })));
const Components = lazy(() => import("./pages/Components").then((m) => ({ default: m.Components })));
const Annotate = lazy(() => import("./pages/Annotate").then((m) => ({ default: m.Annotate })));
const Data = lazy(() => import("./pages/Data").then((m) => ({ default: m.Data })));
const Dataset = lazy(() => import("./pages/Dataset").then((m) => ({ default: m.Dataset })));
const ExperimentDetail = lazy(() => import("./pages/ExperimentDetail").then((m) => ({ default: m.ExperimentDetail })));
const Experiments = lazy(() => import("./pages/Experiments").then((m) => ({ default: m.Experiments })));
const Inference = lazy(() => import("./pages/Inference").then((m) => ({ default: m.Inference })));
const LivePage = lazy(() => import("./pages/Live").then((m) => ({ default: m.Live })));
const ModelDetail = lazy(() => import("./pages/Models").then((m) => ({ default: m.ModelDetail })));
const Models = lazy(() => import("./pages/Models").then((m) => ({ default: m.Models })));
const Overview = lazy(() => import("./pages/Overview").then((m) => ({ default: m.Overview })));
const Pipelines = lazy(() => import("./pages/Pipelines").then((m) => ({ default: m.Pipelines })));
const Study = lazy(() => import("./pages/Study").then((m) => ({ default: m.Study })));
const ScenePage = lazy(() => import("./pages/ScenePage").then((m) => ({ default: m.ScenePage })));
const Shapes = lazy(() => import("./pages/Shapes").then((m) => ({ default: m.Shapes })));
const Settings = lazy(() => import("./pages/Settings").then((m) => ({ default: m.Settings })));
const Settle = lazy(() => import("./pages/Settle").then((m) => ({ default: m.Settle })));
const Tracking = lazy(() => import("./pages/Tracking").then((m) => ({ default: m.Tracking })));
const Editor = lazy(() => import("./pages/Editor").then((m) => ({ default: m.Editor })));
const PipelineEditor = lazy(() => import("./pages/PipelineEditor").then((m) => ({ default: m.PipelineEditor })));

function Live({ children }: { children: ReactNode }) {
  useLiveConnection(useQueryClient());
  return <>{children}</>;
}

export function AppRoutes() {
  return (
    <Routes>
      <Route element={<Layout />}>
        <Route index element={<Overview />} />
        <Route path="data" element={<Data />} />
        <Route path="data/:id" element={<Dataset />} />
        <Route path="data/:id/settle/:other" element={<Settle />} />
        <Route path="scenes/:name" element={<ScenePage />} />
        <Route path="3d" element={<Shapes />} />
        <Route path="models" element={<Models />} />
        <Route path="models/*" element={<ModelDetail />} />
        <Route path="components" element={<Components />} />
        <Route path="experiments" element={<Experiments />} />
        <Route path="experiments/:id" element={<ExperimentDetail />} />
        <Route path="studies/:id" element={<Study />} />
        <Route path="compare" element={<Compare />} />
        <Route path="inference" element={<Inference />} />
        <Route path="live" element={<LivePage />} />
        <Route path="pipelines" element={<Pipelines />} />
        <Route path="tracking/:id" element={<Tracking />} />
        <Route path="settings" element={<Settings />} />
        <Route path="*" element={<Overview />} />
      </Route>
      <Route element={<Layout full />}>
        <Route path="annotate/:id" element={<Annotate />} />
        <Route path="editor" element={<Editor />} />
        <Route path="pipelines/edit/:name" element={<PipelineEditor />} />
      </Route>
    </Routes>
  );
}

export function App() {
  const client = new QueryClient({ defaultOptions: { queries: { staleTime: 10_000, refetchOnWindowFocus: false } } });
  return (
    <QueryClientProvider client={client}>
      <Live>
        <BrowserRouter>
          <AppRoutes />
        </BrowserRouter>
      </Live>
    </QueryClientProvider>
  );
}
