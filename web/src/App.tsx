import { QueryClient, QueryClientProvider, useQueryClient } from "@tanstack/react-query";
import { lazy, Suspense, type ReactNode } from "react";
import { BrowserRouter, Route, Routes } from "react-router-dom";

import { Layout } from "./components/Layout";
import { useLiveConnection } from "./lib/live";
import { Compare } from "./pages/Compare";
import { Components } from "./pages/Components";
import { Annotate } from "./pages/Annotate";
import { Data } from "./pages/Data";
import { Dataset } from "./pages/Dataset";
import { ExperimentDetail } from "./pages/ExperimentDetail";
import { Experiments } from "./pages/Experiments";
import { Inference } from "./pages/Inference";
import { Live as LivePage } from "./pages/Live";
import { ModelDetail, Models } from "./pages/Models";
import { Overview } from "./pages/Overview";
import { Pipelines } from "./pages/Pipelines";
import { Study } from "./pages/Study";
import { ScenePage } from "./pages/ScenePage";
import { Shapes } from "./pages/Shapes";
import { Settings } from "./pages/Settings";
import { Settle } from "./pages/Settle";
import { Tracking } from "./pages/Tracking";

// React Flow is only needed by the editor, so it loads with that page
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
        <Route path="editor" element={<Suspense fallback={null}><Editor /></Suspense>} />
        <Route path="pipelines/edit/:name" element={<Suspense fallback={null}><PipelineEditor /></Suspense>} />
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
