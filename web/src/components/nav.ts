import type { ComponentType } from "react";

import { IconCompare, IconComponents, IconData, IconFlask, IconHome, IconLive, IconModels, IconPipeline, IconPlay } from "./icons";

export const NAV: { to: string; key: string; icon: ComponentType<{ size?: number }>; mobile?: boolean }[] = [
  { to: "/", key: "overview", icon: IconHome, mobile: true },
  { to: "/data", key: "data", icon: IconData },
  { to: "/models", key: "models", icon: IconModels },
  { to: "/components", key: "components", icon: IconComponents },
  { to: "/experiments", key: "experiments", icon: IconFlask, mobile: true },
  { to: "/compare", key: "compare", icon: IconCompare, mobile: true },
  { to: "/inference", key: "inference", icon: IconPlay },
  { to: "/live", key: "live", icon: IconLive },
  { to: "/pipelines", key: "pipelines", icon: IconPipeline, mobile: true },
];
