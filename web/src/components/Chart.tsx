import * as echarts from "echarts/core";
import { LineChart } from "echarts/charts";
import { DataZoomComponent, GridComponent, LegendComponent, TooltipComponent } from "echarts/components";
import { CanvasRenderer } from "echarts/renderers";
import { useEffect, useRef } from "react";

import { useTheme } from "../lib/theme";

echarts.use([LineChart, GridComponent, TooltipComponent, LegendComponent, DataZoomComponent, CanvasRenderer]);

export interface Series { name: string; data: [number, number][] }

// Categorical palette checked for contrast on both themes; colours that sit side by side differ in lightness.
const PALETTE = { dark: ["#4FD1C5", "#F5B84B", "#8FA7FF", "#F38BA8", "#B7E07A", "#C9A3FF"], light: ["#0B7D74", "#9A6410", "#3A52C4", "#B83266", "#4E7A12", "#7542C4"] };

function css(name: string) {
  return getComputedStyle(document.documentElement).getPropertyValue(name).trim();
}

export function LineChartView({ series, height = 240, logY = false, title }: { series: Series[]; height?: number; logY?: boolean; title?: string }) {
  const ref = useRef<HTMLDivElement>(null);
  const chart = useRef<echarts.ECharts | null>(null);
  const theme = useTheme((s) => s.theme);

  useEffect(() => {
    if (!ref.current) return;
    const c = echarts.init(ref.current, undefined, { renderer: "canvas" });
    chart.current = c;
    const ro = new ResizeObserver(() => c.resize());
    ro.observe(ref.current);
    return () => {
      ro.disconnect();
      c.dispose();
      chart.current = null;
    };
  }, []);

  useEffect(() => {
    const muted = css("--muted");
    const line = css("--line");
    const reduce = matchMedia("(prefers-reduced-motion: reduce)").matches;
    chart.current?.setOption(
      {
        animation: !reduce,
        color: PALETTE[theme],
        title: title ? { text: title, textStyle: { color: css("--text"), fontSize: 13, fontWeight: 500 } } : undefined,
        grid: { left: 48, right: 16, top: series.length > 1 ? 36 : 16, bottom: 28 },
        tooltip: { trigger: "axis", backgroundColor: css("--panel"), borderColor: line, textStyle: { color: css("--text"), fontSize: 12 } },
        legend: series.length > 1 ? { top: 0, textStyle: { color: muted, fontSize: 12 }, type: "scroll" } : undefined,
        xAxis: { type: "value", min: "dataMin", axisLabel: { color: muted, fontSize: 11 }, axisLine: { lineStyle: { color: line } }, splitLine: { show: false } },
        yAxis: { type: logY ? "log" : "value", scale: true, axisLabel: { color: muted, fontSize: 11 }, splitLine: { lineStyle: { color: line } } },
        series: series.map((s) => ({ name: s.name, type: "line", data: s.data, showSymbol: s.data.length < 30, symbolSize: 5, lineStyle: { width: 2 }, sampling: "lttb" })),
      },
      { notMerge: true },
    );
  }, [series, theme, logY, title]);

  return <div ref={ref} style={{ height, width: "100%" }} role="img" aria-label={title ?? series.map((s) => s.name).join(", ")} />;
}
