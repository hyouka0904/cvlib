"""Run a pipeline: validate it, stream every frame through the nodes in dependency order, and write a
run record (``result.json``) with outputs, timings per node and per group, and provenance.

Outputs are written to ``<out>/.partial`` and renamed to ``<out>/outputs`` when the run finishes, so
a run that was interrupted never leaves outputs that look complete. A run cannot resume half way:
if a previous attempt left anything behind, it is removed and the run starts again from the first
frame (and says so in the log), so track IDs and output files are never duplicated or mixed.
"""

from __future__ import annotations

import json
import shutil
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from cvlib.pipeline.spec import PipelineError, PipelineSpec, _ref, topo_order, validate
from cvlib.pipeline.types import SequenceInfo


class Cancelled(RuntimeError):
    pass


def run_pipeline(spec: PipelineSpec, out_dir: str | Path, device: str | None = None,
                 progress: str | Path | None = None, should_stop: Callable[[], bool] | None = None,
                 log: Callable[[str], Any] = print, use_cache: bool = True,
                 source_file: str | Path | None = None) -> dict[str, Any]:
    import cvlib.pipeline.nodes  # noqa: F401
    from cvlib.core.registry import PIPELINE_NODES
    from cvlib.engine.provenance import environment_info, file_hash
    from cvlib.engine.report import write_json_atomic
    from cvlib.pipeline.nodes import RunContext

    issues = validate(spec, deep=True)
    for i in issues:
        if i.level == "warning":
            log(str(i))
    if any(i.level == "error" for i in issues):
        raise PipelineError(issues)

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    partial, final = out_dir / ".partial", out_dir / "outputs"
    if partial.exists() or final.exists() or (out_dir / "result.json").exists():
        log("a previous attempt left outputs behind: they are removed and the run starts again from the first "
            "frame (pipelines cannot resume half way)")
        shutil.rmtree(partial, ignore_errors=True)
        shutil.rmtree(final, ignore_errors=True)
        (out_dir / "result.json").unlink(missing_ok=True)
    preview = out_dir / "preview.jpg"  # written by a video output now and then, for the GUI
    preview.unlink(missing_ok=True)
    partial.mkdir()
    prog = Path(progress) if progress else None
    if prog is not None:
        prog.parent.mkdir(parents=True, exist_ok=True)
        prog.write_text("", encoding="utf-8")

    order, _ = topo_order(spec)
    run = RunContext(partial, device, use_cache, log)
    nodes = {}
    for nid in order:
        n = spec.nodes[nid]
        cls = PIPELINE_NODES.get(n.type)
        nodes[nid] = cls(nid, cls.Params(**n.params), run)
    source_id = next(nid for nid in order if nodes[nid].category == "input")
    source = nodes[source_id]
    out_port = next(iter(source.outputs))
    seqs: list[SequenceInfo] = source.sequences()
    total = sum(s.frames for s in seqs) or None
    timings = {nid: 0.0 for nid in order}
    unit = source.unit
    done = 0  # items: frames, or tracks (a pose_input pipeline)
    video_frames = 0
    t_start = time.perf_counter()
    last_report = 0.0

    def report(final_: bool = False) -> None:
        nonlocal last_report
        now = time.perf_counter()
        if prog is None or (not final_ and now - last_report < 1.0):
            return
        last_report = now
        elapsed = now - t_start
        rec = {"step": done, "phase": "pipeline", "time": time.time(), f"{unit}s": done,
               # the frame count comes from the video's header, which can be off: never past 100 %, and 100 % at the end
               "progress": 1.0 if final_ else round(min(done / total, 0.999), 4) if total else 0.0,
               "fps": round(done / elapsed, 2) if elapsed else 0}
        if preview.exists():
            rec["preview"] = 1  # the GUI asks for the image only once there is one
        with prog.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")

    log(f"pipeline '{spec.name}': {len(order)} nodes, {len(seqs)} sequence(s), {total or '?'} {unit}s")
    seq_records = []
    try:
        for seq in seqs:
            for nid in order:
                nodes[nid].start_sequence(seq)
            n_seq = 0
            t0 = time.perf_counter()
            it = source.frames(seq)
            while True:
                ts = time.perf_counter()
                frame = next(it, None)
                timings[source_id] += time.perf_counter() - ts
                if frame is None:
                    break
                values: dict[tuple[str, str], Any] = {(source_id, out_port): frame}
                for nid in order[1:]:
                    node = nodes[nid]
                    inputs = {port: values[_ref(ref)] for port, ref in spec.nodes[nid].inputs.items()}
                    ts = time.perf_counter()
                    outs = node.process(frame, inputs)
                    timings[nid] += time.perf_counter() - ts
                    for port, v in outs.items():
                        values[(nid, port)] = v
                done += 1
                n_seq += 1
                report()
                if should_stop is not None and should_stop():
                    raise Cancelled("cancelled")
            for nid in order:
                nodes[nid].end_sequence(seq, True)
            n_frames = n_seq if unit == "frame" else int(seq.extra["frames"])
            video_frames += n_frames
            seq_records.append({"name": seq.name, "path": seq.path, "frames": n_frames, "fps": seq.fps,
                                "width": seq.width, "height": seq.height, "is_video": seq.is_video,
                                "start": seq.start, "stride": seq.stride, "seconds": round(time.perf_counter() - t0, 3),
                                **({"tracks": n_seq} if unit == "track" else {}),
                                **({"end": seq.extra["end"]} if "end" in seq.extra else {})})
            log(f"sequence '{seq.name}': {n_seq} {unit}s")
        summaries = {nid: nodes[nid].close() for nid in order}
    except BaseException:
        for nid in order:  # close open files; outputs stay in .partial and are never published
            try:
                nodes[nid].end_sequence(SequenceInfo("", "", 0, 0, 0, 0, False), False)
            except Exception:
                pass
        raise
    wall = time.perf_counter() - t_start
    report(final_=True)

    groups: dict[str, dict[str, float]] = {}
    per_node = {}
    for nid in order:
        node = nodes[nid]
        sec = timings[nid]
        per_node[nid] = {"type": node.type, "group": node.timing, "seconds": round(sec, 4),
                         "ms_per_frame": round(1000 * sec / video_frames, 3) if video_frames else None}
        g = groups.setdefault(node.timing, {"seconds": 0.0})
        g["seconds"] += sec
    for g in groups.values():
        g["seconds"] = round(g["seconds"], 4)
        g["ms_per_frame"] = round(1000 * g["seconds"] / video_frames, 3) if video_frames else None
        g["fps"] = round(video_frames / g["seconds"], 2) if g["seconds"] > 0 else None
    model_frames = sum(s.get("frames_run", 0) for s in summaries.values() if isinstance(s, dict))
    cached = sum(s.get("frames_cached", 0) for s in summaries.values() if isinstance(s, dict))
    if "detector" in groups:
        det_s = groups["detector"]["seconds"]
        groups["detector"]["frames_run"] = model_frames
        groups["detector"]["frames_cached"] = cached
        groups["detector"]["ms_per_model_frame"] = round(1000 * det_s / model_frames, 3) if model_frames else None

    shutil.rmtree(final, ignore_errors=True)
    partial.rename(final)
    result = {
        "pipeline": spec.to_dict(), "pipeline_sha256": spec.digest(),
        "pipeline_file": str(source_file) if source_file else None,
        "pipeline_file_sha256": file_hash(source_file) if source_file and Path(source_file).is_file() else None,
        "outputs_dir": "outputs", "frames": video_frames, "sequences": seq_records,
        **({"tracks": done} if unit == "track" else {}),
        "seconds": round(wall, 3), "fps": round(video_frames / wall, 2) if wall > 0 else None,
        "timing": {"groups": groups, "nodes": per_node,
                   "note": "detector time includes cache reads; frames_run counts model calls"},
        "nodes": summaries,
        "warnings": [i.to_dict() for i in issues if i.level == "warning"],
        "provenance": {"env": environment_info(), "nodes": {nid: nodes[nid].provenance() for nid in order}},
    }
    for nid in order:
        nodes[nid].finish(result, final)
    write_json_atomic(out_dir / "result.json", result, indent=1, default=str)  # the GUI may ask for it right now
    log(f"done: {done} {unit}s in {wall:.1f} s ({result['fps']} fps end to end)")
    return result
