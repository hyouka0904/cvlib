"""REST endpoints of pipelines (``/api/pipelines``, ``/api/pipeline/...``) and of the tracking results of
pipeline jobs (``/api/jobs/{id}/tracking/...``).

Saved pipelines are YAML files under ``$CVLIB_HOME/pipelines``. Queuing one copies the file as it is
then to ``pipelines/.runs``, so editing a pipeline never changes a job that is already queued or done.
"""

from __future__ import annotations

import json
import re
import time
from collections.abc import Callable
from pathlib import Path
from typing import Annotated, Any

from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import PlainTextResponse, Response
from pydantic import BaseModel, ConfigDict, Field

from cvlib.pipeline.pose import pose_outputs
from cvlib.weights.download import cvlib_home

NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")
# names Windows will not create as files, whatever the extension
RESERVED = re.compile(r"^(con|prn|aux|nul|com[0-9]|lpt[0-9])(\..*)?$", re.IGNORECASE)


class SpecIn(BaseModel):
    model_config = ConfigDict(extra="forbid")
    spec: dict[str, Any] | None = None
    yaml: str | None = None


class ValidateIn(SpecIn):
    deep: bool = True


class SaveIn(SpecIn):
    overwrite: bool = True
    modified: float | None = Field(None, description="the file's modification time when it was loaded: a save "
                                                     "over a newer file is refused")


class NameIn(BaseModel):
    name: str


class TemplateIn(BaseModel):
    model_config = ConfigDict(extra="forbid")
    video: str | None = None
    images: str | None = None
    recipe: str | None = None
    weights: str | None = None
    job: int | None = None
    tracker: str | None = None
    ground_truth: str | None = None
    keypoint_recipe: str | None = None  # templates with a keypoint model (detect-keypoints, track-keypoints)
    keypoint_weights: str | None = None
    keypoint_job: int | None = None
    classifier_recipe: str | None = None  # detect-classify
    classifier_weights: str | None = None
    classifier_job: int | None = None
    pose_job: int | None = None  # recognize-actions: a finished pose-tracking job (or pose_path)
    pose_path: str | None = None
    pose_node: str | None = None
    pose_sequence: str | None = None
    action_recipe: str | None = None  # recognize-actions: the action model
    action_weights: str | None = None
    action_job: int | None = None
    threshold: float | None = Field(None, ge=0, le=1)


class RunIn(SpecIn):
    name: str | None = Field(None, description="a saved pipeline (or give spec / yaml)")
    job_name: str | None = None
    overrides: list[str] = Field(default_factory=list)
    priority: int | None = None
    gpus: int | None = Field(None, ge=0)
    grid: dict[str, list[Any]] | None = Field(None, description="a sweep: dotted keys (nodes.<id>.params.<key>, "
                                                                "nodes.<id>.type) and their values")


class ToAnnotationIn(BaseModel):
    model_config = ConfigDict(extra="forbid")
    dataset_id: int
    sequence: str
    node: str | None = Field(None, description="the tracker node (default: the only one)")
    include_lost: bool = Field(False, description="also keep predicted boxes of lost tracks")
    tolerance: float = Field(1.0, ge=0, le=20, description="keyframes are kept where interpolation is off by more "
                                                           "than this many pixels")


def _spec(body: SpecIn) -> Any:
    from cvlib.pipeline.spec import Issue, PipelineError, PipelineSpec

    try:
        if body.yaml is not None:
            return PipelineSpec.from_yaml(body.yaml)
        if body.spec is not None:
            return PipelineSpec.from_dict(body.spec)
    except PipelineError as e:
        raise HTTPException(422, {"message": str(e), "issues": [i.to_dict() for i in e.issues]}) from None
    raise HTTPException(422, {"message": "give spec or yaml", "issues": [Issue("error", "no pipeline").to_dict()]})


def pipeline_router(sch: Any, job_dict: Callable[[Any], dict[str, Any]], store: Any) -> APIRouter:
    r = APIRouter()

    def root() -> Path:
        return cvlib_home() / "pipelines"

    def path_of(name: str) -> Path:
        if not NAME.match(name) or name.endswith(".") or RESERVED.match(name):
            raise HTTPException(422, "a pipeline name is 1-64 letters, digits, '_', '-' or '.' (not ending in '.', "
                                     "and not a name Windows reserves such as 'con' or 'nul')")
        return root() / f"{name}.yaml"

    def existing(name: str) -> Path:
        p = path_of(name)
        if not p.is_file():
            raise HTTPException(404, f"no pipeline '{name}'")
        return p

    def issues_of(spec: Any, deep: bool) -> list[dict[str, Any]]:
        from cvlib.pipeline.spec import validate

        return [i.to_dict() for i in validate(spec, deep)]

    # ------------------------------------------------------------------ catalog
    @r.get("/pipeline/nodes")
    def nodes() -> dict[str, Any]:
        import cvlib.pipeline.nodes  # noqa: F401
        from cvlib.core.registry import PIPELINE_NODES, TRACKERS
        from cvlib.pipeline.types import ACCEPTS, PORT_TYPES
        from cvlib.tracking import DEFAULT_TRACKER

        return {"nodes": [PIPELINE_NODES.get(n).describe() for n in PIPELINE_NODES.names()],
                "default_tracker": DEFAULT_TRACKER, "trackers": TRACKERS.names(),
                "port_types": PORT_TYPES, "accepts": {k: list(v) for k, v in ACCEPTS.items()}}

    @r.get("/pipeline/templates")
    def templates() -> list[dict[str, Any]]:
        from cvlib.pipeline.templates import TEMPLATES

        return [{"name": k, "description": v["description"],
                 "nodes": {nid: n["type"] for nid, n in v["nodes"].items()}} for k, v in TEMPLATES.items()]

    @r.post("/pipeline/templates/{name}")
    def from_template(name: str, body: TemplateIn) -> dict[str, Any]:
        from cvlib.pipeline.templates import template

        try:
            spec = template(name, **body.model_dump(exclude_none=True))
        except KeyError as e:
            raise HTTPException(404 if "no template" in str(e) else 422, str(e).strip("'\"")) from None
        return {"spec": spec.to_dict(), "yaml": spec.to_yaml(), "issues": issues_of(spec, False)}

    @r.post("/pipeline/validate")
    def validate_(body: ValidateIn) -> dict[str, Any]:
        from cvlib.pipeline.spec import PipelineError, PipelineSpec

        try:
            spec = PipelineSpec.from_yaml(body.yaml) if body.yaml is not None else PipelineSpec.from_dict(body.spec)
        except PipelineError as e:
            return {"valid": False, "issues": [i.to_dict() for i in e.issues]}
        issues = issues_of(spec, body.deep)
        return {"valid": not any(i["level"] == "error" for i in issues), "issues": issues,
                "spec": spec.to_dict(), "yaml": spec.to_yaml()}

    # ------------------------------------------------------------------ saved pipelines
    @r.get("/pipelines")
    def list_() -> list[dict[str, Any]]:
        from cvlib.pipeline.spec import PipelineError, PipelineSpec

        out = []
        for p in sorted(root().glob("*.yaml")) if root().is_dir() else []:
            row: dict[str, Any] = {"name": p.stem, "modified": p.stat().st_mtime, "path": str(p)}
            try:
                spec = PipelineSpec.load(p)
                row.update(description=spec.description, nodes={nid: n.type for nid, n in spec.nodes.items()})
            except (PipelineError, OSError) as e:
                row["error"] = str(e)
            out.append(row)
        return out

    @r.get("/pipelines/{name}")
    def get(name: str, raw: bool = False) -> Any:
        from cvlib.pipeline.spec import PipelineError, PipelineSpec

        p = existing(name)
        text = p.read_text(encoding="utf-8")
        if raw:  # export
            return PlainTextResponse(text, headers={"Content-Disposition": f'attachment; filename="{name}.yaml"'})
        try:
            spec = PipelineSpec.from_yaml(text)
        except PipelineError as e:
            return {"name": name, "yaml": text, "spec": None, "modified": p.stat().st_mtime,
                    "issues": [i.to_dict() for i in e.issues]}
        return {"name": name, "yaml": text, "spec": spec.to_dict(), "modified": p.stat().st_mtime,
                "issues": issues_of(spec, False)}

    @r.put("/pipelines/{name}")
    def save(name: str, body: SaveIn) -> dict[str, Any]:
        """Save (or import) a pipeline. Drafts with errors are saved too; the issues come back."""
        p = path_of(name)
        spec = _spec(body)
        if p.exists():
            if not body.overwrite:
                raise HTTPException(409, f"a pipeline '{name}' exists")
            if body.modified is not None and p.stat().st_mtime > body.modified + 1e-3:
                raise HTTPException(409, f"'{name}' was changed elsewhere since it was opened; reload it first")
        spec.name = name
        spec.save(p)
        return {"name": name, "modified": p.stat().st_mtime, "spec": spec.to_dict(), "issues": issues_of(spec, False)}

    @r.post("/pipelines/{name}/duplicate", status_code=201)
    def duplicate(name: str, body: NameIn) -> dict[str, Any]:
        from cvlib.pipeline.spec import PipelineError, PipelineSpec

        src, dst = existing(name), path_of(body.name)
        if dst.exists():
            raise HTTPException(409, f"a pipeline '{body.name}' exists")
        try:
            spec = PipelineSpec.load(src)
        except PipelineError:  # a broken file is copied as it is, to be fixed in the copy
            dst.write_text(src.read_text(encoding="utf-8"), encoding="utf-8")
        else:
            spec.name = body.name
            spec.save(dst)
        return {"name": body.name, "modified": dst.stat().st_mtime}

    @r.delete("/pipelines/{name}", status_code=204)
    def delete(name: str) -> Response:
        existing(name).unlink()
        return Response(status_code=204)

    # ------------------------------------------------------------------ queue
    @r.post("/pipeline/run", status_code=201)
    def run(body: RunIn) -> dict[str, Any]:
        from cvlib.pipeline.spec import PipelineError, PipelineSpec

        if body.name and body.spec is None and body.yaml is None:
            try:
                spec = PipelineSpec.load(existing(body.name))
            except PipelineError as e:
                raise HTTPException(422, {"message": str(e), "issues": [i.to_dict() for i in e.issues]}) from None
        else:
            spec = _spec(body)
            if body.name:
                spec.name = body.name
        # the name is free text here: only safe characters reach the file name, which stays in .runs
        safe_name = re.sub(r"[^A-Za-z0-9_-]+", "_", spec.name).strip("_")[:48] or "pipeline"
        snap = root() / ".runs" / f"{safe_name}-{spec.digest()[:12]}.yaml"
        if not snap.exists():
            spec.save(snap)
        try:
            if body.grid:
                sweep, rows = sch.add_sweep(snap, body.grid, name=body.job_name or spec.name, kind="pipeline",
                                            gpus=body.gpus, priority=body.priority, overrides=body.overrides)
                return {"sweep": {"id": sweep.id, "name": sweep.name, "grid": sweep.grid},
                        "jobs": [job_dict(j) for j in rows],
                        "warnings": sorted({w for j in rows for w in getattr(j, "warnings", [])})}
            job = sch.add(snap, kind="pipeline", name=body.job_name or spec.name, gpus=body.gpus,
                          priority=body.priority, overrides=body.overrides)
        except ValueError as e:
            raise HTTPException(422, str(e)) from None
        return {"jobs": [job_dict(job)], "warnings": getattr(job, "warnings", [])}

    # ------------------------------------------------------------------ results of pipeline jobs
    def job_dir(job_id: int) -> tuple[Any, Path]:
        try:
            job = sch.get(job_id)
        except KeyError:
            raise HTTPException(404, f"no job {job_id}") from None
        if job.kind != "pipeline":
            raise HTTPException(422, f"job {job_id} is a {job.kind} job, not a pipeline")
        return job, Path(job.work_dir)

    def result_of(job_id: int) -> tuple[dict[str, Any], Path]:
        _, wd = job_dir(job_id)
        path = wd / "result.json"
        if not path.is_file():
            raise HTTPException(404, "the pipeline has not finished")
        return json.loads(path.read_text(encoding="utf-8")), wd

    def nodes_of(res: dict[str, Any], category: str) -> list[str]:
        import cvlib.pipeline.nodes  # noqa: F401
        from cvlib.core.registry import PIPELINE_NODES

        return [nid for nid, n in res["pipeline"]["nodes"].items()
                if n["type"] in PIPELINE_NODES and PIPELINE_NODES.get(n["type"]).category == category]

    def sequence(res: dict[str, Any], name: str) -> dict[str, Any]:
        for s in res["sequences"]:
            if s["name"] == name:
                return s
        raise HTTPException(404, f"no sequence '{name}' in this run")

    def safe(wd: Path, rel: str) -> Path:
        out = (wd / "outputs" / rel).resolve()
        if not out.is_relative_to((wd / "outputs").resolve()) or not out.is_file():
            raise HTTPException(404, f"no output '{rel}'")
        return out

    def tracker_node(res: dict[str, Any], node: str | None) -> str:
        trackers = nodes_of(res, "tracker")
        if node is None:
            if not trackers:
                raise HTTPException(422, "this pipeline has no tracker")
            return trackers[0]
        if node not in trackers:
            raise HTTPException(404, f"no tracker node '{node}'")
        return node

    @r.get("/jobs/{job_id}/tracking")
    def tracking(job_id: int) -> dict[str, Any]:
        """What the viewer needs: sequences, tracker nodes and their files, outputs, evaluation and errors."""
        res, wd = result_of(job_id)
        out: dict[str, Any] = {"sequences": res["sequences"], "frames": res["frames"], "fps": res["fps"],
                               "seconds": res["seconds"], "timing": res["timing"], "warnings": res["warnings"],
                               "pipeline": res["pipeline"], "trackers": {}, "outputs": {}, "evaluation": None,
                               "errors": {}}
        for nid in nodes_of(res, "tracker"):
            s = res["nodes"].get(nid) or {}
            out["trackers"][nid] = {"type": res["pipeline"]["nodes"][nid]["type"], "files": s.get("files", {}),
                                    "tracks": s.get("tracks"), "class_names": s.get("class_names"),
                                    "params": res["provenance"]["nodes"].get(nid, {}).get("params")}
        for nid in nodes_of(res, "output"):
            s = res["nodes"].get(nid) or {}
            keep = ("files", "file", "overlays", "colors", "classes")
            out["outputs"][nid] = {"type": res["pipeline"]["nodes"][nid]["type"],
                                   **{k: v for k, v in s.items() if k in keep}}
            if s.get("evaluation"):
                ev = json.loads(safe(wd, s["evaluation"]["file"]).read_text(encoding="utf-8"))
                out["evaluation"] = {"node": nid, **ev}
                out["evaluation"]["tracks_node"] = res["pipeline"]["nodes"][nid].get("inputs", {}).get(
                    "tracks", "").split(".")[0]
            for seq, e in (s.get("errors") or {}).items():
                out["errors"][seq] = {"node": nid, **e}
        out["poses"] = {nid: {k: v for k, v in p.items() if k != "meta_data"}
                        for nid, p in pose_outputs(res, wd / "outputs").items()}
        return out

    def pose_output(job_id: int, node: str | None) -> tuple[dict[str, Any], Path, str, dict[str, Any]]:
        res, wd = result_of(job_id)
        poses = pose_outputs(res, wd / "outputs")
        if not poses:
            raise HTTPException(404, "this run wrote no keypoints of tracks (a JSON output fed by a keypoint model "
                                     "whose crops come from a tracker)")
        if node is None:
            node = next(iter(poses))
        if node not in poses:
            raise HTTPException(404, f"no keypoint output '{node}'")
        return res, wd, node, poses[node]

    @r.get("/jobs/{job_id}/tracking/poses")
    def poses_of(job_id: int, sequence_: Annotated[str, Query(alias="sequence")], node: str | None = None,
                 start: int = 0, end: int | None = None, raw: bool = False) -> dict[str, Any]:
        """The keypoints of every track per frame: ``frames[f] = [[track_id, state, [x, y, score, ...] or null,
        skip_reason], ...]`` (all frames of the sequence in ``[start, end)``, also those without
        tracks). ``raw``: the points before smoothing."""
        from cvlib.pipeline.pose import iter_frames

        res, wd, nid, p = pose_output(job_id, node)
        sequence(res, sequence_)
        frames: dict[str, list] = {}
        for rec in iter_frames(safe(wd, p["file"]), sequence_):
            f = int(rec["frame"])
            if f < start or (end is not None and f >= end):
                continue
            frames[str(f)] = [[o.get("track_id"), o.get("state"),
                               [v for q in (raw and o.get("keypoints_raw")) or o["keypoints"]
                                for v in (q["x"], q["y"], q["score"])]
                               if o.get("keypoints") is not None else None, o.get("skip_reason")]
                              for o in rec.get("keypoints") or []]
        return {"node": nid, "sequence": sequence_, "tracker": p["tracker"], "skeleton": p["skeleton"],
                "min_score": p["min_score"], "smoothed": p["smoothed"], "file": p["file"], "frames": frames,
                "columns": ["track_id", "state", "keypoints (x, y, score per point)", "skip_reason"]}

    @r.get("/jobs/{job_id}/tracking/poses/series")
    def pose_series(job_id: int, sequence_: Annotated[str, Query(alias="sequence")], track: int,
                    node: str | None = None, raw: bool = False,
                    fmt: Annotated[str, Query(alias="format", pattern="^(json|csv)$")] = "json") -> Any:
        """One track's keypoints over time (the same values as the JSON Lines file), as JSON or CSV."""
        from cvlib.pipeline.pose import read_pose_series, series_csv

        res, wd, nid, p = pose_output(job_id, node)
        sequence(res, sequence_)
        s = read_pose_series(safe(wd, p["file"]), sequence_, [track], raw).get(sequence_, {}).get(track)
        if s is None:
            raise HTTPException(404, f"no track {track} in '{sequence_}'")
        if fmt == "csv":
            name = f"{sequence_}-track-{track}.csv"
            return PlainTextResponse(series_csv(s, p["skeleton"]["keypoints"]), media_type="text/csv",
                                     headers={"Content-Disposition": f'attachment; filename="{name}"'})
        return {"node": nid, "sequence": sequence_, "skeleton": p["skeleton"], **s}

    @r.get("/jobs/{job_id}/tracking/poses/export")
    def pose_export(job_id: int, node: str | None = None) -> Response:
        """A zip with the JSON Lines file, its meta file, and per sequence ``series/<sequence>.json`` (every track's
        time series) and ``series/<sequence>/track-<id>.csv``."""
        import io
        import zipfile

        from cvlib.pipeline.pose import read_pose_series, series_csv

        res, wd, nid, p = pose_output(job_id, node)
        jsonl = safe(wd, p["file"])
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
            z.write(jsonl, Path(p["file"]).name)
            z.write(safe(wd, p["meta"]), Path(p["meta"]).name)
            names = p["skeleton"]["keypoints"]
            for seq_name, tracks_ in read_pose_series(jsonl).items():
                z.writestr(f"series/{seq_name}.json", json.dumps({"sequence": seq_name, "skeleton": p["skeleton"],
                                                                  "tracks": {str(k): v for k, v in tracks_.items()}}))
                for tid, s in tracks_.items():
                    z.writestr(f"series/{seq_name}/track-{tid}.csv", series_csv(s, names))
        name = f"job-{job_id}-{Path(p['file']).stem}.zip"
        return Response(buf.getvalue(), media_type="application/zip",
                        headers={"Content-Disposition": f'attachment; filename="{name}"'})

    # ------------------------------------------------------------------ action recognition on pose tracks
    def action_outputs(job: Any) -> list[dict[str, Any]]:
        """The action outputs of a finished pipeline job, with the pose run they were made from."""
        try:
            res = json.loads((Path(job.work_dir) / "result.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return []
        return [{"node": nid, **s} for nid, s in res["nodes"].items()
                if isinstance(s, dict) and str(s.get("format", "")).startswith("cvlib-actions/")]

    def pose_input_of(job: Any) -> dict[str, Any] | None:
        """The parameters of a pipeline job's ``pose_input`` node (``None``: another pipeline)."""
        from cvlib.pipeline.spec import PipelineError, PipelineSpec

        key = (str(job.recipe), tuple(job.overrides or []))
        if key not in pose_inputs:
            try:
                spec = PipelineSpec.load(job.recipe, list(job.overrides or []))
                pose_inputs[key] = next((dict(n.params) for n in spec.nodes.values() if n.type == "pose_input"), None)
            except (PipelineError, OSError):
                return None
        return pose_inputs[key]

    pose_inputs: dict[Any, dict[str, Any] | None] = {}  # queued pipelines are copies that never change

    @r.get("/pose-jobs")
    def pose_jobs(limit: Annotated[int, Query(ge=1, le=500)] = 200) -> list[dict[str, Any]]:
        """Finished pipeline jobs that wrote keypoints of tracks, newest first: one row per keypoint output, with its
        sequences. These can be labelled with actions and fed to an action model."""
        rows = []
        for job in sch.list(("done",), limit=limit, kind="pipeline"):
            try:
                res, wd = result_of(job.id)
            except HTTPException:
                continue
            for nid, p in pose_outputs(res, wd / "outputs").items():
                rows.append({"id": job.id, "name": job.name, "node": nid, "tracker": p["tracker"],
                             "skeleton": (p["skeleton"] or {}).get("name", ""),
                             "sequences": [{k: s.get(k) for k in ("name", "frames", "fps")}
                                           for s in p["meta_data"].get("sequences") or []]})
        return rows

    @r.get("/jobs/{job_id}/tracking/actions")
    def action_runs(job_id: int, node: str | None = None) -> list[dict[str, Any]]:
        """The action recognition jobs that read this job's pose tracks, newest first. ``stale``: the poses have
        changed since (the pose job ran again), so track IDs may not match."""
        from cvlib.engine.predictor import file_sha256

        _, wd, nid, p = pose_output(job_id, node)
        poses = safe(wd, p["file"])
        rows = []
        for job in sch.list(kind="pipeline"):
            params = pose_input_of(job)
            if params is None:
                continue
            by_path = params.get("job") is None and params.get("path") and \
                Path(params["path"]).expanduser().resolve() == poses
            if not by_path and (params.get("job") != job_id or params.get("node") not in (None, nid)):
                continue
            row: dict[str, Any] = {"id": job.id, "name": job.name, "status": job.status,
                                   "sequence": params.get("sequence"), "outputs": []}
            for o in action_outputs(job):
                row["outputs"].append({k: o.get(k) for k in ("node", "file", "csv", "meta")})
                row["stale"] = (o.get("source") or {}).get("sha256") != file_sha256(poses)
            rows.append(row)
        return sorted(rows, key=lambda x: -x["id"])

    @r.get("/jobs/{job_id}/actions")
    def actions_of(job_id: int, sequence_: Annotated[str | None, Query(alias="sequence")] = None,
                   node: str | None = None, windows: bool = True) -> dict[str, Any]:
        """The action segments (and windows) of every track, as in ``actions.jsonl``, and the meta file."""
        from cvlib.pipeline.action_nodes import read_actions

        _, wd = result_of(job_id)
        outs = action_outputs(sch.get(job_id))
        out = next((o for o in outs if node in (None, o["node"])), None)
        if out is None:
            raise HTTPException(404, "this run wrote no actions")
        tracks_ = read_actions(safe(wd, out["file"]), sequence_)
        if not windows:
            for t in tracks_:
                t.pop("windows", None)
        return {"node": out["node"], "file": out["file"], "csv": out["csv"], "meta_file": out["meta"],
                "meta": json.loads(safe(wd, out["meta"]).read_text(encoding="utf-8")), "tracks": tracks_}

    @r.get("/jobs/{job_id}/tracking/tracks")
    def tracks(job_id: int, sequence_: Annotated[str, Query(alias="sequence")], node: str | None = None,
               start: int = 0, end: int | None = None) -> dict[str, Any]:
        res, wd = result_of(job_id)
        nid = tracker_node(res, node)
        rel = (res["nodes"].get(nid) or {}).get("files", {}).get(sequence_)
        if rel is None:
            raise HTTPException(404, f"no tracks of '{sequence_}' from '{nid}'")
        frames = []
        with safe(wd, rel).open(encoding="utf-8") as f:
            for line in f:
                row = json.loads(line)
                if row["f"] >= start and (end is None or row["f"] < end):
                    frames.append(row)
        return {"node": nid, "sequence": sequence_, "frames": frames,
                "columns": ["id", "x1", "y1", "x2", "y2", "score", "class", "state", "det"]}

    @r.get("/jobs/{job_id}/tracking/gt")
    def ground_truth(job_id: int, sequence_: Annotated[str, Query(alias="sequence")]) -> dict[str, Any]:
        from cvlib.tracking.mot import read_mot

        info = tracking(job_id)
        ev = info["evaluation"]
        gt_file = (ev or {}).get("ground_truth", {}).get(sequence_)
        if not gt_file:
            raise HTTPException(404, f"no ground truth for '{sequence_}'")
        try:
            seq = read_mot(gt_file)
        except (OSError, ValueError) as e:  # moved or edited since the run
            raise HTTPException(404, f"cannot read the ground truth '{gt_file}': {e}") from None
        return {"sequence": sequence_, "frames": {
            str(f): [[int(i), *[round(float(v), 1) for v in b], int(c), float(s)]
                     for i, b, c, s in zip(fb.ids, fb.boxes, fb.classes, fb.scores)]
            for f, fb in sorted(seq.data.items())},
            "columns": ["id", "x1", "y1", "x2", "y2", "class", "flag"]}

    @r.get("/jobs/{job_id}/tracking/errors")
    def errors(job_id: int, sequence_: Annotated[str, Query(alias="sequence")]) -> dict[str, Any]:
        res, wd = result_of(job_id)
        for nid in nodes_of(res, "output"):
            e = ((res["nodes"].get(nid) or {}).get("errors") or {}).get(sequence_)
            if e:
                return json.loads(safe(wd, e["file"]).read_text(encoding="utf-8"))
        raise HTTPException(404, f"no error analysis for '{sequence_}' (it needs ground truth)")

    @r.get("/jobs/{job_id}/tracking/frame")
    def frame(job_id: int, sequence_: Annotated[str, Query(alias="sequence")], f: Annotated[int, Query(ge=0)],
              max_side: Annotated[int, Query(ge=64, le=4096)] = 1280) -> Response:
        """A frame of the input video (the viewer draws boxes itself)."""
        import cv2

        from cvlib.annotate.video import READER
        from cvlib.imageio import imread

        res, _ = result_of(job_id)
        seq = sequence(res, sequence_)
        if seq.get("is_video"):
            img = READER.read(seq["path"], f)
        else:
            img = imread(seq["path"]) if f == 0 else None
        if img is None:
            raise HTTPException(404, f"no frame {f}")
        h, w = img.shape[:2]
        if max(h, w) > max_side:
            s = max_side / max(h, w)
            img = cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 88])
        return Response(buf.tobytes(), media_type="image/jpeg", headers={"Cache-Control": "max-age=3600"})

    @r.post("/jobs/{job_id}/tracking/to-annotation")
    def to_annotation(job_id: int, body: ToAnnotationIn) -> dict[str, Any]:
        """Tracks of one video as pending keyframe tracks of the video's item in a dataset (added if needed).
        Earlier pending tracker results are replaced; manual and accepted annotations are kept."""
        from cvlib.tracking.annotation import keyframe_tracks, merge_tracks, read_track_rows

        res, wd = result_of(job_id)
        seq = sequence(res, body.sequence)
        if not seq.get("is_video"):
            raise HTTPException(422, "only video results can become tracks")
        nid = tracker_node(res, body.node)
        rel = (res["nodes"].get(nid) or {}).get("files", {}).get(body.sequence)
        if rel is None:
            raise HTTPException(404, f"no tracks of '{body.sequence}' from '{nid}'")
        try:
            ds = store.get_dataset(body.dataset_id)
        except KeyError:
            raise HTTPException(404, f"no dataset {body.dataset_id}") from None
        if ds["project"].get("task") == "action":
            raise HTTPException(422, "an action project holds action segments, not boxes: label the tracks on "
                                     "this page")
        frames, points = read_track_rows(safe(wd, rel), ("t", "l") if body.include_lost else ("t",))
        names = (res["nodes"].get(nid) or {}).get("class_names") or []
        wanted = [names[c] if c < len(names) else f"class{c}" for c in sorted({p[3] for v in points.values()
                                                                              for p in v})]
        from cvlib.annotate.formats import _labels_by_name

        label_ids = _labels_by_name(store, body.dataset_id, wanted) if wanted else {}

        def label_of(c: int) -> int:
            return label_ids[names[c] if c < len(names) else f"class{c}"]

        src = str(Path(seq["path"]).resolve())
        item = store.find_item(body.dataset_id, src)
        if item is None:
            store.add_files(body.dataset_id, [src])
            item = store.find_item(body.dataset_id, src)
        if item is None:
            raise HTTPException(422, f"'{src}' cannot be added to the dataset")
        new = keyframe_tracks(frames, points, label_of, tol=body.tolerance,
                              attributes=lambda tid: {"tracker_id": tid, "tracker_job": job_id})
        merged, offset = merge_tracks(store.get_annotations(item["id"]), new)
        try:
            saved = store.save_annotations(item["id"], merged)
        except ValueError as e:
            raise HTTPException(422, str(e)) from None
        return {"item_id": item["id"], "dataset_id": body.dataset_id, "project_id": ds["project"]["id"],
                "tracks": len(points), "keyframes": len(new), "id_offset": offset,
                "annotations": len(saved["annotations"]), "time": time.time()}

    return r
