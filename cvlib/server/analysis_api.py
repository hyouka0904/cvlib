"""The analyses of :mod:`cvlib.analysis` over HTTP: queued ones as jobs, heat maps and figures at once."""

from __future__ import annotations

import base64
import json
from collections.abc import Callable
from pathlib import Path
from typing import Annotated, Any, Literal
from urllib.parse import quote

import numpy as np
from fastapi import APIRouter, File, Form, HTTPException, Response, UploadFile
from pydantic import BaseModel, ConfigDict, Field


class AnalysisModelIn(BaseModel):
    model_config = ConfigDict(extra="forbid")
    recipe: str = Field(description="config id or absolute path")
    weights: str
    set: list[str] = Field(default_factory=list)
    name: str = ""


class AnalysisIn(BaseModel):
    """What :class:`cvlib.analysis.jobs.Spec` holds; the models are finished jobs, or a recipe with its weights.
    ``explore`` (:class:`cvlib.analysis.explore.ExploreSpec`) and ``profile`` (``ProfileSpec``) have everything in
    ``options``; the first model gives ``explore`` its features."""

    model_config = ConfigDict(extra="forbid")
    analysis: Literal["robust", "features", "pictures", "explore", "profile"]
    jobs: list[int] = Field(default_factory=list, max_length=6)
    models: list[AnalysisModelIn] = Field(default_factory=list, max_length=6)
    options: dict[str, Any] = Field(default_factory=dict, description="limit, corruptions, strengths, seed, node, …")
    gpus: int | None = Field(None, ge=0, le=1)
    priority: int | None = None


class FigureIn(BaseModel):
    model_config = ConfigDict(extra="forbid")
    format: Literal["png", "svg", "pdf"] = "png"
    options: dict[str, Any] = Field(default_factory=dict, description="as cvlib.analysis.figure.Options")


def decode_image(f: UploadFile) -> np.ndarray:
    import cv2

    data = np.frombuffer(f.file.read(), np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None
    if image is None:
        raise HTTPException(422, "could not decode the image")
    return image


def analysis_router(sch: Any, infer: Any, recipe_path: Callable[[str], Path], job_out: Callable[[Any], dict[str, Any]]
                    ) -> APIRouter:
    api = APIRouter()

    def _get(job_id: int, kind: str | None = "analyze") -> Any:
        try:
            job = sch.get(job_id)
        except KeyError:
            raise HTTPException(404, f"no job {job_id}") from None
        if kind and job.kind != kind:
            raise HTTPException(404, f"job {job_id} is no analysis")
        return job

    @api.get("/analysis/options")
    def options() -> dict[str, Any]:
        from cvlib.analysis import corruptions
        from cvlib.analysis.jobs import MAX_MODELS
        from cvlib.analysis.pictures import MAX_SAMPLES

        return {"corruptions": [{"name": n, "group": corruptions.group(n)} for n in corruptions.available()],
                "strengths": list(corruptions.STRENGTHS), "max_models": MAX_MODELS, "max_samples": MAX_SAMPLES}

    @api.post("/analysis", status_code=201)
    def add_analysis(body: AnalysisIn) -> dict[str, Any]:
        from cvlib.analysis import jobs

        try:
            models = [jobs.model_in(jobs.model_of_job(_get(i, None))).model_dump() for i in body.jobs]
            models += [{**m.model_dump(), "recipe": str(recipe_path(m.recipe))} for m in body.models]
            data = {**body.options, "analysis": body.analysis}
            if body.analysis in jobs.KINDS:
                data["models"] = models
            else:
                if models and body.analysis == "explore":
                    data["model"] = models[0]
                if len(models) > (body.analysis == "explore"):
                    raise ValueError(f"{body.analysis} takes no {'more ' if body.analysis == 'explore' else ''}models")
                if isinstance(data.get("recipe"), str):
                    data["recipe"] = str(recipe_path(data["recipe"]))
            spec = jobs.parse(data)
            job = jobs.queue(sch, spec, body.gpus, body.priority)
        except ValueError as e:
            raise HTTPException(422, str(e)) from None
        return {**job_out(job), "warnings": getattr(job, "warnings", [])}

    @api.get("/analysis/{job_id}")
    def analysis(job_id: int) -> dict[str, Any]:
        """The description of an analysis and what it has found so far (``data`` is null before the first result)."""
        from cvlib.analysis.jobs import FILES, load

        job = _get(job_id)
        try:
            spec = load(job.recipe)
        except ValueError as e:
            raise HTTPException(404, str(e)) from None
        path, data = Path(job.work_dir) / FILES[spec.analysis], None
        if path.is_file():
            data = json.loads(path.read_text(encoding="utf-8"))
        return {"spec": spec.model_dump(exclude_defaults=True, exclude={"db"}), "data": data}

    @api.post("/analysis/{job_id}/figure")
    def figure(job_id: int, body: FigureIn) -> Response:
        """A comparison figure from the pictures of the job; remarks are in the header ``X-Cvlib-Notes`` (a JSON list,
        percent-encoded)."""
        from cvlib.analysis.figure import MEDIA, Options, render

        job = _get(job_id)
        try:
            data, notes = render(Path(job.work_dir), body.format, Options.from_dict(body.options))
        except (TypeError, ValueError) as e:
            raise HTTPException(422, str(e)) from None
        return Response(data, media_type=MEDIA[body.format], headers={
            "X-Cvlib-Notes": quote(json.dumps(notes)), "Cache-Control": "no-store",
            "Content-Disposition": f'attachment; filename="figure-{job_id}.{body.format}"'})

    def _pair(a: int, b: int) -> tuple[dict[str, Any], tuple[str, str]]:
        from cvlib.analysis import samples
        from cvlib.engine import scores

        jobs = [_get(i, None) for i in (a, b)]
        names = (jobs[0].name, jobs[1].name)
        if names[0] == names[1]:
            names = (f"#{a} {names[0]}", f"#{b} {names[1]}")
        try:
            return samples.compare(*(scores.load(j.work_dir) for j in jobs), names), names
        except ValueError as e:
            raise HTTPException(422, str(e)) from None

    @api.get("/compare/samples")
    def compare_samples(a: int, b: int, limit: int = 2000) -> dict[str, Any]:
        """Two evaluated jobs sample by sample, the largest change first."""
        d, names = _pair(a, b)
        return {**d, "names": names, "total": len(d["rows"]), "rows": d["rows"][:max(0, limit)]}

    @api.get("/compare/samples.csv")
    def compare_samples_csv(a: int, b: int) -> Response:
        from cvlib.analysis.samples import to_csv

        d, names = _pair(a, b)
        return Response(to_csv(d, names), media_type="text/csv", headers={
            "Content-Disposition": f'attachment; filename="samples-{a}-{b}.csv"'})

    # ------------------------------------------------------------------ heat maps
    def _explainer(recipe: str, weights: str | None, overrides: str | None, file: UploadFile,
                   second: UploadFile | None) -> Any:
        from cvlib.analysis.explain import explainer

        images = [decode_image(f) for f in (file, second) if f is not None]
        sets = [o.strip() for o in (overrides or "").splitlines() if o.strip()]
        return explainer(str(recipe_path(recipe)), weights or None, sets, images, service=infer)

    @api.post("/explain/parts")
    def explain_parts(file: Annotated[UploadFile, File()], recipe: Annotated[str, Form()],
                      weights: Annotated[str | None, Form()] = None, overrides: Annotated[str | None, Form()] = None,
                      second: Annotated[UploadFile | None, File()] = None) -> dict[str, Any]:
        """The parts of a model in the order they run, with the reason where a method does not work, and the classes
        that a heat map can be asked for."""
        try:
            e = _explainer(recipe, weights, overrides, file, second)
            return {"parts": e.nodes(), "classes": e.names or []}
        except (KeyError, FileNotFoundError, RuntimeError, ValueError) as err:
            raise HTTPException(422, str(err)) from None

    @api.post("/explain")
    def explain(file: Annotated[UploadFile, File()], recipe: Annotated[str, Form()],
                weights: Annotated[str | None, Form()] = None, overrides: Annotated[str | None, Form()] = None,
                second: Annotated[UploadFile | None, File()] = None, node: Annotated[str | None, Form()] = None,
                method: Annotated[str, Form()] = "gradcam", wanted: Annotated[int | None, Form()] = None
                ) -> dict[str, Any]:
        """A heat map: ``image`` as the model got it and ``heat`` of the same size, coloured, both PNG in base64."""
        import cv2

        try:
            h = _explainer(recipe, weights, overrides, file, second).heat(node or None, method, wanted)
        except (KeyError, FileNotFoundError, RuntimeError, ValueError) as err:
            raise HTTPException(422, str(err)) from None

        def png(a: np.ndarray) -> str:
            return base64.b64encode(cv2.imencode(".png", a)[1].tobytes()).decode("ascii")

        color = cv2.applyColorMap((h.heat * 255).round().astype(np.uint8), cv2.COLORMAP_INFERNO)
        return {"image": png(h.image), "heat": png(color), "width": h.image.shape[1], "height": h.image.shape[0],
                "node": h.node, "grid": h.grid, "method": h.method, "target": h.target, "notes": h.notes}

    return api
