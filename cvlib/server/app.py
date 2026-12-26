"""FastAPI application: REST API under ``/api``, live updates on ``/api/ws``, the built web GUI on ``/``.

The scheduler runs in a background thread of the same process; jobs themselves are separate processes, so
restarting the server does not stop them (a new scheduler adopts them).
"""

from __future__ import annotations

import asyncio
import contextlib
import errno
import importlib
import json
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Annotated, Any, Literal

from fastapi import APIRouter, Depends, FastAPI, File, Form, HTTPException, Query, Request, UploadFile, WebSocket
from fastapi.concurrency import run_in_threadpool
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.requests import HTTPConnection
from starlette.websockets import WebSocketDisconnect

from cvlib import catalog
from cvlib.annotate import AnnotationStore
from cvlib.annotate.holdout import holdout_overrides
from cvlib.assist.sam import SamAssistant
from cvlib.custom.errors import CustomError
from cvlib.custom.helper import own_components
from cvlib.custom.sources import add_source, check_enabled, enabled, remove_source, set_enabled
from cvlib.home import cvlib_home, share_dir
from cvlib.scheduler import JOB_KINDS, Scheduler
from cvlib.scheduler.scheduler import ACTIVE, SchedulerConfig
from cvlib.scheduler.service import SchedulerLock
from cvlib.scheduler.service import status as service_status
from cvlib.server.analysis_api import analysis_router, decode_image
from cvlib.server.annotate_api import annotate_router
from cvlib.server.auth import TokenAuth
from cvlib.server.files import list_folder
from cvlib.server.inference import InferenceService
from cvlib.server.install_api import install_router
from cvlib.server.pipeline_api import pipeline_router
from cvlib.server.scenes_api import scenes_router
from cvlib.server.system import gpu_status, system_info
from cvlib.stream import LiveStream, StreamManager, source_kind

STATIC_DIR = Path(__file__).parent / "static"


@dataclass
class ServerConfig:
    db: str | None = None  # database file or SQLAlchemy URL; default $CVLIB_HOME/cvlib.db
    scheduler: SchedulerConfig = field(default_factory=SchedulerConfig)
    run_scheduler: bool = True
    scheduler_interval: float = 2.0
    ws_interval: float = 1.0
    results_dir: Path | None = None  # benchmark records; default <repo>/benchmarks/results
    infer_device: str | None = None
    static_dir: Path | None = None  # built web GUI; default cvlib/server/static
    own_modules: bool = True  # load and run the user's own modules (cvlib.custom)
    browse_files: bool = True  # list the folders of this machine, for choosing a file
    paper_file: Path | None = None  # published results; default <repo>/benchmarks/paper.yaml
    token: str | None = None  # key every request must show (cvlib.server.auth); None: no check, for embedding and tests
    sam_variant: str = "sam_vit_b"  # smart selection in the mask editor (cvlib.assist.sam)
    sam_weights: str | None = None  # its checkpoint file; default: the official ViT-B, fetched on first use
    annotate_dir: Path | None = None  # uploads, thumbnails, snapshots; default $CVLIB_HOME/annotate


# ---------------------------------------------------------------------------- auth hook
def current_user(request: Request) -> int:
    """Single user for now. Replace with real authentication when multi-user support lands."""
    return request.state.user_id




# ---------------------------------------------------------------------------- request bodies
class JobIn(BaseModel):
    model_config = ConfigDict(extra="forbid")
    recipe: str = Field(description="config id (builtin/recipes/x.yaml) or absolute path")
    kind: str = "train"
    name: str | None = None
    gpus: int | None = Field(None, ge=0)
    priority: int | None = None
    overrides: list[str] = Field(default_factory=list)
    extra_args: list[str] = Field(default_factory=list)


class BoardRunIn(BaseModel):
    model_config = ConfigDict(extra="forbid")
    recipes: list[str] = Field(min_length=1, max_length=200, description="recipe names of the table")
    kind: Literal["eval", "bench"] = "eval"
    limit: int | None = Field(None, ge=1, le=10**9, description="evaluate this many images only (a trial run)")
    gpus: int | None = Field(None, ge=0, le=1)
    half: bool = Field(False, description="bench: FP16 (GPU only)")


class ExternalIn(BaseModel):
    model_config = ConfigDict(extra="forbid")
    spec: dict[str, Any] | None = Field(None, description="the description of cvlib.external; paths are absolute")
    file: str | None = Field(None, max_length=2000, description="or a YAML file on the server's machine")
    limit: int | None = Field(None, ge=1, le=10**9, description="ONNX: a trial on this many images")
    gpus: int | None = Field(None, ge=0, le=1)


class SweepIn(JobIn):
    grid: dict[str, list[Any]]


class StudyIn(BaseModel):
    study: dict[str, Any]  # as in a study file: cvlib.study.StudySpec
    gpus: int | None = None
    priority: int | None = None
    try_first: bool = False


class GraphSaveIn(BaseModel):
    name: str
    yaml: str
    overwrite: bool = False


class RecipeDeriveIn(BaseModel):
    base: str
    graph: str
    name: str
    overwrite: bool = False


class StreamIn(BaseModel):
    model_config = ConfigDict(extra="forbid")
    source: str = Field(min_length=1, max_length=2000, description="camera number, rtsp:// or http:// address, or the "
                                                                   "path of a video file on the server")
    recipe: str
    weights: str | None = None
    conf: float = Field(0.3, ge=0, le=1)
    overrides: list[str] = Field(default_factory=list)
    loop: bool = Field(False, description="start a video file over when it ends")


class ExperimentRecipeIn(BaseModel):
    model_config = ConfigDict(extra="forbid")
    experiment: str = Field(min_length=1, max_length=300)
    name: str = Field(min_length=1, max_length=80)
    overwrite: bool = False
    scene: str | None = None  # of an experiment on scenes; default: the one added last


class TryIn(BaseModel):
    model_config = ConfigDict(extra="forbid")
    recipe: str
    overrides: list[str] = []


class PreviewIn(TryIn):
    count: int = Field(8, ge=1, le=64)


class ModuleIn(BaseModel):
    model_config = ConfigDict(extra="forbid")
    path: str = Field(min_length=1, max_length=2000, description="a .py file or a folder on the server's machine")
    name: str | None = Field(None, max_length=60)


def _own(action: Callable[[], Any]) -> Any:
    try:
        check_enabled()
    except CustomError as e:
        raise HTTPException(403, str(e)) from None
    try:
        return action()
    except CustomError as e:
        raise HTTPException(422, str(e)) from None


class GraphIn(BaseModel):
    model_config = ConfigDict(extra="forbid")
    yaml: str
    scale: str | None = None
    params: bool = False


async def whole_characters(connection: HTTPConnection) -> None:
    """Refuse JSON with half a character (``"\\ud800"``): it cannot be stored, used as a path or sent back."""
    if isinstance(connection, Request) and "json" in connection.headers.get("content-type", ""):
        body = await connection.body()
        if b"\\ud" in body.lower():
            try:
                json.dumps(json.loads(body), ensure_ascii=False).encode()
            except UnicodeEncodeError:
                raise HTTPException(422, "the text has an incomplete character") from None
            except ValueError:
                pass  # not JSON: the route says so


class SafeJSON(JSONResponse):
    """JSON in which a NaN or an infinity (a diverged model's output) is ``null``, not an error."""

    def render(self, content: Any) -> bytes:
        try:
            return super().render(content)
        except ValueError:
            return super().render(json.loads(json.dumps(content), parse_constant=lambda _: None))


def _job(job: Any) -> dict[str, Any]:
    d = job.to_dict()
    d["recipe_id"] = catalog.config_id(Path(job.recipe))
    return d


def _recipe_path(ref: str) -> Path:
    try:
        return catalog.resolve_config(ref)
    except KeyError as e:
        raise HTTPException(404, str(e)) from None


READY = ("/api/health", "/api/system", "/api/jobs")  # answered at once: they import nothing


def _load_modules() -> None:
    """Imports what requests need, before one is answered. Two threads that import a package and a module of it at the
    same time wait for each other; Python then hands one of them a half-loaded module, and the request fails. This
    takes a minute on a slow disk, and Python answers nothing while it loads a large library. So the first request
    outside ``READY`` starts it, when the window already has its page."""
    for name in ("engine", "kits", "kits.run", "engine.preview", "study_report", "fairness", "pipeline.nodes",
                 "external.jobs",
                 "engine.predictor", "custom.listing", "server.inference", "analysis.jobs", "analysis.explain",
                 "analysis.figure", "scene.evaluate", "scene.estimate", "scene.viewer"):
        importlib.import_module(f"cvlib.{name}")


def create_app(cfg: ServerConfig | None = None) -> FastAPI:
    cfg = cfg or ServerConfig()
    sch = Scheduler(cfg.db, cfg.scheduler)
    infer = InferenceService(cfg.infer_device)
    streams = StreamManager()
    assistant = SamAssistant(cfg.sam_variant, cfg.sam_weights, cfg.infer_device)
    results_dir = cfg.results_dir
    if results_dir is None:
        repo_results = share_dir() / "benchmarks" / "results"
        results_dir = repo_results if repo_results.is_dir() else None
    paper_file = cfg.paper_file or share_dir() / "benchmarks" / "paper.yaml"
    set_enabled(cfg.own_modules)
    stop = threading.Event()
    lock = SchedulerLock(cfg.db, "serve", {"gpus": sch.cfg.gpus, "reserved": sch.cfg.reserved_gpus,
                                           "max_cpu_jobs": sch.cfg.max_cpu_jobs})

    loaded, importing = threading.Event(), threading.Lock()
    loaded.set()  # until the server starts: an app that is only called loads what it needs itself
    loaders: list[threading.Thread] = []

    def load() -> None:
        try:
            with importing:
                _load_modules()
        finally:  # what cannot be imported is told by the request that needs it
            loaded.set()

    def loop() -> None:
        while not stop.is_set():
            try:
                if lock.acquire():  # else the background service runs the queue; taken over when it ends
                    with importing:  # starting a job imports something too
                        sch.tick()
            except Exception as e:  # keep scheduling even if one round fails
                print(f"scheduler tick failed: {e!r}")
            stop.wait(cfg.scheduler_interval)

    @contextlib.asynccontextmanager
    async def lifespan(app: FastAPI):
        loaded.clear()
        loaders.clear()
        thread = None
        if cfg.run_scheduler:
            thread = threading.Thread(target=loop, name="cvlib-scheduler", daemon=True)
            thread.start()
        yield
        stop.set()
        streams.close()
        if thread:
            thread.join(timeout=10)
        lock.release()

    app = FastAPI(title="cvlib", version=__import__("cvlib").__version__, lifespan=lifespan,
                  default_response_class=SafeJSON, dependencies=[Depends(whole_characters)])
    app.state.scheduler, app.state.inference, app.state.config, app.state.streams = sch, infer, cfg, streams

    @app.exception_handler(OverflowError)
    async def too_large(request: Request, exc: OverflowError) -> JSONResponse:
        # an id or a frame beyond 64 bits: SQLite cannot even look for it
        return JSONResponse({"detail": "a number in the request is too large"}, 422)

    @app.exception_handler(OSError)
    async def bad_path(request: Request, exc: OSError) -> Response:
        if exc.errno != errno.ENAMETOOLONG:
            raise exc
        return JSONResponse({"detail": "the path or file name is too long"}, 422)

    @app.exception_handler(StarletteHTTPException)
    async def refused(request: Request, exc: StarletteHTTPException) -> Response:
        if exc.status_code in (204, 304):
            return Response(status_code=exc.status_code, headers=exc.headers)
        return Response(json.dumps({"detail": exc.detail}), exc.status_code, exc.headers, "application/json")

    @app.exception_handler(RequestValidationError)
    async def invalid(request: Request, exc: RequestValidationError) -> Response:
        # the answer repeats the wrong input, which may hold NaN or half a character: neither can be sent as JSON
        detail = json.loads(json.dumps(jsonable_encoder(exc.errors())), parse_constant=str)
        return Response(json.dumps({"detail": detail}), 422, media_type="application/json")

    @app.middleware("http")
    async def auth(request: Request, call_next):
        if "\0" in request.scope["path"] or "%00" in request.url.query:  # no file, id or name holds one
            return JSONResponse({"detail": "the address holds a NUL character"}, 422)
        request.state.user_id = 1  # always-pass authentication hook
        if not loaded.is_set() and request.url.path.startswith("/api/") and request.url.path not in READY:
            if not loaders:
                loaders.append(threading.Thread(target=load, name="cvlib-imports", daemon=True))
                loaders[0].start()
            while not loaded.is_set():
                await asyncio.sleep(0.05)
        return await call_next(request)

    api = APIRouter(prefix="/api", dependencies=[Depends(current_user)])

    # ------------------------------------------------------------------ system / catalog
    @api.get("/health")
    def health() -> dict[str, Any]:
        return {"ok": True, "scheduler": cfg.run_scheduler}

    @api.get("/system")
    def system() -> dict[str, Any]:
        info = system_info(str(cvlib_home()))
        runs = {"kind": "serve"} if lock.held else service_status(cfg.db)
        info["scheduler"] = {"running": cfg.run_scheduler or runs is not None, "gpus": sch.cfg.gpus,
                             "reserved": sch.cfg.reserved_gpus, "max_cpu_jobs": sch.cfg.max_cpu_jobs,
                             "by": runs.get("kind") if runs else None}
        return info

    @api.get("/recipes")
    def recipes() -> list[dict[str, Any]]:
        weights = catalog.published_weights(paper_file)
        return [{**r, "weights": weights.get(r["id"])} for r in catalog.list_recipes()]

    @api.get("/recipes/{ref:path}", response_class=PlainTextResponse)
    def recipe_text(ref: str) -> str:
        return _recipe_path(ref).read_text(encoding="utf-8")

    @api.get("/graphs")
    def graphs() -> list[dict[str, Any]]:
        return catalog.list_graphs()

    @api.get("/graphs/{ref:path}")
    def graph(ref: str, scale: str | None = None, params: bool = False, raw: bool = False) -> Any:
        path = _recipe_path(ref)
        if raw:
            return PlainTextResponse(path.read_text(encoding="utf-8"))
        return catalog.graph_info(path, scale, params)

    @api.post("/graph/validate")
    def validate_graph(body: GraphIn) -> dict[str, Any]:
        import yaml

        try:
            data = yaml.safe_load(body.yaml)
        except yaml.YAMLError as e:
            return {"valid": False, "issues": [{"node": None, "message": f"YAML: {e}"}], "nodes": []}
        if not isinstance(data, dict):
            return {"valid": False, "issues": [{"node": None, "message": "expected a YAML mapping"}], "nodes": []}
        return catalog.graph_info(data, body.scale, body.params)

    @api.post("/graphs", status_code=201)
    def save_graph(body: GraphSaveIn) -> dict[str, Any]:
        """Save an edited graph under user/models (built-in graphs are never overwritten)."""
        import yaml
        from pydantic import ValidationError

        try:
            return catalog.save_graph(body.name, body.yaml, body.overwrite)
        except FileExistsError as e:
            raise HTTPException(409, str(e)) from None
        except (ValueError, ValidationError, yaml.YAMLError) as e:
            raise HTTPException(422, str(e)) from None

    @api.post("/recipes", status_code=201)
    def derive_recipe(body: RecipeDeriveIn) -> dict[str, Any]:
        """A copy of a recipe that trains another graph, saved under user/recipes."""
        try:
            return catalog.derive_recipe(body.base, body.graph, body.name, body.overwrite)
        except FileExistsError as e:
            raise HTTPException(409, str(e)) from None
        except KeyError as e:
            raise HTTPException(404, str(e).strip("'\"")) from None
        except ValueError as e:
            raise HTTPException(422, str(e)) from None

    @api.get("/components")
    def components() -> list[dict[str, Any]]:
        return catalog.components()

    # ------------------------------------------------------------------ own modules (cvlib.custom)
    @api.get("/modules")
    def own_modules() -> dict[str, Any]:
        """The user's files with their components and problems; files that changed are read again."""
        if not enabled():
            return {"enabled": False, "sources": []}
        return {"enabled": True, **_own(own_components)}

    @api.post("/modules", status_code=201)
    def add_module(body: ModuleIn) -> dict[str, Any]:
        """Use the classes of a Python file or folder of the server's machine. Listing them runs the file."""
        source = _own(lambda: add_source(body.path.strip(), body.name or None))
        return next(s for s in _own(own_components)["sources"] if s["name"] == source.name)

    @api.delete("/modules/{name}", status_code=204)
    def remove_module(name: str) -> None:
        _own(lambda: remove_source(name))

    @api.post("/modules/recipes", status_code=201)
    def experiment_recipe(body: ExperimentRecipeIn) -> dict[str, Any]:
        """A recipe that trains an own experiment, saved under user/recipes."""
        try:
            return _own(lambda: catalog.experiment_recipe(body.experiment, body.name, body.overwrite, body.scene))
        except FileExistsError as e:
            raise HTTPException(409, str(e)) from None
        except ValueError as e:
            raise HTTPException(422, str(e)) from None

    trying = threading.Lock()

    @api.post("/try")
    def try_recipe(body: TryIn) -> dict[str, Any]:
        """One batch through a training, on the CPU (:mod:`cvlib.engine.trial`)."""
        from cvlib.engine.trial import trial_apart

        path = _recipe_path(body.recipe)
        if not trying.acquire(timeout=60):
            raise HTTPException(409, "another training is being tried out; try again when it is done")
        try:
            return trial_apart(path, body.overrides)
        finally:
            trying.release()

    @api.post("/preview")
    def preview_recipe(body: PreviewIn) -> dict[str, Any]:
        """The first samples that a training would send into the model (:mod:`cvlib.engine.preview`): ``{"batch",
        "notes", "tiles": [{"image": PNG in base64 or null, "text"}]}``."""
        from cvlib.engine.preview import preview_apart

        path = _recipe_path(body.recipe)
        if not trying.acquire(timeout=60):
            raise HTTPException(409, "another training is being tried out; try again when it is done")
        try:
            return preview_apart(path, body.overrides, body.count)
        except ValueError as e:
            raise HTTPException(422, str(e)) from None
        finally:
            trying.release()

    # ------------------------------------------------------------------ choosing a file of this machine
    @api.get("/files")
    def files(path: str = "", kind: str = "any") -> dict[str, Any]:
        if not cfg.browse_files:
            raise HTTPException(403, "this server does not show its folders, because it answers everyone (--no-token)")
        try:
            return list_folder(path, kind)
        except ValueError as e:
            raise HTTPException(422, str(e)) from None

    @api.get("/tasks")
    def tasks() -> list[dict[str, Any]]:
        """The vision tasks: name, label, the metric that picks the best checkpoint and what prediction reads
        (``image``, ``pair``, ``video``, ``video_mask`` or ``poses``)."""
        return catalog.task_list()

    @api.get("/benchmarks")
    def benchmarks() -> list[dict[str, Any]]:
        return catalog.benchmark_records(results_dir)

    @api.get("/leaderboard")
    def leaderboard() -> list[dict[str, Any]]:
        done = [j for j in sch.list(("done",), limit=2000) if j.kind in ("eval", "bench")]
        return catalog.leaderboard(results_dir, paper_file, catalog.job_records(done[::-1]))

    # ------------------------------------------------------------------ comparison report (cvlib.fairness)
    def _comparison(jobs: str, papers: str, lang: str) -> dict[str, Any]:
        from cvlib.compare import Results
        from cvlib.fairness import report

        try:
            ids = [int(x) for x in jobs.split(",") if x.strip()]
        except ValueError:
            raise HTTPException(422, "jobs: numbers with commas between them") from None
        names = [x.strip() for x in papers.split(",") if x.strip()]
        if len(ids) + len(names) > 50 or any(not 0 < i < 2**63 for i in ids):
            raise HTTPException(422, "at most 50 existing jobs and published models")
        try:
            return report(Results(sch, paper_file, results_dir), ids, names, lang)
        except KeyError as e:
            raise HTTPException(404, str(e.args[0])) from None

    @api.get("/compare")
    def compare(jobs: str = "", papers: str = "", lang: Literal["en", "zh-TW"] = "en") -> dict[str, Any]:
        """Jobs and published models side by side, with everything that makes them hard to compare."""
        return _comparison(jobs, papers, lang)

    @api.get("/compare/export")
    def compare_export(jobs: str = "", papers: str = "", lang: Literal["en", "zh-TW"] = "en",
                       format: Literal["md", "csv"] = "md") -> Response:
        from cvlib.fairness import csv_text, markdown

        rep = _comparison(jobs, papers, lang)
        text = csv_text(rep).encode("utf-8-sig") if format == "csv" else markdown(rep).encode()
        return Response(text, media_type="text/csv" if format == "csv" else "text/markdown", headers={
            "Content-Disposition": f'attachment; filename="comparison.{format}"'})

    # ------------------------------------------------------------------ external models (cvlib.external)
    @api.get("/external")
    def external() -> list[dict[str, Any]]:
        """Results of models from outside cvlib."""
        return catalog.external_records(results_dir, sch.list(("done",), limit=2000, kind="external"))

    @api.get("/external/data")
    def external_data() -> list[dict[str, Any]]:
        """Evaluation data on this machine that a form can offer."""
        from cvlib.external.jobs import data_sets

        return data_sets(sch.Session)

    @api.get("/external/template", response_class=PlainTextResponse)
    def external_template(task: str, onnx: bool = False) -> str:
        from cvlib.external.spec import ExternalError, template

        try:
            return template(task, onnx)
        except ExternalError as e:
            raise HTTPException(422, str(e)) from None

    def _external(body: ExternalIn) -> Any:
        from cvlib.external import load_spec
        from cvlib.external.spec import parse_spec

        if (body.file is None) == (body.spec is None):
            raise HTTPException(422, "give either file or spec")
        try:
            return load_spec(body.file) if body.file else parse_spec(body.spec, Path.home())
        except ValueError as e:
            raise HTTPException(422, str(e)) from None

    @api.post("/external/check")
    def check_external(body: ExternalIn) -> dict[str, Any]:
        """Read the files and say what does not fit, without a score."""
        from cvlib.external.run import check

        try:
            return check(_external(body))
        except ValueError as e:
            raise HTTPException(422, str(e)) from None

    @api.post("/external", status_code=201)
    def add_external(body: ExternalIn) -> dict[str, Any]:
        """Queue the evaluation of predictions or of an ONNX file."""
        from cvlib.external.jobs import queue

        try:
            return _job(queue(sch, _external(body), body.limit, body.gpus))
        except ValueError as e:
            raise HTTPException(422, str(e)) from None

    @api.post("/leaderboard/run", status_code=201)
    def run_leaderboard(body: BoardRunIn) -> dict[str, Any]:
        """Queue the evaluation (or speed measurement) of several models of the table, each with its official
        weights. A model whose recipe cannot run here (missing data) is reported, the others are queued."""
        rows = {r["recipe"]: r for r in catalog.leaderboard(None, paper_file)}
        unknown = [r for r in body.recipes if r not in rows]
        if unknown:
            raise HTTPException(422, f"not in the table: {', '.join(unknown)}")
        jobs, errors = [], []
        for name in dict.fromkeys(body.recipes):
            row = rows[name]
            extra = ["--weights", row["weights"]]
            if body.kind == "eval":
                extra += [str(share_dir() / a) if a.startswith("configs/") else a for a in row["eval_args"]]
            if body.kind == "eval" and body.limit:
                extra += ["--limit", str(body.limit)]
            if body.kind == "bench" and body.half:
                extra += ["--half"]
            try:
                path = _recipe_path(row["recipe_id"])
                if body.kind == "eval" and (missing := catalog.missing_data(path)):
                    raise ValueError(f"no validation data at {missing}")
                label = "trial" if body.kind == "eval" and body.limit else body.kind
                jobs.append(_job(sch.add(path, kind=body.kind, name=f"{row['name']} {label}", gpus=body.gpus,
                                         extra_args=extra)))
            except (ValueError, HTTPException) as e:
                errors.append({"recipe": name, "error": str(getattr(e, "detail", e))})
        return {"jobs": jobs, "errors": errors}

    @api.get("/weights")
    def weights() -> list[dict[str, Any]]:
        return catalog.weights()

    # ------------------------------------------------------------------ jobs
    @api.get("/jobs")
    def jobs(status: Annotated[list[str] | None, Query()] = None, before: int | None = None,
             sweep: int | None = None, limit: Annotated[int, Query(ge=1, le=500)] = 50) -> dict[str, Any]:
        rows = sch.list(tuple(status) if status else None, limit=limit, before=before, sweep_id=sweep)
        latest = sch.latest([j.id for j in rows if j.status in ACTIVE + ("paused",)])
        out = []
        for j in rows:
            d = _job(j)
            d["latest"] = latest.get(j.id, {})
            out.append(d)
        return {"jobs": out, "next": rows[-1].id if len(rows) == limit else None}

    @api.post("/jobs", status_code=201)
    def add_job(body: JobIn) -> dict[str, Any]:
        if body.kind not in JOB_KINDS:
            raise HTTPException(422, f"kind must be one of {', '.join(JOB_KINDS)}")
        try:
            job = sch.add(_recipe_path(body.recipe), kind=body.kind, name=body.name, gpus=body.gpus,
                          priority=body.priority, overrides=body.overrides, extra_args=body.extra_args)
        except ValueError as e:
            raise HTTPException(422, str(e)) from None
        return {**_job(job), "warnings": getattr(job, "warnings", [])}

    @api.post("/sweeps", status_code=201)
    def add_sweep(body: SweepIn) -> dict[str, Any]:
        try:
            sweep, rows = sch.add_sweep(_recipe_path(body.recipe), body.grid, name=body.name, kind=body.kind,
                                        gpus=body.gpus, priority=body.priority, overrides=body.overrides,
                                        extra_args=body.extra_args)
        except ValueError as e:
            raise HTTPException(422, str(e)) from None
        return {"sweep": {"id": sweep.id, "name": sweep.name, "grid": sweep.grid}, "jobs": [_job(j) for j in rows],
                "warnings": sorted({w for j in rows for w in getattr(j, "warnings", [])})}

    # ------------------------------------------------------------------ studies (cvlib.study)
    @api.get("/studies")
    def studies(limit: Annotated[int, Query(ge=1, le=500)] = 100) -> list[dict[str, Any]]:
        return [{"id": s.id, "name": s.name, "recipe": Path(s.recipe).stem, "created_at": s.created_at,
                 "study": s.plan is not None, "jobs": n} for s, n in sch.sweeps(limit)]

    @api.get("/studies/parts")
    def study_parts(recipe: str, overrides: Annotated[list[str] | None, Query(alias="set")] = None) -> dict[str, Any]:
        """What a variant of a recipe can do without."""
        from cvlib.study import parts

        try:
            return parts(str(_recipe_path(recipe)), overrides)
        except (ValueError, KeyError, OSError) as e:
            raise HTTPException(422, str(e.args[0] if e.args else e)) from None

    @api.post("/studies/check")
    def check_study(body: StudyIn) -> dict[str, Any]:
        from cvlib.study import parse, plan, try_variants

        try:
            p = plan(parse(body.study))
            if body.try_first and not p.errors:
                try_variants(p)
        except ValueError as e:
            raise HTTPException(422, str(e)) from None
        out = p.to_dict()
        for v in out["variants"]:
            v.pop("graph")
        return out

    @api.post("/studies", status_code=201)
    def add_study(body: StudyIn) -> dict[str, Any]:
        from cvlib.study import parse, queue

        try:
            sweep, rows, _ = queue(sch, parse(body.study), body.gpus, body.priority, body.try_first)
        except ValueError as e:
            raise HTTPException(422, str(e)) from None
        return {"id": sweep.id, "jobs": len(rows)}

    def _study(study_id: int, lang: str) -> dict[str, Any]:
        from cvlib.compare import Results
        from cvlib.study_report import table

        try:
            return table(Results(sch, paper_file, results_dir), study_id, lang)
        except (KeyError, OverflowError):
            raise HTTPException(404, f"no study {study_id}") from None

    @api.get("/studies/{study_id}")
    def study(study_id: int, lang: Literal["en", "zh-TW"] = "en") -> dict[str, Any]:
        from cvlib.study_report import plain

        return plain(_study(study_id, lang))

    @api.get("/studies/{study_id}/export")
    def study_export(study_id: int, format: Literal["tex", "md", "csv"] = "tex", lang: Literal["en", "zh-TW"] = "en",
                     metrics: Annotated[list[str] | None, Query()] = None) -> Response:
        from cvlib.study_report import FORMATS

        try:
            text = FORMATS[format](_study(study_id, lang), metrics)
        except ValueError as e:
            raise HTTPException(422, str(e)) from None
        kind = {"tex": "application/x-tex", "md": "text/markdown", "csv": "text/csv"}[format]
        return Response(text.encode("utf-8-sig" if format == "csv" else "utf-8"), media_type=kind, headers={
            "Content-Disposition": f'attachment; filename="study-{study_id}.{format}"'})

    @api.post("/studies/{study_id}/cancel")
    def cancel_study(study_id: int) -> dict[str, int]:
        """Cancel what is not finished yet."""
        try:
            sch.sweep(study_id)
        except KeyError as e:
            raise HTTPException(404, str(e.args[0])) from None
        rows = sch.list(("queued", "running", "paused", "pausing"), limit=10_000, sweep_id=study_id)
        for j in rows:
            sch.cancel(j.id)
        return {"cancelled": len(rows)}

    def _get_job(job_id: int) -> Any:
        try:
            return sch.get(job_id)
        except KeyError:
            raise HTTPException(404, f"no job {job_id}") from None

    job_tasks: dict[int, str | None] = {}
    JOB_ARTIFACTS = ("result.json", "errors.json", "classification.json", "segmentation.json", "keypoints.json",
                     "report.json")

    def _job_task(j: Any) -> str | None:
        """The model task of a train / eval job (``detect``, ``instance_seg``, ``classify``, ``semantic_seg``), so the
        experiment page asks only for the reports that job writes; ``None`` when the recipe cannot be read."""
        if j.kind == "external":
            from cvlib.external import load_spec

            try:
                return load_spec(j.recipe, j.overrides).task
            except ValueError:
                return None
        if j.kind not in ("train", "eval", "bench", "predict", "export", "prelabel"):
            return None
        if j.id not in job_tasks:
            from cvlib.core.config import load_recipe
            from cvlib.tasks import recipe_task

            try:
                job_tasks[j.id] = recipe_task(load_recipe(j.recipe, list(j.overrides or []))).name
            except Exception:  # noqa: BLE001  (a moved or broken recipe: the page asks for everything)
                return None
        return job_tasks[j.id]

    @api.get("/jobs/{job_id}")
    def job(job_id: int) -> dict[str, Any]:
        j = _get_job(job_id)
        d = _job(j)
        d["command"] = sch.command(j)
        d["task"] = _job_task(j)
        # the reports this job has written, so the experiment page asks only for files that exist
        wd = Path(j.work_dir)
        d["artifacts"] = [n for n in JOB_ARTIFACTS if (wd / n).is_file()]
        if j.kind == "train":
            d["checkpoint"] = next((str(wd / n) for n in ("best.pt", "last.pt") if (wd / n).is_file()), None)
            d["has_test"] = holdout_overrides(j.overrides or []) is not None  # its snapshot has a test part
        return d

    @api.post("/jobs/{job_id}/test", status_code=201)
    def test_job(job_id: int) -> dict[str, Any]:
        """Queue the evaluation of a finished training on the test part of its snapshot."""
        from cvlib.annotate.holdout import queue_test

        job = _get_job(job_id)
        try:
            return _job(queue_test(sch, job))
        except ValueError as e:
            raise HTTPException(422, str(e)) from None

    @api.post("/jobs/{job_id}/{action}")
    def job_action(job_id: int, action: str) -> dict[str, Any]:
        if action not in ("cancel", "pause", "resume"):
            raise HTTPException(404, f"unknown action '{action}'")
        _get_job(job_id)
        try:
            return _job(getattr(sch, action)(job_id))
        except ValueError as e:
            raise HTTPException(409, str(e)) from None

    @api.get("/jobs/{job_id}/metrics")
    def job_metrics(job_id: int, name: str | None = None, after: int = 0,
                    limit: Annotated[int, Query(ge=1, le=200000)] = 20000) -> dict[str, Any]:
        _get_job(job_id)
        rows = sch.metrics(job_id, name, after_id=after, limit=limit)
        return {"names": sch.metric_names(job_id), "last": rows[-1].id if rows else after,
                "points": [{"step": m.step, "phase": m.phase, "name": m.name, "value": m.value, "time": m.time}
                           for m in rows]}

    @api.get("/jobs/{job_id}/log")
    def job_log(job_id: int, offset: int = -65536) -> dict[str, Any]:
        """Log text from byte ``offset`` (negative: from the end); returns the offset to continue from."""
        path = Path(_get_job(job_id).work_dir) / "job.log"
        if not path.exists():
            return {"text": "", "offset": 0}
        size = path.stat().st_size
        start = max(size + offset, 0) if offset < 0 else min(offset, size)
        with path.open("rb") as f:
            f.seek(start)
            data = f.read(4 << 20)
        return {"text": data.decode("utf-8", errors="replace"), "offset": start + len(data)}

    @api.get("/jobs/{job_id}/result")
    def job_result(job_id: int) -> Any:
        path = Path(_get_job(job_id).work_dir) / "result.json"
        if not path.exists():
            raise HTTPException(404, "no result yet")
        return json.loads(path.read_text(encoding="utf-8"))

    @api.get("/jobs/{job_id}/classification")
    def job_classification(job_id: int, include_predictions: bool = True) -> Any:
        """The classification report of a training or evaluation job (confusion matrix, per-class counts,
        every validation image's prediction)."""
        path = Path(_get_job(job_id).work_dir) / "classification.json"
        if not path.exists():
            raise HTTPException(404, "no classification report (not a classification job, or no evaluation yet)")
        report = json.loads(path.read_text(encoding="utf-8"))
        if not include_predictions:
            report.pop("predictions", None)
        return report

    @api.get("/jobs/{job_id}/classification/samples/{index}")
    def job_classification_sample(job_id: int, index: int) -> FileResponse:
        """The image of prediction ``index`` of the job's classification report (only files the report lists)."""
        path = Path(_get_job(job_id).work_dir) / "classification.json"
        if not path.exists():
            raise HTTPException(404, "no classification report")
        preds = json.loads(path.read_text(encoding="utf-8")).get("predictions") or []
        if not 0 <= index < len(preds) or not preds[index].get("file"):
            raise HTTPException(404, f"no sample {index}")
        img = Path(preds[index]["file"])
        if not img.is_file():
            raise HTTPException(404, f"image {img.name} is gone")
        return FileResponse(img)

    @api.get("/jobs/{job_id}/segmentation")
    def job_segmentation(job_id: int, include_samples: bool = True) -> Any:
        """The semantic segmentation report of a training or evaluation job (mIoU, per-class IoU, confusion,
        every validation image's scores)."""
        path = Path(_get_job(job_id).work_dir) / "segmentation.json"
        if not path.exists():
            raise HTTPException(404, "no segmentation report (not a semantic segmentation job, or no evaluation yet)")
        report = json.loads(path.read_text(encoding="utf-8"))
        if not include_samples:
            report.pop("samples", None)
        return report

    @api.get("/jobs/{job_id}/segmentation/samples/{index}/{kind}")
    def job_segmentation_sample(job_id: int, index: int, kind: str) -> Response:
        """Validation sample ``index`` as a PNG: image, gt, pred, error or overlay (see render_sample)."""
        import cv2

        from cvlib.engine.segment import render_sample

        wd = Path(_get_job(job_id).work_dir)
        path = wd / "segmentation.json"
        if not path.exists():
            raise HTTPException(404, "no segmentation report")
        try:
            img = render_sample(wd, json.loads(path.read_text(encoding="utf-8")), index, kind)
        except KeyError as e:
            raise HTTPException(404, str(e).strip("'\"")) from None
        except (ValueError, FileNotFoundError) as e:
            raise HTTPException(404 if isinstance(e, FileNotFoundError) else 422, str(e)) from None
        ok, png = cv2.imencode(".png", img)
        return Response(png.tobytes(), media_type="image/png")

    def _kpt_report(job_id: int) -> tuple[Path, dict[str, Any]]:
        wd = Path(_get_job(job_id).work_dir)
        path = wd / "keypoints.json"
        if not path.exists():
            raise HTTPException(404, "no keypoint report (not a keypoint job, or no evaluation yet)")
        return wd, json.loads(path.read_text(encoding="utf-8"))

    @api.get("/jobs/{job_id}/keypoints")
    def job_keypoints(job_id: int, include_samples: bool = True) -> Any:
        """The keypoint report of a training or evaluation job (PCK overall and per keypoint, the normaliser
        and thresholds, the box source, OKS AP when the skeleton has sigmas, every validation instance)."""
        _, report = _kpt_report(job_id)
        if not include_samples:
            report.pop("samples", None)
        return report

    @api.get("/jobs/{job_id}/keypoints/samples/{index}/image")
    def job_keypoint_image(job_id: int, index: int) -> FileResponse:
        """The original image of validation sample ``index`` (the viewer draws ground truth and predictions)."""
        _, report = _kpt_report(job_id)
        samples = report.get("samples") or []
        if not 0 <= index < len(samples):
            raise HTTPException(404, f"no sample {index}")
        f = Path(str(samples[index].get("file") or ""))
        if not f.is_file():
            raise HTTPException(404, f"image {f.name} is gone")
        return FileResponse(f)

    @api.get("/jobs/{job_id}/files/{name:path}")
    def job_file(job_id: int, name: str) -> FileResponse:
        return FileResponse(_job_path(job_id, name))

    def _job_path(job_id: int, name: str) -> Path:
        wd = Path(_get_job(job_id).work_dir).resolve()
        path = (wd / name).resolve()
        if not path.is_relative_to(wd) or not path.is_file():
            raise HTTPException(404, f"no file '{name}'")
        return path

    @api.get("/jobs/{job_id}/play/{name:path}")
    def play_file(job_id: int, name: str) -> StreamingResponse:
        """A video as Motion JPEG at its own speed, once, for browsers that lack its codec."""
        from cvlib.stream import play

        try:
            pictures = play(_job_path(job_id, name))
        except ValueError as e:
            raise HTTPException(422, str(e)) from None
        return StreamingResponse(pictures, media_type="multipart/x-mixed-replace; boundary=frame",
                                 headers={"Cache-Control": "no-store"})

    # ------------------------------------------------------------------ inference
    @api.post("/predict")
    def predict(file: Annotated[UploadFile, File()], recipe: Annotated[str, Form()],
                weights: Annotated[str | None, Form()] = None, conf: Annotated[float, Form()] = 0.3,
                boxes: Annotated[str | None, Form()] = None,
                second: Annotated[UploadFile | None, File()] = None,
                overrides: Annotated[str | None, Form()] = None) -> dict[str, Any]:
        """``boxes`` (keypoint models): JSON list of instance boxes ``[x, y, w, h]``. ``second``: the second image of
        a model that compares two (optical flow). ``overrides``: recipe overrides, one per line."""
        image, other = decode_image(file), decode_image(second) if second is not None else None
        try:
            box_list = json.loads(boxes) if boxes else None
            return infer.predict(image, _recipe_path(recipe), weights or None, conf, boxes=box_list, second=other,
                                 overrides=[o.strip() for o in (overrides or "").splitlines() if o.strip()])
        except (KeyError, FileNotFoundError, RuntimeError, ValueError) as e:
            raise HTTPException(422, str(e)) from None

    # ------------------------------------------------------------------ live pictures
    def get_stream(stream_id: str) -> LiveStream:
        try:
            return streams.get(stream_id)
        except KeyError:
            raise HTTPException(404, f"no stream {stream_id}") from None

    @api.get("/streams")
    def list_streams() -> list[dict[str, Any]]:
        return [s.status() for s in streams.list()]

    @api.post("/streams", status_code=201)
    def start_stream(body: StreamIn) -> dict[str, Any]:
        """Run a model on a camera, a network stream or a video file; watch it at ``/streams/{id}/video``."""
        path = _recipe_path(body.recipe)
        if source_kind(body.source) == "file" and not Path(body.source.strip()).is_file():
            raise HTTPException(422, f"no video file {body.source.strip()} on the server")
        info = {"recipe": body.recipe, "weights": body.weights or None, "conf": body.conf}
        try:
            return streams.start(lambda: LiveStream(
                body.source, lambda: infer.renderer(path, body.weights or None, body.conf, body.overrides), info,
                body.loop)).status()
        except ValueError as e:
            raise HTTPException(409, str(e)) from None

    @api.get("/streams/{stream_id}")
    def stream_status(stream_id: str) -> dict[str, Any]:
        """The status with the newest ``result``."""
        s = get_stream(stream_id)
        return {**s.status(), "result": s.result}

    @api.post("/streams/{stream_id}/stop")
    def stop_stream(stream_id: str) -> dict[str, Any]:
        s = get_stream(stream_id)
        s.stop()
        return s.status()

    @api.delete("/streams/{stream_id}", status_code=204)
    def remove_stream(stream_id: str) -> None:
        get_stream(stream_id)
        streams.remove(stream_id)

    @api.get("/streams/{stream_id}/video")
    async def stream_video(stream_id: str) -> StreamingResponse:
        """The annotated pictures as Motion JPEG, which an ``<img>`` shows. A viewer that is slow misses pictures."""
        s = get_stream(stream_id)

        async def pictures():
            sent, idle = 0, 0.0
            while True:
                active, jpeg = s.active, s.jpeg  # in this order: the last picture comes before the end
                if jpeg and (jpeg[0] != sent or idle > 5):  # sent again now and then, to notice a viewer who left
                    sent, idle = jpeg[0], 0.0
                    yield (b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: " + str(len(jpeg[1])).encode()
                           + b"\r\n\r\n" + jpeg[1] + b"\r\n")
                elif not active:
                    yield b"--frame--\r\n"
                    return
                else:
                    await asyncio.sleep(0.01)
                    idle += 0.01

        return StreamingResponse(pictures(), media_type="multipart/x-mixed-replace; boundary=frame",
                                 headers={"Cache-Control": "no-store"})

    @api.get("/streams/{stream_id}/picture")
    def stream_picture(stream_id: str) -> Response:
        """The newest annotated picture."""
        jpeg = get_stream(stream_id).jpeg
        if jpeg is None:
            raise HTTPException(404, "the stream has no picture yet")
        return Response(jpeg[1], media_type="image/jpeg", headers={"Cache-Control": "no-store"})

    @api.post("/uploads", status_code=201)
    def upload(file: Annotated[UploadFile, File()]) -> dict[str, Any]:
        """Store a file (e.g. a video for a predict job) under $CVLIB_HOME/uploads and return its path."""
        import re
        import shutil
        import uuid

        name = re.sub(r"[^A-Za-z0-9_.-]+", "_", Path(file.filename or "upload").name)[-80:] or "upload"
        dest = cvlib_home() / "uploads" / f"{uuid.uuid4().hex[:12]}-{name}"
        dest.parent.mkdir(parents=True, exist_ok=True)
        with dest.open("wb") as f:
            shutil.copyfileobj(file.file, f, 1 << 20)
        return {"path": str(dest), "size": dest.stat().st_size, "name": name}

    store = AnnotationStore(sch.Session, cfg.annotate_dir)
    app.state.annotations = store
    api.include_router(annotate_router(store, sch, _recipe_path, _job, assistant))
    api.include_router(analysis_router(sch, infer, _recipe_path, _job))
    api.include_router(scenes_router(sch, _job, _job_path))
    api.include_router(pipeline_router(sch, _job, store))
    api.include_router(install_router())
    app.include_router(api)

    # ------------------------------------------------------------------ live updates
    @app.websocket("/api/ws")
    async def ws(socket: WebSocket) -> None:
        """Pushes ``jobs`` (changed rows), ``metrics`` (new points of watched jobs) and ``gpus`` messages.

        The client sends ``{"watch": {job id: last metric id it has}}`` to receive new points of those jobs.
        """
        await socket.accept()
        seen: dict[int, tuple] = {}
        watch: dict[int, int] = {}  # job id -> last metric id sent
        since = time.time()

        async def receive() -> None:
            while True:
                raw = await socket.receive()
                if raw["type"] == "websocket.disconnect":
                    return
                try:
                    msg = json.loads(raw.get("text") or "")
                except ValueError:  # not JSON (or a binary frame): ignored, the updates go on
                    continue
                req = msg.get("watch") if isinstance(msg, dict) else None
                try:
                    if isinstance(req, list):  # [ids], all from metric id `after`
                        req = {i: msg.get("after", 0) for i in req}
                    wanted = {int(k): int(v or 0) for k, v in list(req.items())[:20]} \
                        if isinstance(req, dict) else None  # {job id: last metric id the client has}
                except (TypeError, ValueError):  # a malformed request must not end the live updates
                    continue
                if wanted is not None:
                    for i in list(watch):
                        if i not in wanted:
                            watch.pop(i)
                    for i, after in wanted.items():
                        watch[i] = max(watch.get(i, 0), after)

        def snapshot() -> list[dict[str, Any]]:
            from sqlalchemy import or_, select

            from cvlib.scheduler.db import Job

            out = []
            with sch.Session() as s:
                q = select(Job).where(or_(Job.status.in_(ACTIVE + ("queued", "paused")), Job.finished_at > since,
                                          Job.created_at > since, Job.id.in_(list(seen))))
                for j in s.scalars(q):
                    key = (j.status, j.pid, tuple(j.gpu_ids or []), j.exit_code, j.restarts, j.metrics_offset)
                    if seen.get(j.id) != key:
                        seen[j.id] = key
                        d = _job(j)
                        d["latest"] = sch.latest([j.id]).get(j.id, {}) if j.status in ACTIVE else {}
                        out.append(d)
            return out

        def new_metrics() -> list[dict[str, Any]]:
            msgs = []
            for jid, after in list(watch.items()):
                rows = sch.metrics(jid, after_id=after, limit=5000)
                if rows:
                    watch[jid] = rows[-1].id
                    msgs.append({"type": "metrics", "job_id": jid, "last": rows[-1].id,
                                 "points": [{"step": m.step, "phase": m.phase, "name": m.name, "value": m.value}
                                            for m in rows]})
            return msgs

        reader = asyncio.create_task(receive())
        try:
            tick = 0
            while not reader.done():
                changed = await run_in_threadpool(snapshot)
                if changed:
                    await socket.send_json({"type": "jobs", "jobs": changed})
                for msg in await run_in_threadpool(new_metrics):
                    await socket.send_json(msg)
                if tick % 5 == 0:
                    await socket.send_json({"type": "gpus", "gpus": await run_in_threadpool(gpu_status)})
                tick += 1
                await asyncio.sleep(cfg.ws_interval)
        except (WebSocketDisconnect, RuntimeError):
            pass
        finally:
            reader.cancel()

    # ------------------------------------------------------------------ web GUI
    static = cfg.static_dir or STATIC_DIR
    if cfg.token:
        app.add_middleware(TokenAuth, token=cfg.token)
    if (static / "index.html").is_file():
        index = static / "index.html"

        class SPA(StaticFiles):
            async def get_response(self, path: str, scope):  # unknown paths -> index.html (client routing)
                try:
                    return await super().get_response(path, scope)
                except StarletteHTTPException as e:
                    # StaticFiles hands over an os.path-normalised path: "api\\x" on Windows
                    top = path.replace("\\", "/").split("/", 1)[0]
                    if e.status_code != 404 or top == "api":
                        raise  # an unknown API path is a 404, not the GUI
                return FileResponse(index)

        app.mount("/", SPA(directory=static, html=True), name="web")
    else:
        @app.get("/", response_class=PlainTextResponse)
        def no_gui() -> str:
            return ("cvlib server is running. The web GUI is not built into this installation; "
                    "build it with `npm run build` in web/, or use the API at /docs.")

    return app
