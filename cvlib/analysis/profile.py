"""What a training spends its time and memory on: reading files, preparing samples, the model, its gradients, the
optimizer or the checkpoints.

``profile.json``: ``{"recipe", "device", "batch", "accumulate", "workers", "amp", "steps", "step_seconds",
"samples_per_second", "stages": [{"name", "seconds", "share"}], "bottleneck", "wait", "data": {"read", "prepare",
"samples", "slow": [{"name", "where", "seconds", "calls"}]}, "workers_needed", "first_batch", "checkpoint": {"seconds",
"bytes"}, "memory": {"parts": [{"name", "bytes"}], "peak", "total"}, "parts": [{"name", "type", "seconds",
"parameters", "kept"}], "notes"}``. Seconds of ``stages`` are per optimizer step, those of ``data`` per sample in one
process.

The training runs as it is, for some steps, with the recipe's batch, workers and precision; only the clock is added,
from outside, and taken away again. An ordinary training has none of it and is as fast as before. On a GPU the
clock waits for the GPU at the end of every stage, so a step takes slightly longer here than in the training.
"""

from __future__ import annotations

import contextlib
import copy
import cProfile
import itertools
import math
import pstats
import re
import tempfile
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any, Literal

import torch
from pydantic import BaseModel, ConfigDict, Field
from torch import nn

from cvlib.analysis import AnalysisError
from cvlib.engine.report import write_json_atomic

FILE = "profile.json"
WARM = 3  # steps before the clock counts
STAGES = ("read", "prepare", "to_device", "forward", "loss", "backward", "optimizer", "save", "other")
READING = re.compile(r"^(?:im)?(?:read|open|decode)(?:$|_|into|bytes)|^(?:load|loads|fromfile|imdecode|get_frames?)$"
                     r"|^load_(?:image|img|input|file|mask|audio|video|json)|_(?:read|decode)$")


class ProfileSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")
    analysis: Literal["profile"]
    recipe: str
    set: list[str] = Field(default_factory=list)
    steps: int = Field(20, ge=2, le=1000)
    name: str = ""

    def title(self) -> str:
        return self.name or f"{Path(self.recipe).stem}-profile"


def check(spec: ProfileSpec) -> list[str]:
    from cvlib.core.config import load_recipe
    from cvlib.kits import kit_class
    from cvlib.tasks import check_recipe_file, recipe_task

    if not Path(spec.recipe).is_file():
        raise AnalysisError(f"there is no recipe {spec.recipe}")
    errors, warnings = check_recipe_file(spec.recipe, spec.set, "train", None)
    if errors:
        raise AnalysisError("; ".join(errors))
    kit = recipe_task(load_recipe(spec.recipe, spec.set)).kit
    if kit and not kit_class(kit).trains:
        raise AnalysisError(f"{Path(spec.recipe).stem} is fitted in one go, without steps that could be measured")
    return warnings


class Clock:
    """Time by stage. A stage inside another one counts for itself only."""

    def __init__(self, device: torch.device) -> None:
        self.cuda = device.type == "cuda"
        self.device = device
        self.seconds: dict[str, float] = {}
        self.stack = ["other"]
        self.on = False
        self.t = 0.0

    def _tick(self) -> None:
        if self.cuda:
            torch.cuda.synchronize(self.device)
        now = time.perf_counter()
        if self.on:
            self.seconds[self.stack[-1]] = self.seconds.get(self.stack[-1], 0.0) + now - self.t
        self.t = now

    def start(self) -> None:
        self._tick()
        self.on = True

    def stop(self) -> None:
        self._tick()
        self.on = False

    def push(self, name: str) -> None:
        self._tick()
        self.stack.append(name)

    def pop(self, name: str) -> None:
        """Leaves ``name`` and what is still open inside it; nothing when it is not open."""
        if name in self.stack[1:]:
            self._tick()
            while self.stack.pop() != name:
                pass

    def around(self, fn: Callable[..., Any], name: str) -> Callable[..., Any]:
        def timed(*args: Any, **kwargs: Any) -> Any:
            self.push(name)
            try:
                return fn(*args, **kwargs)
            finally:
                self.pop(name)
        return timed


class _Batches:
    """The training loader for a number of batches, over as many epochs as that takes, with the wait for each."""

    def __init__(self, trainer: Any, clock: Clock, warm: int, count: int) -> None:
        self.trainer, self.clock, self.warm, self.count = trainer, clock, warm, count
        self.first = 0.0
        self.sampler = None

    def __iter__(self) -> Iterator[Any]:
        t0 = time.perf_counter()
        batches, taken = iter(self.trainer._train_loader()), 0
        while taken < self.warm + self.count:
            self.clock.pop("to_device")
            self.clock.push("wait")
            try:
                batch = next(batches)
            except StopIteration:
                if not taken:
                    raise AnalysisError("the training set gives no batch") from None
                batches = iter(self.trainer._train_loader())
                self.clock.pop("wait")
                continue
            self.clock.pop("wait")
            if not taken:
                self.first = time.perf_counter() - t0
            taken += 1
            self.clock.push("to_device")  # until the model starts
            yield batch
            if taken == self.warm:
                self.clock.start()
        self.clock.pop("to_device")
        self.clock.stop()


@contextlib.contextmanager
def watched(trainer: Any, clock: Clock) -> Iterator[None]:
    """The clock on every stage of ``trainer``; all of it is gone afterwards."""
    from cvlib.kits.own import OwnTrainer

    hooks: list[Any] = []
    attributes: list[tuple[Any, str]] = []
    backward = torch.autograd.backward

    def replace(where: Any, name: str, stage: str, begin: bool = False) -> None:
        fn = clock.around(getattr(where, name), stage)

        def called(*args: Any, **kwargs: Any) -> Any:
            if begin:
                clock.pop("to_device")
            return fn(*args, **kwargs)

        object.__setattr__(where, name, called)
        attributes.append((where, name))

    def stage(module: nn.Module, name: str, begin: bool = False) -> None:
        def before(m: nn.Module, args: Any) -> None:
            if begin:
                clock.pop("to_device")
            clock.push(name)

        hooks.append(module.register_forward_pre_hook(before))
        hooks.append(module.register_forward_hook(lambda m, i, o: clock.pop(name)))

    torch.autograd.backward = clock.around(backward, "backward")  # Tensor.backward calls it by this name
    try:
        if isinstance(trainer, OwnTrainer):
            replace(trainer.exp, "training_step", "forward", begin=True)
            for o in trainer.optims.values():
                hooks.append(o.register_step_pre_hook(lambda *a: clock.push("optimizer")))
                hooks.append(o.register_step_post_hook(lambda *a: clock.pop("optimizer")))
            replace(trainer, "_update_ema", "optimizer")
        else:
            stage(trainer.detector, "loss", begin=True)
            stage(trainer.detector.model, "forward")
            replace(trainer, "_optimizer_step", "optimizer")
        yield
    finally:
        torch.autograd.backward = backward
        for h in hooks:
            h.remove()
        for where, name in attributes:
            object.__delattr__(where, name) if name in vars(where) else None


# ---------------------------------------------------------------------------- the data by itself
def data_cost(trainer: Any, seconds: float = 8.0, most: int = 128) -> dict[str, Any]:
    """Reading and preparing one sample in this process."""
    from torch.utils.data import DataLoader, IterableDataset

    data = getattr(trainer, "train_data", None) or trainer.train_set
    data = data.dataset if isinstance(data, DataLoader) else data
    if data is None:
        return {"read": 0.0, "prepare": 0.0, "samples": 0, "slow": []}
    if isinstance(data, IterableDataset):
        source: Iterator[Any] = iter(data)
    else:
        n = len(data)
        order = torch.randperm(n, generator=torch.Generator().manual_seed(0)).tolist()
        source = (data[order[i % n]] for i in itertools.count())
    next(source, None)  # opens files that stay open
    spent, took, stats = 0.0, 0, {}
    for _ in range(3):
        again = _timed(source, seconds, most)
        if not again[1]:  # a stream that has ended
            break
        spent, took, stats = again
        # From Python 3.12 on, cProfile mixes in what other threads do, and then loses who called whom.
        if sum(v[3] for k, v in stats.items() if _name(k) == "next" and not v[4]) > 0.9 * spent:
            break
    if not took:
        return {"read": 0.0, "prepare": 0.0, "samples": 0, "slow": []}
    read = min(_reading(stats), spent)
    return {"read": read / took, "prepare": (spent - read) / took, "samples": took, "slow": _slow(stats, took)}


def _timed(source: Iterator[Any], seconds: float, most: int) -> tuple[float, int, dict[Any, Any]]:
    """Seconds spent on samples, their number, and the profile of it."""
    p, t0, took = cProfile.Profile(), time.perf_counter(), 0
    spent = 0.0
    while took < most and time.perf_counter() - t0 < seconds:
        t = time.perf_counter()
        p.enable()
        try:
            one = next(source, None)
        finally:
            p.disable()
        if one is None:
            break
        spent += time.perf_counter() - t
        took += 1
    return spent, took, pstats.Stats(p).stats if took else {}  # type: ignore[attr-defined]


def _name(key: tuple[str, int, str]) -> str:
    """The bare name of a function; built-in ones come as ``<built-in method cv2.imread>``."""
    n = key[2]
    if n.startswith("<"):
        n = n.strip("<>").removeprefix("built-in method ").removeprefix("method ")
        n = n.split("'")[1] if n.startswith("'") else n.split(" of ")[0]
    return n.rsplit(".", 1)[-1]


def _reading(stats: dict[Any, Any]) -> float:
    """Time in functions that read files, each counted from outside only."""
    is_read = {k: bool(READING.search(_name(k))) for k in stats}
    total = 0.0
    for k, (_, _, _, ct, callers) in stats.items():
        if is_read[k]:
            total += sum(c[3] for f, c in callers.items() if not is_read.get(f)) if callers else ct
    return total


def _slow(stats: dict[Any, Any], samples: int, count: int = 8) -> list[dict[str, Any]]:
    """Where the time goes itself, not in what is called; for a built-in function, also who calls it most."""
    rows = []
    for k, (_, n, tt, _, callers) in sorted(stats.items(), key=lambda e: -e[1][2])[:count]:
        where = f"{Path(k[0]).name}:{k[1]}" if k[1] else ""
        if not where and callers:
            f = max(callers, key=lambda c: callers[c][2])
            where = f"{Path(f[0]).name}:{f[1]} {f[2]}" if f[1] else ""
        if tt > 0 and _name(k) != "disable":  # the profiler itself
            rows.append({"name": _name(k), "where": where, "seconds": tt / samples, "calls": round(n / samples, 1)})
    return rows


# ---------------------------------------------------------------------------- memory, and the parts of the model
def _bytes(tensors: Any) -> int:
    seen: dict[int, int] = {}
    for t in tensors:
        if isinstance(t, torch.Tensor):
            s = t.untyped_storage()
            seen[s.data_ptr()] = s.nbytes()
    return sum(seen.values())


def parts_of(trainer: Any) -> dict[str, tuple[str, nn.Module]]:
    from cvlib.kits.own import OwnTrainer

    if isinstance(trainer, OwnTrainer):
        out: dict[str, tuple[str, nn.Module]] = {}
        for n, m in trainer.exp.named_children():
            inner = dict(m.named_children()) if isinstance(m, (nn.Sequential, nn.ModuleList, nn.ModuleDict)) else {}
            for k, c in (inner or {"": m}).items():
                out[f"{n}.{k}" if k else n] = (type(c).__name__, c)
        return out
    graph = trainer.detector.model
    types = {r.spec.id: r.spec.type for r in graph.graph.order} if hasattr(graph, "graph") else {}
    return {n: (types.get(n, type(m).__name__), m) for n, m in graph.nodes.items()}


def look_inside(trainer: Any, clock: Clock, looks: int = 2) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """``(parts, bytes)``: forward time, parameters and what each part keeps for the backward pass."""
    parts = parts_of(trainer)
    spent, kept = dict.fromkeys(parts, 0.0), dict.fromkeys(parts, 0)
    inside: list[tuple[str, float]] = []
    known = {t.untyped_storage().data_ptr() for t in (*trainer.detector.parameters(), *trainer.detector.buffers())}
    seen: set[int] = set()
    rest = [0]

    def now() -> float:
        if clock.cuda:
            torch.cuda.synchronize(clock.device)
        return time.perf_counter()

    def before(name: str) -> Any:
        return lambda m, i: inside.append((name, now()))

    def after(m: nn.Module, i: Any, o: Any) -> None:
        if inside:
            name, t = inside.pop()
            spent[name] += now() - t

    def pack(t: torch.Tensor) -> torch.Tensor:
        s = t.untyped_storage()
        if s.data_ptr() not in known and s.data_ptr() not in seen:
            seen.add(s.data_ptr())
            if inside:
                kept[inside[-1][0]] += s.nbytes()
            else:
                rest[0] += s.nbytes()
        return t

    hooks = [h for n, (_, m) in parts.items()
             for h in (m.register_forward_pre_hook(before(n)), m.register_forward_hook(after))]
    batches = _Batches(trainer, Clock(clock.device), 0, looks * trainer.accumulate)
    size = [0]

    def measured() -> Iterator[Any]:
        for b in batches:
            from cvlib.engine.preview import every_tensor

            size[0] = max(size[0], sum(t.numel() * t.element_size() for t in every_tensor(b)))
            seen.clear()
            for n in kept:
                kept[n] = 0
            rest[0] = 0
            yield b

    try:
        with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
            _run(trainer, _Loader(measured), looks)
    finally:
        for h in hooks:
            h.remove()
    calls = looks * trainer.accumulate
    rows = [{"name": n, "type": t, "seconds": spent[n] / calls, "kept": kept[n],
             "parameters": sum(p.numel() for p in m.parameters())} for n, (t, m) in parts.items()]
    return rows, {"batch": size[0], "kept": sum(kept.values()) + rest[0]}


class _Loader:
    def __init__(self, make: Callable[[], Iterator[Any]]) -> None:
        self.make = make

    def __iter__(self) -> Iterator[Any]:
        return self.make()


def _run(trainer: Any, loader: Any, steps: int) -> None:
    """The loop of the trainer itself."""
    from cvlib.kits.own import OwnTrainer

    if isinstance(trainer, OwnTrainer):
        trainer.steps_per_epoch, trainer.exp.run.steps = steps, trainer.step + steps
        trainer.lr_schedule = None  # its length is another one now
    trainer.max_steps = None
    trainer._run_epoch(loader)


def memory(trainer: Any, inside: dict[str, int], clock: Clock) -> dict[str, Any]:
    det = trainer.detector
    optims = list(getattr(trainer, "optims", {"": trainer.optimizer}).values())
    state = [v for o in optims for s in o.state.values() for v in s.values()]
    parts = {"parameters": _bytes([*det.parameters(), *det.buffers()]),
             "gradients": sum(p.numel() * p.element_size() for p in det.parameters() if p.requires_grad),
             "optimizer": _bytes(state),
             "average": _bytes(trainer.ema.ema.state_dict().values()) if trainer.ema else 0,
             "batch": inside["batch"], "activations": inside["kept"]}
    out: dict[str, Any] = {"parts": [{"name": k, "bytes": int(v)} for k, v in parts.items() if v],
                           "peak": None, "total": None}
    if clock.cuda:
        out["peak"] = torch.cuda.max_memory_allocated(clock.device)
        out["total"] = torch.cuda.get_device_properties(clock.device).total_memory
    return out


# ---------------------------------------------------------------------------- the whole
def run(spec: ProfileSpec, out: Path, device: str | None = None,
        progress: Callable[[float, str], None] | None = None) -> dict[str, Any]:
    from cvlib.core.config import load_recipe
    from cvlib.engine.trial import _Silent, trainer_class

    say = progress or (lambda f, t: None)
    recipe = copy.deepcopy(load_recipe(spec.recipe, spec.set))
    recipe.pop("pretrained", None)  # random weights take the same time
    recipe["train"] = {**(recipe.get("train") or {}), "tensorboard": False}
    with tempfile.TemporaryDirectory(prefix="cvlib-profile-", ignore_cleanup_errors=True) as tmp:
        trainer = trainer_class(recipe)(recipe, Path(tmp) / "run", device=device, logger=_Silent())
        trainer._print = lambda msg: None
        if not getattr(getattr(trainer, "kit", None), "trains", True):
            raise AnalysisError("this model is fitted in one go, without steps that could be measured")
        clock = Clock(trainer.device)
        epoch_steps = max(1, int(trainer.steps_per_epoch))
        workers = _workers(trainer)
        say(0.05, "measuring steps")
        if clock.cuda:
            torch.cuda.reset_peak_memory_stats(trainer.device)
        batches = _Batches(trainer, clock, WARM * trainer.accumulate, spec.steps * trainer.accumulate)
        with watched(trainer, clock):
            _run(trainer, batches, WARM + spec.steps)
            clock.stop()
        peak_known = clock.cuda and torch.cuda.max_memory_allocated(trainer.device)
        say(0.5, "reading samples in one process")
        data = data_cost(trainer)
        say(0.75, "writing a checkpoint")
        t0 = time.perf_counter()
        path = trainer.save_checkpoint("last.pt")
        save = {"seconds": time.perf_counter() - t0, "bytes": path.stat().st_size}
        say(0.85, "looking into the model")
        parts, inside = look_inside(trainer, clock)
        used = memory(trainer, inside, clock)
        if peak_known:
            used["peak"] = peak_known
    per = {k: v / spec.steps for k, v in clock.seconds.items()}
    wait = per.pop("wait", 0.0)
    cost = data["read"] + data["prepare"]
    share = data["read"] / cost if cost else 0.0
    per.update({"read": wait * share, "prepare": wait * (1 - share), "save": save["seconds"] / epoch_steps})
    whole = sum(per.values())
    stages = [{"name": k, "seconds": per.get(k, 0.0), "share": per.get(k, 0.0) / whole} for k in STAGES
              if k in per]
    work = whole - wait - per["save"]
    samples = trainer.device_batch * trainer.accumulate
    result = {
        "recipe": Path(spec.recipe).stem, "device": str(trainer.device), "batch": trainer.device_batch,
        "accumulate": trainer.accumulate, "workers": workers,
        "amp": str(trainer.amp_dtype or "fp32").removeprefix("torch."), "steps": spec.steps,
        "steps_per_epoch": epoch_steps, "step_seconds": whole,
        "samples_per_second": samples / whole, "stages": stages,
        "bottleneck": max(stages, key=lambda s: s["seconds"])["name"], "wait": wait, "data": data,
        "workers_needed": math.ceil(cost * samples / max(work, 1e-6) - 1e-9) if cost else 0,
        "first_batch": batches.first, "checkpoint": save, "memory": used, "parts": parts, "notes": _notes(trainer)}
    out.mkdir(parents=True, exist_ok=True)
    write_json_atomic(out / FILE, result)
    say(1.0, "done")
    return result


def _workers(trainer: Any) -> int:
    from torch.utils.data import DataLoader

    data = trainer.train_set
    return data.num_workers if isinstance(data, DataLoader) else trainer.num_workers


def _notes(trainer: Any) -> list[str]:
    out = ["the evaluation is not measured"]
    if trainer.device.type == "cpu":
        out.append("measured on the CPU: on a GPU the model takes a far smaller share, and the data a larger one")
    return out


ADVICE = {
    "read": "files are read too slowly: more data.num_workers, a local disk, or smaller files",
    "prepare": "samples are prepared too slowly: more data.num_workers, or a lighter augmentation",
    "to_device": "batches reach the device slowly: smaller inputs, or less work on whole batches",
    "forward": "the model itself takes the time: a smaller input or model, or train.amp",
    "loss": "the loss takes the time: look for loops over samples in it",
    "backward": "the gradients take the time: a smaller input or model, train.amp, or train.freeze_nodes",
    "optimizer": "the optimizer takes the time: fewer trained parameters, or train.accumulate",
    "save": "checkpoints take the time: an epoch is short compared with writing one, so count longer epochs",
    "other": "the time goes into none of the known stages: code of your own between them, or logging",
}


def size(n: float) -> str:
    for unit in ("B", "kB", "MB", "GB"):
        if n < 1000 or unit == "GB":
            return f"{n:.0f} {unit}" if n >= 100 or unit == "B" else f"{n:.1f} {unit}"
        n /= 1000
    return ""


def lines(d: dict[str, Any], show: int = 8) -> list[str]:
    def ms(s: float) -> str:
        return f"{s * 1000:9.2f} ms"

    out = [f"{d['recipe']} on {d['device']}, batch {d['batch']}"
           + (f" x {d['accumulate']}" if d["accumulate"] > 1 else "") + f", {d['workers']} workers, {d['amp']}: "
           f"{d['step_seconds'] * 1000:.1f} ms per step, {d['samples_per_second']:.1f} samples per second"]
    for s in d["stages"]:
        mark = "  <- " + ADVICE[s["name"]] if s["name"] == d["bottleneck"] else ""
        out.append(f"  {s['name']:<10} {ms(s['seconds'])}  {s['share']:5.1%}{mark}")
    c = d["data"]
    if c["samples"]:
        out.append(f"one sample in one process: {c['read'] * 1000:.2f} ms to read, {c['prepare'] * 1000:.2f} ms to "
                   f"prepare; workers needed so that the model never waits: about {d['workers_needed']}")
        out += [f"  {ms(s['seconds'])}  {s['name']}  {s['where']}" for s in c["slow"][:show]]
    out.append(f"checkpoint: {d['checkpoint']['seconds'] * 1000:.0f} ms, {size(d['checkpoint']['bytes'])}")
    m = d["memory"]
    out.append("memory: " + ", ".join(f"{p['name']} {size(p['bytes'])}" for p in m["parts"])
               + (f"; peak {size(m['peak'])} of {size(m['total'])}" if m["peak"] else ""))
    slow = sorted(d["parts"], key=lambda p: -p["seconds"])[:show]
    if slow:
        out.append("slowest parts of the model (forward, kept for the gradients):")
        out += [f"  {ms(p['seconds'])}  {size(p['kept']):>9}  {p['name']}  {p['type']}" for p in slow]
    return [*out, *(f"note: {n}" for n in d["notes"])]
