"""Experiment scheduler: queue edits, GPU allocation, process lifecycle, recovery, metrics and the CLI."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

from cvlib.cli.main import main as cli_main
from cvlib.scheduler import Scheduler, expand_grid
from cvlib.scheduler.proc import EXIT_NAME, LOCK_NAME, FileLock, is_locked
from cvlib.scheduler.scheduler import SchedulerConfig
from cvlib.scheduler.worker import main as worker_main

ROOT = Path(__file__).resolve().parents[1]
RECIPE = ROOT / "configs" / "recipes" / "yolox_synthetic_smoke.yaml"


class FakeProc:
    _next_pid = 100000

    def __init__(self) -> None:
        FakeProc._next_pid += 1
        self.pid = FakeProc._next_pid
        self.code: int | None = None

    def poll(self) -> int | None:
        return self.code


class FakeLauncher:
    def __init__(self) -> None:
        self.started: list[tuple[list[str], Path, dict[str, str], FakeProc]] = []

    def __call__(self, cmd, wd, env):
        p = FakeProc()
        self.started.append((cmd, wd, env, p))
        return p


def make(tmp_path: Path, gpus=(), launcher=None, **cfg) -> Scheduler:
    config = SchedulerConfig(gpus=list(gpus), runs_dir=tmp_path / "runs", **cfg)
    return Scheduler(tmp_path / "q.db", config, launcher=launcher)


def wait_for(sch: Scheduler, job_id: int, statuses: tuple[str, ...], timeout: float = 60.0) -> str:
    end = time.time() + timeout
    while time.time() < end:
        sch.tick()
        status = sch.get(job_id).status
        if status in statuses:
            return status
        time.sleep(0.1)
    raise AssertionError(f"job {job_id} stuck in {sch.get(job_id).status}")


def script_launcher(script: str):
    """Run the real worker, but with a small Python script in place of the cvlib command."""
    def launch(cmd, wd, env):
        sep = cmd.index("--")
        return Scheduler._default_launch(cmd[: sep + 1] + [sys.executable, "-c", script], wd, env)
    return launch


# ---------------------------------------------------------------------------- pure logic
def test_expand_grid():
    assert expand_grid({"optim.lr": [0.01, 0.02], "train.batch": [8]}) == [
        ["optim.lr=0.01", "train.batch=8"], ["optim.lr=0.02", "train.batch=8"]]
    assert len(expand_grid({"a": [1, 2], "b": [3, 4, 5]})) == 6


def test_add_defaults_and_validation(tmp_path):
    sch = make(tmp_path)
    job = sch.add(RECIPE)
    assert (job.kind, job.gpus, job.priority, job.status) == ("train", 0, 0, "queued")
    assert job.work_dir == str(tmp_path / "runs" / f"{job.id:05d}-yolox_synthetic_smoke-train")
    assert sch.add(RECIPE, kind="eval").priority == 10
    assert make(tmp_path / "g", gpus=[0]).add(RECIPE).gpus == 1
    with pytest.raises(ValueError, match="unknown job kind"):
        sch.add(RECIPE, kind="dance")
    assert [j.id for j in sch.list()] == [2, 1]
    assert sch.get(1).to_dict()["recipe"] == str(RECIPE)
    with pytest.raises(KeyError):
        sch.get(99)


def test_sweep(tmp_path):
    sch = make(tmp_path)
    sweep, jobs = sch.add_sweep(RECIPE, {"optim.lr": [0.01, 0.02], "train.batch": [4, 8]},
                                overrides=["schedule.epochs=1"])
    assert len(jobs) == 4 and all(j.sweep_id == sweep.id for j in jobs)
    assert jobs[1].overrides == ["schedule.epochs=1", "optim.lr=0.01", "train.batch=8"]
    assert jobs[1].name.endswith("-001-lr=0.01,batch=8")
    with pytest.raises(ValueError):
        sch.add_sweep(RECIPE, {})


@pytest.fixture
def linux(monkeypatch):
    """Multi-GPU jobs are refused on Windows; pretend to be Linux where a test only builds commands."""
    monkeypatch.setattr(sys, "platform", "linux")


def test_multi_gpu_refused_on_windows(tmp_path, monkeypatch):
    sch = make(tmp_path, gpus=[0, 1])
    monkeypatch.setattr(sys, "platform", "win32")
    with pytest.raises(ValueError, match="Linux only"):
        sch.add(RECIPE, gpus=2)
    assert sch.add(RECIPE, gpus=1).gpus == 1


def test_command_construction(tmp_path, linux):
    sch = make(tmp_path, gpus=[0, 1])
    job = sch.add(RECIPE, overrides=["train.batch=8"], extra_args=["--foo"])
    cmd = sch.command(job)
    assert cmd[1:3] == ["-m", "cvlib"] and cmd[3:5] == ["train", str(RECIPE)]
    assert cmd[-3:] == ["--foo", "--set", "train.batch=8"]  # overrides always last
    assert "--resume" not in cmd and "--device" not in cmd

    wd = Path(job.work_dir)
    wd.mkdir(parents=True)
    (wd / "last.pt").write_bytes(b"x")
    job.resume = True
    assert sch.command(job)[-5:-3] == ["--resume", str(wd / "last.pt")]

    ddp = sch.add(RECIPE, gpus=2)
    assert sch.command(ddp)[1:5] == ["-m", "torch.distributed.run", "--standalone", "--nproc_per_node=2"]

    ev = sch.add(RECIPE, kind="eval", gpus=0, extra_args=["--weights", "w.pt"])
    c = sch.command(ev)
    assert c[c.index("--save") + 1] == str(Path(ev.work_dir) / "result.json")
    assert c[-4:] == ["--device", "cpu", "--weights", "w.pt"]
    ex = sch.add(RECIPE, kind="export", gpus=0)
    assert {"--output", "--check", "--save"} <= set(sch.command(ex)) and "--device" not in sch.command(ex)


def test_priority_backfill_and_gpu_assignment(tmp_path, linux):
    launcher = FakeLauncher()
    sch = make(tmp_path, gpus=[0, 1, 2], reserved_gpus=[2], launcher=launcher)
    big = sch.add(RECIPE, gpus=2, name="big")            # train, priority 0
    small = sch.add(RECIPE, gpus=1, name="small")        # train, priority 0
    urgent = sch.add(RECIPE, gpus=1, kind="bench", name="urgent")  # priority 10
    too_big = sch.add(RECIPE, gpus=3, name="too-big")
    sch.tick()
    # urgent goes first (GPU 0); big cannot fit in the one GPU left, small is backfilled onto GPU 1
    assert sch.get(urgent.id).gpu_ids == [0] and sch.get(urgent.id).status == "running"
    assert sch.get(small.id).gpu_ids == [1]
    assert sch.get(big.id).status == "queued"
    assert sch.get(too_big.id).status == "failed" and "offers 2" in sch.get(too_big.id).error
    env = {Path(wd).name: e for _, wd, e, _ in launcher.started}
    assert env[Path(sch.get(urgent.id).work_dir).name]["CUDA_VISIBLE_DEVICES"] == "0"
    assert env[Path(sch.get(urgent.id).work_dir).name]["CVLIB_JOB_ID"] == str(urgent.id)
    cmd, wd, _, _ = launcher.started[0]
    assert cmd[1:3] == ["-m", "cvlib.scheduler.worker"] and json.loads((wd / "job.json").read_text())["id"] == urgent.id

    for _, _, _, p in launcher.started:
        p.code = 0
    sch.tick()  # both finish, big starts on GPUs 0 and 1
    assert sch.get(urgent.id).status == "done" and sch.get(small.id).status == "done"
    assert sch.get(big.id).status == "running" and sch.get(big.id).gpu_ids == [0, 1]
    launcher.started[-1][3].code = 3
    sch.tick()
    failed = sch.get(big.id)
    assert failed.status == "failed" and failed.exit_code == 3 and failed.gpu_ids == []


def test_cpu_job_limit(tmp_path):
    launcher = FakeLauncher()
    sch = make(tmp_path, launcher=launcher, max_cpu_jobs=1)
    a, b = sch.add(RECIPE), sch.add(RECIPE)
    sch.tick()
    assert (sch.get(a.id).status, sch.get(b.id).status) == ("running", "queued")
    launcher.started[0][3].code = 0
    sch.tick()
    assert (sch.get(a.id).status, sch.get(b.id).status) == ("done", "running")


def test_launch_error_fails_job(tmp_path):
    def broken(cmd, wd, env):
        raise OSError("no python")
    sch = make(tmp_path, launcher=broken)
    job = sch.add(RECIPE)
    sch.tick()
    assert sch.get(job.id).status == "failed" and "no python" in sch.get(job.id).error


def test_queue_edits_without_process(tmp_path):
    sch = make(tmp_path, launcher=FakeLauncher())
    job = sch.add(RECIPE)
    assert sch.pause(job.id).status == "paused"
    assert sch.resume(job.id).status == "queued" and sch.get(job.id).resume
    assert sch.cancel(job.id).status == "cancelled"
    with pytest.raises(ValueError, match="already finished"):
        sch.pause(job.id)
    with pytest.raises(ValueError, match="only paused"):
        sch.resume(sch.add(RECIPE).id)
    assert sch.resume(job.id).status == "queued"


def test_recovery_after_scheduler_restart(tmp_path):
    """A new scheduler instance adopts jobs via the lock and the exit file, and resumes vanished ones."""
    launcher = FakeLauncher()
    sch = make(tmp_path, launcher=launcher, max_cpu_jobs=3, max_restarts=1)
    done, vanished, alive = sch.add(RECIPE), sch.add(RECIPE), sch.add(RECIPE)
    sch.tick()
    assert all(sch.get(j.id).status == "running" for j in (done, vanished, alive))

    Path(sch.get(done.id).work_dir, EXIT_NAME).write_text("0")
    lock = FileLock(Path(sch.get(alive.id).work_dir) / LOCK_NAME)
    assert lock.acquire()
    try:
        sch2 = make(tmp_path, launcher=launcher, max_cpu_jobs=3, max_restarts=1)  # no in-memory processes
        sch2.tick()
        assert sch2.get(done.id).status == "done"
        assert sch2.get(alive.id).status == "running"
        v = sch2.get(vanished.id)  # requeued with resume, then started again in the same tick
        assert v.status == "running" and v.restarts == 1 and v.resume

        sch3 = make(tmp_path, launcher=launcher, max_cpu_jobs=3, max_restarts=1)
        sch3.tick()
        v = sch3.get(vanished.id)
        assert v.status == "failed" and "interrupted 2 times" in v.error
    finally:
        lock.release()


def test_metric_ingestion_reads_complete_lines_once(tmp_path):
    launcher = FakeLauncher()
    sch = make(tmp_path, launcher=launcher)
    job = sch.add(RECIPE)
    sch.tick()
    path = Path(sch.get(job.id).work_dir) / "metrics.jsonl"
    with path.open("w") as f:
        f.write(json.dumps({"time": 1.0, "step": 1, "phase": "train", "loss": 2.0, "lr": 0.1, "flag": True}) + "\n")
        f.write("not json\n")
        f.write('{"step": 2, "loss": 1.5')  # partial line: wait for the rest
    sch.tick()
    assert [(m.name, m.value) for m in sch.metrics(job.id)] == [("loss", 2.0), ("lr", 0.1)]
    with path.open("a") as f:
        f.write(', "phase": "train"}\n' + json.dumps({"step": 2, "phase": "val", "AP": 0.3}) + "\n")
    launcher.started[0][3].code = 0
    sch.tick()
    sch.ingest_all()  # finished jobs: nothing new, nothing duplicated
    assert [(m.step, m.phase, m.name) for m in sch.metrics(job.id, "loss")] == [(1, "train", "loss"),
                                                                               (2, "train", "loss")]
    assert sch.metrics(job.id, "AP")[0].phase == "val" and len(sch.metrics(job.id)) == 4


# ---------------------------------------------------------------------------- real processes
def test_file_lock_and_worker(tmp_path):
    lock = FileLock(tmp_path / LOCK_NAME)
    assert not is_locked(tmp_path)
    assert lock.acquire()
    assert is_locked(tmp_path)
    assert worker_main([str(tmp_path), "--", sys.executable, "-c", "pass"]) == 75  # lock held: refuse
    lock.release()
    assert worker_main([str(tmp_path), "--", sys.executable, "-c", "raise SystemExit(4)"]) == 4
    assert (tmp_path / EXIT_NAME).read_text() == "4"
    assert worker_main(["x"]) == 2


def test_lock_released_when_holder_is_killed(tmp_path):
    code = ("import sys, time; from pathlib import Path; from cvlib.scheduler.proc import FileLock;"
            f"lk = FileLock(Path({str(tmp_path / LOCK_NAME)!r})); lk.acquire();"
            "print('ok', flush=True); time.sleep(60)")
    p = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE, text=True)
    try:
        assert p.stdout.readline().strip() == "ok"
        assert is_locked(tmp_path)
        p.kill()
        p.wait()
        # Windows releases a dead process's locks asynchronously ("depends upon available system
        # resources"), which under a busy parallel test run takes a moment; the scheduler polls anyway
        deadline = time.monotonic() + 5
        while is_locked(tmp_path) and time.monotonic() < deadline:
            time.sleep(0.05)
        assert not is_locked(tmp_path)
    finally:
        p.kill()


def test_end_to_end_job_with_metrics(tmp_path):
    script = ("import json, os, time\n"
              "with open('metrics.jsonl', 'a') as f:\n"
              "    for s in range(3):\n"
              "        f.write(json.dumps({'time': time.time(), 'step': s, 'loss': 1.0 / (s + 1)}) + '\\n')\n"
              "print('job', os.environ['CVLIB_JOB_ID'], 'gpus', repr(os.environ['CUDA_VISIBLE_DEVICES']))\n")

    def launch(cmd, wd, env):  # the script writes into its cwd: run it in the work dir
        sep = cmd.index("--")
        log = (wd / "job.log").open("ab")
        try:
            return subprocess.Popen(cmd[: sep + 1] + [sys.executable, "-c", script], cwd=wd, stdout=log,
                                    stderr=subprocess.STDOUT, env=env)
        finally:
            log.close()

    sch = make(tmp_path, launcher=launch)
    job = sch.add(RECIPE)
    assert wait_for(sch, job.id, ("done", "failed")) == "done"
    sch.ingest_all()
    assert [round(m.value, 3) for m in sch.metrics(job.id, "loss")] == [1.0, 0.5, 0.333]
    assert f"job {job.id} gpus ''" in (Path(job.work_dir) / "job.log").read_text()


def test_pause_resume_and_cancel_running_job(tmp_path):
    sch = make(tmp_path, launcher=script_launcher("import time; time.sleep(60)"), kill_grace=5)
    job = sch.add(RECIPE)
    sch.tick()
    assert sch.get(job.id).status == "running"
    wd = Path(sch.get(job.id).work_dir)
    end = time.time() + 20
    while not is_locked(wd) and time.time() < end:  # worker is up and holds the lock
        time.sleep(0.05)
    assert sch.pause(job.id).status == "pausing"
    assert wait_for(sch, job.id, ("paused",)) == "paused"
    assert sch.get(job.id).resume and sch.get(job.id).pid is None and not is_locked(wd)

    sch.resume(job.id)
    sch.tick()
    assert sch.get(job.id).status == "running"
    assert sch.cancel(job.id).status == "cancelling"
    assert wait_for(sch, job.id, ("cancelled",)) == "cancelled"
    assert sch.get(job.id).finished_at is not None


def test_failed_job_records_exit_code(tmp_path):
    sch = make(tmp_path, launcher=script_launcher("raise SystemExit(7)"))
    job = sch.add(RECIPE, kind="bench")
    assert wait_for(sch, job.id, ("done", "failed")) == "failed"
    j = sch.get(job.id)
    assert j.exit_code == 7 and "job.log" in j.error


@pytest.mark.parametrize("code, why", [
    ("print('error: old'); print('error: the weights do not fit'); print('bye'); raise SystemExit(2)",
     "the weights do not fit"),
    ("raise ValueError('bad shape')", "ValueError: bad shape"),
    pytest.param("import os; os.kill(os.getpid(), 9)", "killed by the system, most often for lack of memory",
                 marks=pytest.mark.skipif(os.name == "nt", reason="no SIGKILL")),
    ("import json; json.loads('x')", "json.decoder.JSONDecodeError: Expecting value"),
])
def test_failed_job_says_why(tmp_path, code, why):
    sch = make(tmp_path, launcher=script_launcher(code))
    job = sch.add(RECIPE, kind="bench")
    assert wait_for(sch, job.id, ("done", "failed")) == "failed"
    assert sch.get(job.id).error.startswith(why) and "job.log" in sch.get(job.id).error


def test_real_bench_job(tmp_path, monkeypatch):
    """The real command line: `cvlib bench --iters 0` through the worker, writing result.json."""
    monkeypatch.setenv("CVLIB_HOME", str(tmp_path / "home"))
    sch = make(tmp_path)
    job = sch.add(ROOT / "configs" / "recipes" / "yolox_nano_coco.yaml", kind="bench",
                  extra_args=["--iters", "0", "--size", "128"])
    status = wait_for(sch, job.id, ("done", "failed"), timeout=180)
    log = (Path(job.work_dir) / "job.log").read_text()
    assert status == "done", log
    rec = json.loads((Path(job.work_dir) / "result.json").read_text())
    assert rec["size"]["params"] > 0


# ---------------------------------------------------------------------------- CLI
def test_queue_cli(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("CVLIB_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("CVLIB_GPUS", "")
    db = str(tmp_path / "cli.db")
    assert cli_main(["queue", "--db", db, "add", str(RECIPE), "--kind", "bench", "--name", "b1",
                     "--set", "data.img_size=[64,64]", "--", "--iters", "0"]) == 0
    assert "queued job 1 (bench, 0 GPU)" in capsys.readouterr().out
    assert cli_main(["queue", "--db", db, "sweep", str(RECIPE), "--grid", "optim.lr=0.1,0.2",
                     "train.batch=2"]) == 0
    assert "queued 2 jobs (2-3)" in capsys.readouterr().out
    cli_main(["queue", "--db", db, "ls"])
    out = capsys.readouterr().out
    assert "b1" in out and out.count("queued") == 3
    cli_main(["queue", "--db", db, "show", "2"])
    out = capsys.readouterr().out
    assert '"status": "queued"' in out and "--set optim.lr=0.1 train.batch=2" in out
    cli_main(["queue", "--db", db, "show", "1"])
    assert "--iters 0 --set data.img_size=[64,64]" in capsys.readouterr().out
    cli_main(["queue", "--db", db, "cancel", "3"])
    assert "job 3: cancelled" in capsys.readouterr().out
    cli_main(["queue", "--db", db, "pause", "2"])
    cli_main(["queue", "--db", db, "ls"])
    out = capsys.readouterr().out
    assert "paused" in out and "cancelled" not in out
    cli_main(["queue", "--db", db, "ls", "--all"])
    assert "cancelled" in capsys.readouterr().out
    cli_main(["queue", "--db", db, "log", "1"])
    assert capsys.readouterr().out.strip() == ""
    assert cli_main(["queue", "--db", db, "run", "--interval", "0.2", "--exit-when-idle"]) == 0
    capsys.readouterr()
    cli_main(["queue", "--db", db, "ls", "--all"])
    assert "done" in capsys.readouterr().out
    assert json.loads((tmp_path / "home" / "runs" / "00001-b1" / "result.json").read_text())["size"]["params"] > 0


def test_predict_source_and_cancel_while_pausing(tmp_path):
    from cvlib.scheduler.db import Job

    sch = make(tmp_path)
    # options before the source: "0.3" is the value of --conf, not the file
    job = sch.add(RECIPE, kind="predict", gpus=0, extra_args=["--conf", "0.3", "clip.mp4"])
    cmd = sch.command(job)
    assert cmd[cmd.index("--output") + 1] == str(Path(job.work_dir) / "output.mp4")
    job = sch.add(RECIPE, kind="predict", gpus=0, extra_args=["--conf=0.3", "a.png"])
    cmd = sch.command(job)
    assert cmd[cmd.index("--output") + 1] == str(Path(job.work_dir) / "output.png")
    # a folder becomes a folder, also with a dot in its name, and keeps its name when the source is gone later
    source = tmp_path / "photos.v2"
    source.mkdir()
    job = sch.add(RECIPE, kind="predict", gpus=0, extra_args=[str(source)])
    out = Path(job.work_dir) / "output"
    assert str(out) in sch.command(job)
    out.mkdir(parents=True)
    source.rmdir()
    assert str(out) in sch.command(job)

    job = sch.add(RECIPE, gpus=0)
    with sch.Session.begin() as s:
        s.get(Job, job.id).status = "pausing"
    assert sch.cancel(job.id).status == "cancelling"  # the stop under way now ends as cancelled


# ---------------------------------------------------------------------------- damaged input, races
def test_grid_values_read_back_as_given():
    from cvlib.core.config import parse_overrides

    combos = expand_grid({"a": [None, True, 1e-4, [1, 2], "x"]})
    assert [parse_overrides(c)[0][1] for c in combos] == [None, True, 1e-4, [1, 2], "x"]


def test_sweep_is_queued_whole_or_not_at_all(tmp_path):
    from cvlib.scheduler.db import Sweep

    sch = make(tmp_path)
    with pytest.raises(ValueError, match="gpus"):
        sch.add(RECIPE, gpus=-1)
    # the second combination is refused: nothing may be queued
    real, calls = sch._checked_job, []

    def second_fails(*a, **kw):
        calls.append(kw)
        if len(calls) == 2:
            raise ValueError("does not run")
        return real(*a, **kw)

    sch._checked_job = second_fails
    with pytest.raises(ValueError, match="does not run"):
        sch.add_sweep(RECIPE, {"train.batch": [2, 4]}, gpus=0)
    assert sch.list(None) == []
    with sch.Session() as s:
        assert s.query(Sweep).count() == 0


def test_damaged_metric_lines_and_last_lines(tmp_path):
    fl = FakeLauncher()
    sch = make(tmp_path, launcher=fl)
    job = sch.add(RECIPE, gpus=0)
    sch.tick()
    f = Path(sch.get(job.id).work_dir) / "metrics.jsonl"
    f.write_text('{"step": 1, "loss": 2.0}\nnot json\n[1, 2]\n{"step": 2, "loss": NaN}\n'
                 '{"step": Infinity, "loss": 1}\n')
    sch.tick()
    assert [(m.step, m.value) for m in sch.metrics(job.id, "loss")] == [(1, 2.0)]
    # the lines written right before the process ended are read in the round that notices the end
    with f.open("a") as fh:
        fh.write('{"step": 3, "loss": 0.5}\n')
    fl.started[0][3].code = 0
    sch.tick()
    assert sch.get(job.id).status == "done"
    assert [m.value for m in sch.metrics(job.id, "loss")] == [2.0, 0.5]


def test_job_that_finishes_while_being_paused_is_done(tmp_path):
    fl = FakeLauncher()
    sch = make(tmp_path, launcher=fl)
    job = sch.add(RECIPE, gpus=0)
    sch.tick()
    with sch.Session.begin() as s:
        s.get(type(job), job.id).status = "pausing"
    fl.started[0][3].code = 0
    sch.tick()
    assert sch.get(job.id).status == "done"


def test_cli_reports_unknown_jobs_and_weights(tmp_path, capsys):
    assert cli_main(["queue", "--db", str(tmp_path / "q.db"), "show", "99"]) == 2
    assert capsys.readouterr().err.strip() == "error: no job 99"
    for argv in (["weights", "fetch"], ["weights", "fetch", "nope"]):
        assert cli_main(argv) == 2
        assert "unknown weights" in capsys.readouterr().err


def test_cpu_jobs_share_the_cores(tmp_path, monkeypatch):
    monkeypatch.delenv("OMP_NUM_THREADS", raising=False)
    monkeypatch.setattr("cvlib.scheduler.scheduler.os.cpu_count", lambda: 8)
    for limit, expected in ((1, "None"), (3, "2"), (20, "1")):
        sch = make(tmp_path / str(limit), max_cpu_jobs=limit,
                   launcher=script_launcher("import os; print('threads', os.environ.get('OMP_NUM_THREADS'))"))
        job = sch.add(RECIPE, gpus=0)
        assert wait_for(sch, job.id, ("done", "failed")) == "done"
        assert f"threads {expected}" in (Path(sch.get(job.id).work_dir) / "job.log").read_text()


def test_a_stale_pid_is_never_signalled(tmp_path, monkeypatch):
    """After a restart of the machine the pid of a job may be another program's."""
    from cvlib.scheduler import proc
    from cvlib.scheduler import scheduler as module

    ended = []
    monkeypatch.setattr(module, "terminate_tree", lambda pid, force=False: ended.append(pid))
    sch = make(tmp_path, launcher=FakeLauncher())
    job = sch.add(RECIPE)
    sch.tick()
    pid = sch.get(job.id).pid
    other = make(tmp_path)  # another program, e.g. the terminal interface
    assert other.cancel(job.id).status == "cancelling" and ended == []
    sch.tick()  # the scheduler knows its worker: it was only just starting
    sch.tick()
    assert ended == [pid]

    late = sch.add(RECIPE)
    sch._launch.started[0][3].code = 1
    sch.tick()
    assert sch.get(job.id).status == "cancelled" and sch.get(late.id).status == "running"
    after = make(tmp_path)  # the machine was restarted: no worker, only its number in the database
    after.cancel(late.id)
    after.tick()
    assert after.get(late.id).status == "cancelled" and ended == [pid]

    if sys.platform != "win32":
        monkeypatch.setattr(proc.os, "killpg", lambda *a: ended.append(a))
        proc.terminate_tree(1, force=True)
        proc.terminate_tree(0)
        assert ended == [pid]


def test_a_job_counts_as_stopped_when_it_has_really_ended(tmp_path):
    """The command needs a while to end after the stop signal: until then its GPU is not free."""
    script = tmp_path / "slow.py"
    script.write_text("""
import pathlib, signal, sys, time
def end(*_):
    time.sleep(1.5)
    pathlib.Path("ended").touch()
    sys.exit(5)
for name in ("SIGTERM", "SIGBREAK"):
    if hasattr(signal, name):
        signal.signal(getattr(signal, name), end)
pathlib.Path("ready").touch()
while True:
    time.sleep(0.05)
""")

    def launch(cmd, wd, env):
        return Scheduler._default_launch([*cmd[:5], sys.executable, "-c",
                                          f"import os, runpy; os.chdir({str(wd)!r}); runpy.run_path({str(script)!r})"],
                                         wd, env)

    sch = make(tmp_path, launcher=launch)
    for stop, final in ((sch.pause, "paused"), (sch.cancel, "cancelled")):
        job = sch.add(RECIPE)
        wd = Path(job.work_dir)
        end = time.time() + 60
        while not (wd / "ready").exists() and time.time() < end:
            sch.tick()
            time.sleep(0.05)
        stop(job.id)
        assert wait_for(sch, job.id, (final,)) == final
        assert (wd / "ended").exists() and not is_locked(wd)
        sch.cancel(job.id)


@pytest.mark.skipif(sys.platform == "win32", reason="signals of POSIX")
def test_a_job_ended_with_the_machine_runs_again(tmp_path):
    import os
    import signal

    sch = make(tmp_path, launcher=lambda cmd, wd, env: Scheduler._default_launch(
        [*cmd[:5], sys.executable, "-c", "import time; time.sleep(60)"], wd, env))
    job = sch.add(RECIPE)
    sch.tick()
    time.sleep(1.5)
    os.killpg(sch.get(job.id).pid, signal.SIGTERM)  # what a shutdown does
    end = time.time() + 20
    while sch.get(job.id).restarts == 0 and time.time() < end:
        sch.tick()
        time.sleep(0.05)
    assert sch.get(job.id).restarts == 1 and sch.get(job.id).status in ("queued", "running")
    sch.cancel(job.id)
    wait_for(sch, job.id, ("cancelled",))


def test_a_recipe_is_found_by_name_and_a_missing_one_is_refused(tmp_path, capsys):
    db = str(tmp_path / "q.db")
    assert cli_main(["queue", "--db", db, "add", "yolox_nano_coco", "--kind", "bench"]) == 0
    assert cli_main(["queue", "--db", db, "sweep", "yolox_nano_coco", "--grid", "optim.lr=0.1,0.2"]) == 0
    capsys.readouterr()
    for argv in (["queue", "--db", db, "add", "yolox_nano_coc"], ["train", "yolox_nano_coc"]):
        assert cli_main(argv) == 2
        err = capsys.readouterr().err
        assert "no recipe 'yolox_nano_coc'" in err and "did you mean yolox_nano_coco" in err
    sch = Scheduler(db, SchedulerConfig(gpus=[], runs_dir=tmp_path / "runs"))
    with pytest.raises(ValueError, match="no recipe file"):  # for every other way into the queue
        sch.add(tmp_path / "missing.yaml")
    jobs = sch.list(None)
    assert len(jobs) == 3 and all(j.recipe.endswith("yolox_nano_coco.yaml") for j in jobs)


def test_a_description_is_kept_only_with_its_job(tmp_path):
    sch = Scheduler(tmp_path / "q.db", SchedulerConfig(gpus=[], runs_dir=tmp_path / "runs"))
    (tmp_path / "scans").mkdir()
    folder = tmp_path / "kept"
    text = f"analysis: explore\nfolders: [{(tmp_path / 'scans').as_posix()}]\n"
    with pytest.raises(ValueError):
        sch.add_described("analysis: nothing\n", folder, "a b", kind="analyze")
    assert list(folder.iterdir()) == []
    folder.joinpath("a-b.yaml").touch()  # taken
    job = sch.add_described(text, folder, "a b", kind="analyze", name="mine")
    assert job.name == "mine" and Path(job.recipe) == (folder / "a-b-2.yaml").resolve()
    assert Path(job.recipe).read_text() == text
