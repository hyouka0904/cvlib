"""Database models for the scheduler (SQLAlchemy; SQLite by default, any SQLAlchemy URL works)."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from sqlalchemy import JSON, Boolean, Float, ForeignKey, Index, Integer, String, Text, create_engine, event
from sqlalchemy.engine import Engine
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, sessionmaker


class Base(DeclarativeBase):
    pass


class Sweep(Base):
    __tablename__ = "sweeps"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    owner_id: Mapped[int] = mapped_column(Integer, default=1)  # single user for now
    name: Mapped[str] = mapped_column(String(200))
    recipe: Mapped[str] = mapped_column(Text)
    grid: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    plan: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)  # of a study: cvlib.study.Plan
    created_at: Mapped[float] = mapped_column(Float, default=time.time)


class Job(Base):
    __tablename__ = "jobs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    owner_id: Mapped[int] = mapped_column(Integer, default=1)
    name: Mapped[str] = mapped_column(String(200))
    kind: Mapped[str] = mapped_column(String(20))  # train | eval | bench | predict | export
    # queued | running | paused | done | failed | cancelled; "pausing" / "cancelling" while stopping
    status: Mapped[str] = mapped_column(String(20), default="queued", index=True)
    priority: Mapped[int] = mapped_column(Integer, default=0)
    gpus: Mapped[int] = mapped_column(Integer, default=1)
    recipe: Mapped[str] = mapped_column(Text)
    overrides: Mapped[list[str]] = mapped_column(JSON, default=list)  # recipe --set entries
    extra_args: Mapped[list[str]] = mapped_column(JSON, default=list)  # passed to the cvlib command
    work_dir: Mapped[str] = mapped_column(Text, default="")
    sweep_id: Mapped[int | None] = mapped_column(ForeignKey("sweeps.id"), nullable=True)
    created_at: Mapped[float] = mapped_column(Float, default=time.time)
    started_at: Mapped[float | None] = mapped_column(Float, nullable=True)
    finished_at: Mapped[float | None] = mapped_column(Float, nullable=True)
    stop_requested_at: Mapped[float | None] = mapped_column(Float, nullable=True)
    pid: Mapped[int | None] = mapped_column(Integer, nullable=True)
    gpu_ids: Mapped[list[int]] = mapped_column(JSON, default=list)
    exit_code: Mapped[int | None] = mapped_column(Integer, nullable=True)
    error: Mapped[str] = mapped_column(Text, default="")
    resume: Mapped[bool] = mapped_column(Boolean, default=False)  # continue from last.pt when started again
    restarts: Mapped[int] = mapped_column(Integer, default=0)  # automatic resumes after an interruption
    variant: Mapped[str | None] = mapped_column(String(100), nullable=True)  # its row in the table of a study
    seed: Mapped[int | None] = mapped_column(Integer, nullable=True)
    stop_reason: Mapped[str] = mapped_column(Text, default="")  # why the scheduler ended it early
    stop_exempt: Mapped[bool] = mapped_column(Boolean, default=False)  # the user let it go on after that
    compared: Mapped[bool] = mapped_column(Boolean, default=False)  # a comparison showed it (cvlib.first_steps)
    metrics_offset: Mapped[int] = mapped_column(Integer, default=0)  # bytes of metrics.jsonl already read

    def to_dict(self) -> dict[str, Any]:
        return {c.name: getattr(self, c.name) for c in self.__table__.columns}


class Metric(Base):
    __tablename__ = "metrics"
    __table_args__ = (Index("ix_metrics_job_name_step", "job_id", "name", "step"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    job_id: Mapped[int] = mapped_column(ForeignKey("jobs.id"), index=True)
    step: Mapped[int] = mapped_column(Integer)
    phase: Mapped[str] = mapped_column(String(20))
    name: Mapped[str] = mapped_column(String(100))
    value: Mapped[float] = mapped_column(Float)
    time: Mapped[float] = mapped_column(Float)


def _sqlite_pragmas(dbapi_conn: Any, _: Any) -> None:
    cur = dbapi_conn.cursor()
    cur.execute("PRAGMA busy_timeout=10000")  # first: changing the journal mode can meet a lock too
    cur.execute("PRAGMA journal_mode=WAL")
    cur.execute("PRAGMA foreign_keys=ON")
    cur.close()


def open_db(url_or_path: str | Path | None = None) -> sessionmaker:
    """Open (and create) the scheduler database; default ``$CVLIB_HOME/cvlib.db``."""
    if url_or_path is None:
        from cvlib.home import cvlib_home

        url_or_path = cvlib_home() / "cvlib.db"
    url = str(url_or_path)
    if "://" not in url:
        Path(url).parent.mkdir(parents=True, exist_ok=True)
        url = f"sqlite:///{Path(url).resolve().as_posix()}"
    engine: Engine = create_engine(url)
    if engine.dialect.name == "sqlite":
        event.listen(engine, "connect", _sqlite_pragmas)
    import cvlib.annotate.db  # noqa: F401  (annotation tables live in the same database)

    for attempt in range(50):
        try:
            Base.metadata.create_all(engine)
            _add_missing_columns(engine)
            break
        except OperationalError:  # another program is making the same tables right now (a new service and its caller)
            if attempt == 49:
                raise
            time.sleep(0.02)
    return sessionmaker(engine, expire_on_commit=False)


def _add_missing_columns(engine: Engine) -> None:
    """Add columns that newer versions define to tables an older version created (create_all only makes
    missing tables). Only columns with a scalar default or that are nullable can be added this way."""
    from sqlalchemy import inspect, text

    insp = inspect(engine)
    with engine.begin() as conn:
        for table in Base.metadata.sorted_tables:
            if not insp.has_table(table.name):
                continue
            have = {c["name"] for c in insp.get_columns(table.name)}
            for col in table.columns:
                if col.name in have:
                    continue
                default = col.default.arg if col.default is not None and col.default.is_scalar else None
                if default is None and not col.nullable:
                    raise RuntimeError(f"cannot add column {table.name}.{col.name} to an existing database")
                ddl = f'ALTER TABLE {table.name} ADD COLUMN "{col.name}" {col.type.compile(engine.dialect)}'
                if isinstance(default, bool):
                    ddl += f" DEFAULT {int(default)}"
                elif isinstance(default, int | float):
                    ddl += f" DEFAULT {default!r}"
                elif isinstance(default, str):
                    ddl += " DEFAULT '" + default.replace("'", "''") + "'"
                conn.execute(text(ddl))
