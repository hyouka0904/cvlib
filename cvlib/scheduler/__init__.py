"""Experiment scheduler: a job queue in SQLite, GPU allocation and one subprocess per job.

The scheduler is part of the core package so that the CLI (``cvlib queue``) and
the web server share it.
"""

from cvlib.scheduler.db import Job, Metric, Sweep, open_db
from cvlib.scheduler.scheduler import JOB_KINDS, Scheduler, expand_grid

__all__ = ["JOB_KINDS", "Job", "Metric", "Scheduler", "Sweep", "expand_grid", "open_db"]
