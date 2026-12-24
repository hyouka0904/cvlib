"""Looking behind the score of a model: which samples it wins and loses, where it looks, how it groups the data and how
it takes disturbed pictures.

Every analysis runs the ordinary evaluation (``cvlib eval``) and watches it (:mod:`cvlib.engine.probe`), so it works for
each task that can be evaluated, an own experiment included, and measures the same thing.
"""

from __future__ import annotations


class AnalysisError(ValueError):
    """The analysis does not exist for this model or data; the message says why."""
