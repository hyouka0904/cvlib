"""Inference pipelines: typed node graphs (input → model → tracker → visualization → outputs) saved as
YAML, validated before they run, and run by streaming one frame at a time.

Pipelines are for inference only; training stays with recipes and the scheduler. See
:mod:`cvlib.pipeline.spec` (file format, validation), :mod:`cvlib.pipeline.nodes` (node types),
:mod:`cvlib.pipeline.runner` and :mod:`cvlib.pipeline.templates`."""

from cvlib.pipeline.spec import Issue, PipelineError, PipelineSpec, check_pipeline_file, validate

__all__ = ["Issue", "PipelineError", "PipelineSpec", "check_pipeline_file", "validate"]
