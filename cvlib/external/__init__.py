"""Evaluate models that do not run inside cvlib: from the results another program wrote, or by running their ONNX file.

A small YAML file (:mod:`cvlib.external.spec`) says what to evaluate on which data. The scores come from the same code
as those of cvlib's own models, and the record is marked ``external``, so it never counts as a verified number."""

from cvlib.external.spec import ExternalError, ExternalSpec, load_spec

__all__ = ["ExternalError", "ExternalSpec", "load_spec"]
