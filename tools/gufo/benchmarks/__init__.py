"""Benchmark results (`benchmarks.json`, `gufo-benchmarks/1`): load, validate and render.

Standard library only: the hosted checks have no jsonschema package. The
hand-written validator agrees with `schemas/benchmarks.schema.json`, and the
references the JSON Schema cannot express (registry ids, runs, hosts, engines,
variants, profiles) are checked here too.
"""

from .core import (
    METRICS_SCHEMA,
    SCHEMA,
    UNIT_SCALES,
    ValidationError,
    code_patch_id,
    dump,
    load,
    load_registry,
    model_path,
    prune,
    public_command,
    registry_path,
    required_suites,
    schema_path,
    todo_required_suites,
    unit_factor,
    validate,
    validate_registry,
)
from .render import gain, marker_ids, render_document, render_suite

__all__ = [
    "METRICS_SCHEMA",
    "SCHEMA",
    "UNIT_SCALES",
    "ValidationError",
    "code_patch_id",
    "dump",
    "gain",
    "load",
    "load_registry",
    "marker_ids",
    "model_path",
    "prune",
    "public_command",
    "registry_path",
    "render_document",
    "render_suite",
    "required_suites",
    "schema_path",
    "todo_required_suites",
    "unit_factor",
    "validate",
    "validate_registry",
]
