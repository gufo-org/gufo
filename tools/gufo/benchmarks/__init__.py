"""Benchmark results (`benchmarks.json`, `gufo-benchmarks/1`): load, validate and render.

Standard library only: the hosted checks have no jsonschema package. The
hand-written validator agrees with `schemas/benchmarks.schema.json`, and the
references the JSON Schema cannot express (registry ids, runs, hosts, engines,
variants, profiles) are checked here too.
"""

from .core import (
    CODE_PATHSPEC,
    METRICS_SCHEMA,
    SCHEMA,
    UNIT_SCALES,
    PatchIdError,
    ValidationError,
    code_patch_id,
    dump,
    is_measured,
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
    "CODE_PATHSPEC",
    "METRICS_SCHEMA",
    "SCHEMA",
    "UNIT_SCALES",
    "PatchIdError",
    "ValidationError",
    "code_patch_id",
    "dump",
    "gain",
    "is_measured",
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
