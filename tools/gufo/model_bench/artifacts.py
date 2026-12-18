"""The per-table record a measurement produces before store.py files it into benchmarks.json."""

from __future__ import annotations

import datetime as dt
from typing import Any

from gufo.benchmarks import public_command

from .config import BenchConfig, TableSpec

ARTIFACT_TYPE = "model-bench-table"
SCHEMA_VERSION = 1


# The target of a TP=2 pair's results, beside the one-host `gufo` ones.
TP2_TARGET = "gufo-tp2"

def new_artifact(
    config: BenchConfig,
    table: TableSpec,
    target: str,
    *,
    mode: str | None,
    command: list[str],
    source: dict[str, Any],
    fingerprint: dict[str, Any] | None,
    notes: list[str],
) -> dict[str, Any]:
    return {
        "artifactType": ARTIFACT_TYPE,
        "schemaVersion": SCHEMA_VERSION,
        "table": table.id,
        "target": target,
        "mode": mode,
        "referenceName": config.reference_name,
        "model": {"id": config.data["model"]["id"], "variant": table.variant},
        "measuredOn": dt.datetime.now(dt.timezone.utc).date().isoformat(),
        "source": source,
        "fingerprint": fingerprint,
        "server": {"command": public_command(command)},
        "notes": notes,
        "rows": {},
    }
