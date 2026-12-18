"""The per-table record a measurement produces before store.py files it into benchmarks.json."""

from __future__ import annotations

import datetime as dt
from pathlib import Path
from typing import Any

from .config import BenchConfig, TableSpec

ARTIFACT_TYPE = "model-bench-table"
SCHEMA_VERSION = 1


# The target of a TP=2 pair's results, beside the one-host `gufo` ones.
TP2_TARGET = "gufo-tp2"

# Options whose values name a host's address or secret: never published.
PRIVATE_OPTIONS = frozenset({"--tp-bind", "--tp-peer", "--tp-token-file"})


def public_command(command: list[str]) -> list[str]:
    """Server command with file paths reduced to their basenames and private values hidden."""
    public: list[str] = []
    for index, part in enumerate(command):
        option = part.split("=", 1)[0]
        if index > 0 and command[index - 1] in PRIVATE_OPTIONS:
            public.append("<private>")
        elif option in PRIVATE_OPTIONS and option != part:
            public.append(f"{option}=<private>")
        else:
            public.append(Path(part).name if "/" in part else part)
    return public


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
