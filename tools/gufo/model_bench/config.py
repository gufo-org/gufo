"""bench.json loading and table expansion."""

from __future__ import annotations

import copy
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

SCHEMA = "gufo-model-bench/1"
TARGETS = ("gufo", "reference")


@dataclass(frozen=True)
class TableSpec:
    id: str
    base: str
    variant: str | None
    spec: dict[str, Any]

    @property
    def kind(self) -> str:
        if self.base.startswith("single-"):
            return "single"
        if self.base.startswith("multi-"):
            return "multi"
        return self.base

    @property
    def speculative(self) -> bool:
        return bool(self.spec.get("speculative"))

    @property
    def generic(self) -> bool:
        """`"layout": "generic"`: BENCHMARKS.md shows the suite in the generic table, not this layout."""
        return self.spec.get("layout") == "generic"

    def workload_tables(self) -> list[TableSpec]:
        """Keep each workload's measurements under its existing artifact identity."""
        if self.kind not in ("single", "multi"):
            return []
        common = {k: v for k, v in self.spec.items() if k != "workloads"}
        return [
            TableSpec(f"{base}-{self.variant}" if self.variant else base, base,
                      self.variant, {**common, **workload})
            for base, workload in self.spec.get("workloads", {}).items()
        ]


@dataclass
class BenchConfig:
    model: str
    root: Path
    data: dict[str, Any]
    files: dict[str, dict[str, Path]] = field(default_factory=dict)
    artifacts_override: Path | None = None
    # An extension's model directory outside this repository (--bench-dir).
    model_dir_override: Path | None = None
    # Raw evidence of the runs, one file per run: local, never in the repository
    # (`<--log-dir>/evidence/<model>/`, an --artifacts-dir experiment under
    # `artifacts-dir/<key>/` there). None keeps no evidence.
    evidence_dir: Path | None = None

    @property
    def model_dir(self) -> Path:
        return self.model_dir_override or (self.root / "docs" / "internal" / "models" / self.model)

    @property
    def artifacts_dir(self) -> Path:
        return self.artifacts_override or (self.model_dir / "artifacts")

    @property
    def benchmarks_path(self) -> Path:
        return self.model_dir / "BENCHMARKS.md"

    @property
    def category(self) -> str:
        return self.data["category"]

    @property
    def variants(self) -> dict[str, dict[str, Any]]:
        return self.data["variants"]

    @property
    def single_variant(self) -> bool:
        return list(self.variants) == ["default"]

    @property
    def reference_name(self) -> str:
        return self.data["reference"]["name"]

    @property
    def speculative(self) -> dict[str, Any]:
        return self.data.get("speculative") or {}

    def for_table(self, table: TableSpec) -> BenchConfig:
        """This config as `table` measures it.

        `speculative` is the drafter the model serves. A table of another
        drafter the model supports (`"drafter": "mtp"`, named
        `<kind>-drafter-mtp`) runs the `drafters.mtp` block instead, so one
        bench.json measures both.
        """
        return self._with_drafter(table.spec.get("drafter"), table.id)

    def for_pair(self) -> BenchConfig:
        """This config as the Q8 pair suites measure it: the `tp2_drafter` block, since a pair refuses DFlash2."""
        return self._with_drafter(self.data.get("tp2_drafter"), "tp2_drafter")

    def _with_drafter(self, name: str | None, owner: str) -> BenchConfig:
        if not name or self.speculative.get("mode") == name:
            return self
        block = (self.data.get("drafters") or {}).get(name)
        if block is None:
            raise SystemExit(f"{owner}: drafter {name!r} has no `drafters.{name}` block in bench.json")
        view = copy.copy(self)
        view.data = {**self.data, "speculative": block}
        return view

    @property
    def reference_speculative(self) -> list[str] | None:
        """Reference server arguments for the equivalent speculative mode, if any."""
        reference = self.speculative.get("reference")
        if isinstance(reference, dict) and reference.get("args"):
            return list(reference["args"])
        return None

    def substitute(self, args: list[str], variant: str | None) -> list[str]:
        """Replace `{role}` placeholders with the variant's file paths."""
        out = []
        for part in args:
            if part.startswith("{") and part.endswith("}"):
                part = str(self.file(part[1:-1], variant))
            out.append(part)
        return out

    def tables(self) -> list[TableSpec]:
        result: list[TableSpec] = []
        for base, spec in self.data["tables"].items():
            if spec.get("per_variant"):
                for variant in self.variants:
                    result.append(TableSpec(f"{base}-{variant}", base, variant, spec))
            else:
                result.append(TableSpec(base, base, None, spec))
        return result

    def table(self, table_id: str) -> TableSpec:
        for table in self.tables():
            if table.id == table_id:
                return table
        raise KeyError(f"unknown table {table_id!r} for {self.model}")

    def variant_label(self, variant: str) -> str:
        return self.variants[variant]["label"]

    def file(self, role: str, variant: str | None) -> Path:
        variant = variant or "default"
        by_variant = self.files.get(role, {})
        path = by_variant.get(variant) or by_variant.get("*")
        if path is None:
            description = self.data["files"].get(role, role)
            raise SystemExit(
                f"missing --{role} for variant {variant!r}: {description}"
            )
        return path

    def require_files(self, variant: str | None) -> None:
        for role in self.variants[variant or "default"].get("requires", []):
            self.file(role, variant)


def load_config(root: Path, model: str, path: Path | None = None, bench_dir: Path | None = None) -> BenchConfig:
    """bench.json of a model in docs/internal/models, or in an extension's `bench_dir`.

    `bench_dir` holds BENCHMARKS.md, benchmarks.json and bench.json (directly or
    under artifacts/); prompt suites resolve against its artifacts/ directory.
    """
    model_dir = bench_dir or root / "docs" / "internal" / "models" / model
    if path is None:
        path = model_dir / "artifacts" / "bench.json"
        if bench_dir is not None and (bench_dir / "bench.json").exists():
            path = bench_dir / "bench.json"
    if not path.exists():
        raise SystemExit(f"no bench.json for {model}: {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("schema") != SCHEMA:
        raise SystemExit(f"{path}: expected schema {SCHEMA}")
    return BenchConfig(model=model, root=root, data=data, model_dir_override=bench_dir)


def parse_file_args(config: BenchConfig, values: dict[str, list[str]]) -> None:
    """Map `--gguf q4=/path` / `--gguf /path` arguments onto file roles."""
    for role, entries in values.items():
        for entry in entries:
            variant, separator, raw = entry.partition("=")
            if not separator:
                variant, raw = ("default" if config.single_variant else "*"), entry
            path = Path(raw).expanduser()
            if not path.exists():
                raise SystemExit(f"--{role} {entry}: {path} does not exist")
            config.files.setdefault(role, {})[variant] = path.absolute()
