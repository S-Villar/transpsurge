"""Configuration loader and validator for TRANSP runs."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class Config:
    """Configuration for a TRANSP analysis run."""

    shot_number: int
    run_id: str | None = None
    base_path: str = "/p/transparch/result/NSTX"
    time_index: int = 0
    verbosity: int = 1
    xpoint_method: str = "legacy"
    lcfs_method: str = "legacy"
    include_xpoint_vertices: bool = False

    @classmethod
    def from_file(cls, path: str | Path) -> "Config":
        """Load configuration from YAML or JSON file."""
        config_path = Path(path)
        if not config_path.exists():
            raise FileNotFoundError(f"Config file not found: {config_path}")

        if config_path.suffix.lower() in {".yml", ".yaml"}:
            data = yaml.safe_load(config_path.read_text()) or {}
        elif config_path.suffix.lower() == ".json":
            data = json.loads(config_path.read_text())
        else:
            raise ValueError("Config file must be YAML or JSON")

        return cls.from_dict(data)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Config":
        """Create a Config from a dictionary."""
        if "shot_number" not in data or data["shot_number"] is None:
            raise ValueError("shot_number is required")

        config = cls(
            shot_number=int(data["shot_number"]),
            run_id=data.get("run_id") or None,
            base_path=data.get("base_path", "/p/transparch/result/NSTX"),
            time_index=int(data.get("time_index", 0)),
            verbosity=int(data.get("verbosity", 1)),
            xpoint_method=str(data.get("xpoint_method", "legacy")),
            lcfs_method=str(data.get("lcfs_method", "legacy")),
            include_xpoint_vertices=bool(data.get("include_xpoint_vertices", False)),
        )
        config.validate()
        return config

    def with_overrides(
        self,
        *,
        shot_number: int | None = None,
        run_id: str | None = None,
        time_index: int | None = None,
        verbosity: int | None = None,
        xpoint_method: str | None = None,
        lcfs_method: str | None = None,
        include_xpoint_vertices: bool | None = None,
    ) -> "Config":
        """Return a new Config with overridden fields."""
        updated = Config(
            shot_number=shot_number if shot_number is not None else self.shot_number,
            run_id=run_id if run_id is not None else self.run_id,
            base_path=self.base_path,
            time_index=time_index if time_index is not None else self.time_index,
            verbosity=verbosity if verbosity is not None else self.verbosity,
            xpoint_method=xpoint_method if xpoint_method is not None else self.xpoint_method,
            lcfs_method=lcfs_method if lcfs_method is not None else self.lcfs_method,
            include_xpoint_vertices=include_xpoint_vertices if include_xpoint_vertices is not None else self.include_xpoint_vertices,
        )
        updated.validate()
        return updated

    def validate(self) -> None:
        """Validate configuration values."""
        if self.shot_number <= 0:
            raise ValueError("shot_number must be a positive integer")
        if self.time_index < 0:
            raise ValueError("time_index must be >= 0")
        if self.verbosity not in (0, 1, 2):
            raise ValueError("verbosity must be 0, 1, or 2")
        if self.xpoint_method not in ("legacy", "subgrid_quadratic"):
            raise ValueError("xpoint_method must be 'legacy' or 'subgrid_quadratic'")
        if self.lcfs_method not in ("legacy", "levelset_projected", "trace_from_xpoint"):
            raise ValueError("lcfs_method must be 'legacy', 'levelset_projected', or 'trace_from_xpoint'")
