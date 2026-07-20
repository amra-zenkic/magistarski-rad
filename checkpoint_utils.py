"""Durable checkpoint helpers for long-running Monte Carlo experiments."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import pandas as pd


def _normalize_config_value(value: Any) -> Any:
    """Normalize JSON round-trip differences such as tuples becoming lists."""
    if isinstance(value, (list, tuple)):
        return [_normalize_config_value(item) for item in value]
    if isinstance(value, dict):
        return {
            key: _normalize_config_value(item)
            for key, item in value.items()
        }
    return value


def validate_resume_config(
    existing: dict[str, Any], current: dict[str, Any]
) -> None:
    """Reject resume when scientific experiment settings have changed."""
    ignored_keys = {"checkpoint_every"}
    existing_comparable = {
        key: _normalize_config_value(value)
        for key, value in existing.items()
        if key not in ignored_keys
    }
    current_comparable = {
        key: _normalize_config_value(value)
        for key, value in current.items()
        if key not in ignored_keys
    }
    if existing_comparable != current_comparable:
        differing_keys = sorted(
            key
            for key in existing_comparable.keys() | current_comparable.keys()
            if existing_comparable.get(key) != current_comparable.get(key)
        )
        differences = "; ".join(
            f"{key}: checkpoint={existing_comparable.get(key)!r}, "
            f"trenutno={current_comparable.get(key)!r}"
            for key in differing_keys
        )
        raise ValueError(
            "Postojeci checkpoint pripada drugoj konfiguraciji eksperimenta. "
            f"Razlike: {differences}. "
            "Koristite isti skup argumenata ili novi --results-dir."
        )


def load_checkpoint(path: Path) -> pd.DataFrame:
    """Load and validate a per-run checkpoint, returning an empty frame if absent."""
    if not path.exists():
        return pd.DataFrame()
    dataframe = pd.read_csv(path)
    if "run_seed" not in dataframe.columns:
        raise ValueError(f"Checkpoint nema obaveznu run_seed kolonu: {path}")
    if dataframe["run_seed"].isna().any():
        raise ValueError(f"Checkpoint sadrzi nepotpun red: {path}")
    if dataframe["run_seed"].duplicated().any():
        raise ValueError(f"Checkpoint sadrzi duple run_seed vrijednosti: {path}")
    return dataframe


def atomic_write_csv(dataframe: pd.DataFrame, path: Path) -> None:
    """Write a CSV completely and durably before atomically replacing its target."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_name(f".{path.name}.tmp")
    with temporary_path.open("w", encoding="utf-8", newline="") as handle:
        dataframe.to_csv(handle, index=False)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary_path, path)


def append_checkpoint(rows: list[dict[str, Any]], path: Path) -> int:
    """Atomically append rows to a checkpoint and return its new row count."""
    if not rows:
        return len(load_checkpoint(path))
    existing = load_checkpoint(path)
    updated = pd.concat([existing, pd.DataFrame(rows)], ignore_index=True)
    if updated["run_seed"].duplicated().any():
        raise ValueError("Novi checkpoint bi sadrzavao duple run_seed vrijednosti.")
    atomic_write_csv(updated, path)
    return len(updated)


def atomic_write_json(data: dict[str, Any], path: Path) -> None:
    """Atomically persist JSON configuration metadata."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_name(f".{path.name}.tmp")
    with temporary_path.open("w", encoding="utf-8", newline="") as handle:
        json.dump(data, handle, indent=2, sort_keys=True)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary_path, path)
