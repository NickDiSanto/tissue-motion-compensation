"""Read existing YAML mapping inputs with path-aware errors."""

from pathlib import Path
from typing import Any

import yaml


def load_yaml_mapping(path: str | Path) -> dict[str, Any]:
    """Read a UTF-8 YAML mapping without guessing defaults for malformed input."""
    path = Path(path)
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (UnicodeError, yaml.YAMLError) as exc:
        raise ValueError(f"{path}: cannot read YAML: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError(f"{path}: expected a YAML mapping")
    return data


def mapping_section(config: dict[str, Any], key: str, *, source: str | Path) -> dict[str, Any]:
    """Return an optional mapping section and identify malformed sections by name."""
    value = config.get(key, {})
    if not isinstance(value, dict):
        raise ValueError(f"{source}: {key} must be a mapping")
    return value
