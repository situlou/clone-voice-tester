"""Model registry: finds and validates models/<id>/model.yaml (design item 13)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import date
from functools import cache
from pathlib import Path

import yaml

from cvt.config import REPO_ROOT

MODELS_DIR = REPO_ROOT / "models"
SCHEMA_DIR = Path(__file__).parent / "schemas"


class ModelError(Exception):
    pass


@dataclass(frozen=True)
class Model:
    id: str
    folder: Path
    spec: dict

    @property
    def name(self) -> str:
        return self.spec["name"]


@cache
def schema(name: str) -> dict:
    return json.loads((SCHEMA_DIR / f"{name}.schema.json").read_text(encoding="utf-8"))


def validate(data: dict, schema_name: str, where: str) -> None:
    import jsonschema

    errors = sorted(jsonschema.Draft202012Validator(schema(schema_name)).iter_errors(data),
                    key=lambda e: list(e.absolute_path))
    if errors:
        lines = [f"{'/'.join(map(str, e.absolute_path)) or '(top)'}: {e.message}" for e in errors]
        raise ModelError(f"{where} is not valid:\n  " + "\n  ".join(lines))


def _dates_as_text(value):
    """YAML reads `checked: 2026-01-01` as a date; the schema (and status.json) want text."""
    if isinstance(value, dict):
        return {k: _dates_as_text(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_dates_as_text(v) for v in value]
    if isinstance(value, date):
        return value.isoformat()
    return value


def load_model(folder: Path) -> Model:
    file = folder / "model.yaml"
    try:
        data = yaml.safe_load(file.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as e:
        raise ModelError(f"{file}: {e}") from None
    if not isinstance(data, dict):
        raise ModelError(f"{file}: expected a mapping")
    data = _dates_as_text(data)
    validate(data, "model", f"models/{folder.name}/model.yaml")
    if data["id"] != folder.name:
        raise ModelError(f"models/{folder.name}/model.yaml: id '{data['id']}' must match the folder name")
    return Model(data["id"], folder, data)


def discover(models_dir: Path = MODELS_DIR, include_dummy: bool = False) -> list[Model]:
    """Every models/<id>/ with a model.yaml, skipping _folders (except _dummy when asked)."""
    found = []
    for folder in sorted(p for p in models_dir.iterdir() if (p / "model.yaml").is_file()):
        if folder.name.startswith("_") and not (include_dummy and folder.name == "_dummy"):
            continue
        found.append(load_model(folder))
    return found


def select(models: list[Model], ids: list[str] | None) -> list[Model]:
    if not ids:
        return models
    known = {m.id: m for m in models}
    missing = [i for i in ids if i not in known]
    if missing:
        raise ModelError(f"Unknown model id(s): {', '.join(missing)}. Known: {', '.join(known)}")
    return [known[i] for i in ids]
