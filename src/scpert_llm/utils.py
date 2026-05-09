from __future__ import annotations

import importlib
import json
from pathlib import Path
from typing import Iterable, Iterator, Sequence, TypeVar

T = TypeVar("T")


def ensure_dir(path: str | Path) -> Path:
    target = Path(path)
    target.mkdir(parents=True, exist_ok=True)
    return target


def ensure_parent(path: str | Path) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    return target


def write_json(payload: dict, path: str | Path) -> None:
    target = ensure_parent(path)
    target.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def load_module(name: str):
    try:
        return importlib.import_module(name)
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            f"Missing dependency `{name}`. Install project dependencies first, for example: "
            f"`pip install -e .` or `conda env create -f environment.yml`."
        ) from exc


def batched(values: Sequence[T], batch_size: int) -> Iterator[Sequence[T]]:
    for start in range(0, len(values), batch_size):
        yield values[start : start + batch_size]


def first_present(candidates: Iterable[str], available: Iterable[str]) -> str | None:
    available_set = set(available)
    for candidate in candidates:
        if candidate in available_set:
            return candidate
    return None
