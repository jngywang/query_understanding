"""Client factories used by stores and bootstrap. Environment-agnostic: they delegate to the backend module named
by `storage.backend` (qu/storage/backends/<name>.py), which holds all endpoint / credential / auth details."""

from __future__ import annotations

import importlib
from types import ModuleType

from qu.config import Settings


def _backend(s: Settings) -> ModuleType:
    name = s.storage.backend
    try:
        return importlib.import_module(f"qu.storage.backends.{name}")
    except ModuleNotFoundError as e:
        if e.name != f"qu.storage.backends.{name}":
            raise  # the backend exists but one of its own imports failed
        raise ValueError(f"unknown storage.backend {name!r}: no module qu/storage/backends/{name}.py") from e


def dynamodb_client(s: Settings):
    return _backend(s).dynamodb_client(s)


def dynamodb_resource(s: Settings):
    return _backend(s).dynamodb_resource(s)


def redis_client(s: Settings):
    return _backend(s).redis_client(s)


def opensearch_client(s: Settings):
    return _backend(s).opensearch_client(s)
