from __future__ import annotations

from collections.abc import Iterable, Iterator
from pathlib import Path

import orjson


def read_jsonl(path: str | Path) -> Iterator[dict]:
    with open(path, "rb") as f:
        for line in f:
            if line.strip():
                yield orjson.loads(line)


def iter_parquet(path: str | Path) -> Iterator[dict]:
    """Stream rows from a parquet file or a directory of part files; only one record batch is in memory at a time."""
    import pyarrow.dataset as ds

    for b in ds.dataset(str(path), format="parquet").to_batches():
        yield from b.to_pylist()


def write_jsonl(path: str | Path, rows: Iterable[dict], append: bool = False) -> int:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(path, "ab" if append else "wb") as f:
        for r in rows:
            f.write(orjson.dumps(r) + b"\n")
            n += 1
    return n


def batched(it: Iterable, n: int) -> Iterator[list]:
    buf: list = []
    for x in it:
        buf.append(x)
        if len(buf) == n:
            yield buf
            buf = []
    if buf:
        yield buf
