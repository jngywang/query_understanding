"""O*NET database -> flat taxonomy jsonl (the input of `qu ingest taxonomy`).

Source: the O*NET database, text version (https://www.onetcenter.org/database.html, release 31.0 at time of writing),
extracted into one folder. Three files are read, columns located by header name:
  onet310.txt                    O*NET-SOC Code, Title, ...                         one row per occupation (~1000)
  Sample of Reported Titles.txt  O*NET-SOC Code, Reported Job Title                 ~10 titles workers use -> aliases
  Alternate Titles.txt           O*NET-SOC Code, Alternate Title, Short Title, ...  many more titles + abbreviations
                                                                                     (RN, LPN, ...) -> aliases
Tab-separated; a .csv export of the same files is accepted too. Aliases are merged case-insensitively, in that order.

Output, one doc per occupation (flat: no parent / level):
  {"title_id": "29-1141.00", "title": "Registered Nurses", "aliases": ["Staff Nurse", ...]}
The SOC major group is not stored: it is the first two digits of `title_id` (see soc_major_group).
"""

from __future__ import annotations

import csv
from pathlib import Path

from qu.common.io import write_jsonl

CODE, TITLE, REPORTED = "O*NET-SOC Code", "Title", "Reported Job Title"
ALTERNATE, SHORT = "Alternate Title", "Short Title"
OCCUPATIONS, REPORTED_TITLES, ALTERNATE_TITLES = "onet310", "Sample of Reported Titles", "Alternate Titles"
# alias source file -> its alias columns
ALIAS_SOURCES = ((REPORTED_TITLES, (REPORTED,)), (ALTERNATE_TITLES, (ALTERNATE, SHORT)))
_EMPTY = {"", "n/a"}  # Short Title is "n/a" when an alternate title has no abbreviation

# The 23 SOC 2018 major groups (O*NET-SOC 2019 uses the same), as the first two digits of an O*NET code.
# A tuple, not a set: build_teacher iterates it, and a fixed order keeps sampling reproducible.
SOC_MAJOR_GROUPS = ("11", "13", "15", "17", "19", "21", "23", "25", "27", "29", "31", "33",
                    "35", "37", "39", "41", "43", "45", "47", "49", "51", "53", "55")


def _read(onet_dir: Path, name: str) -> list[dict]:
    for ext, delim in ((".txt", "\t"), (".csv", ",")):
        p = onet_dir / f"{name}{ext}"
        if p.exists():
            with p.open(encoding="utf-8-sig", newline="") as f:
                return list(csv.DictReader(f, delimiter=delim))
    raise FileNotFoundError(f"{onet_dir}/{name}.txt (or .csv) not found -- extract the O*NET text database there")


def _col(rows: list[dict], col: str, name: str) -> None:
    if rows and col not in rows[0]:
        raise ValueError(f"{name}: no column {col!r}; columns are {list(rows[0])}")


def soc_major_group(code: str) -> str:
    """First two digits of an O*NET code; raises if they are not one of the 23 SOC major groups."""
    if code[:2] not in SOC_MAJOR_GROUPS:
        raise ValueError(f"unknown SOC major group in O*NET-SOC code {code!r}")
    return code[:2]


def run(onet_dir: str, out_path: str) -> dict[str, int]:
    d = Path(onet_dir)
    occ = _read(d, OCCUPATIONS)
    for c in (CODE, TITLE):
        _col(occ, c, OCCUPATIONS)

    docs: dict[str, dict] = {}
    seen: dict[str, set[str]] = {}  # code -> lowercased title + aliases, for dedup
    for r in occ:
        code, title = r[CODE].strip(), r[TITLE].strip()
        soc_major_group(code)  # raises on an unknown SOC major group
        docs[code] = {"title_id": code, "title": title, "aliases": []}
        seen[code] = {title.lower()}

    for name, cols in ALIAS_SOURCES:
        rows = _read(d, name)
        for c in (CODE, *cols):
            _col(rows, c, name)
        for r in rows:
            code = r[CODE].strip()
            if code not in docs:
                continue
            for c in cols:
                alias = r[c].strip()
                if alias.lower() not in _EMPTY and alias.lower() not in seen[code]:
                    seen[code].add(alias.lower())
                    docs[code]["aliases"].append(alias)

    n = write_jsonl(out_path, list(docs.values()))
    return {"occupations": n, "with_aliases": sum(bool(x["aliases"]) for x in docs.values())}
