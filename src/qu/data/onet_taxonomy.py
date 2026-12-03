"""O*NET database -> flat taxonomy jsonl (the input of `qu ingest taxonomy`).

Source: the O*NET database, text version (https://www.onetcenter.org/database.html, release 31.0 at time of writing),
extracted into one folder. Two files are read, columns located by header name:
  Occupation Data.txt              O*NET-SOC Code, Title, ...          one row per occupation (~1000)
  Sample of Reported Titles.txt    O*NET-SOC Code, Reported Job Title  titles workers actually use -> aliases
Tab-separated; a .csv export of the same files is accepted too.

Output, one doc per occupation (flat: no parent / level):
  {"title_id": "29-1141.00", "title": "Registered Nurses", "aliases": ["Staff Nurse", ...],
   "category": "Healthcare Practitioners and Technical"}
category = the SOC major group, from the first two digits of the code.
"""

from __future__ import annotations

import csv
from pathlib import Path

from qu.common.io import write_jsonl

CODE, TITLE, REPORTED = "O*NET-SOC Code", "Title", "Reported Job Title"
OCCUPATIONS, REPORTED_TITLES = "Occupation Data", "Sample of Reported Titles"

# SOC 2018 major groups (O*NET-SOC 2019 uses the same 23)
SOC_MAJOR_GROUPS = {
    "11": "Management",
    "13": "Business and Financial Operations",
    "15": "Computer and Mathematical",
    "17": "Architecture and Engineering",
    "19": "Life, Physical, and Social Science",
    "21": "Community and Social Service",
    "23": "Legal",
    "25": "Educational Instruction and Library",
    "27": "Arts, Design, Entertainment, Sports, and Media",
    "29": "Healthcare Practitioners and Technical",
    "31": "Healthcare Support",
    "33": "Protective Service",
    "35": "Food Preparation and Serving Related",
    "37": "Building and Grounds Cleaning and Maintenance",
    "39": "Personal Care and Service",
    "41": "Sales and Related",
    "43": "Office and Administrative Support",
    "45": "Farming, Fishing, and Forestry",
    "47": "Construction and Extraction",
    "49": "Installation, Maintenance, and Repair",
    "51": "Production",
    "53": "Transportation and Material Moving",
    "55": "Military Specific",
}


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


def category(code: str) -> str:
    try:
        return SOC_MAJOR_GROUPS[code[:2]]
    except KeyError:
        raise ValueError(f"unknown SOC major group in O*NET-SOC code {code!r}") from None


def run(onet_dir: str, out_path: str) -> dict[str, int]:
    d = Path(onet_dir)
    occ, rep = _read(d, OCCUPATIONS), _read(d, REPORTED_TITLES)
    for rows, name, cols in ((occ, OCCUPATIONS, (CODE, TITLE)), (rep, REPORTED_TITLES, (CODE, REPORTED))):
        for c in cols:
            _col(rows, c, name)

    docs: dict[str, dict] = {}
    for r in occ:
        code, title = r[CODE].strip(), r[TITLE].strip()
        docs[code] = {"title_id": code, "title": title, "aliases": [], "category": category(code)}
    for r in rep:
        doc = docs.get(r[CODE].strip())
        alias = r[REPORTED].strip()
        if doc is None or not alias:
            continue
        seen = {doc["title"].lower(), *(a.lower() for a in doc["aliases"])}
        if alias.lower() not in seen:
            doc["aliases"].append(alias)

    n = write_jsonl(out_path, list(docs.values()))
    return {"occupations": n, "with_aliases": sum(bool(x["aliases"]) for x in docs.values())}
