"""Model output (TypeScript-style calls) <-> QUOutput.

Expected output, one call per line, each title() immediately followed by its title_expansion():
  title("nurse");
  title_expansion(["registered nurse", "licensed practical nurse"]);
  salary({ amount: 50, currency: "USD", unit: "hour" });
  location("Atlanta, GA");
  other("job");

Parsing is lenient: a call that can't be parsed or has an unknown name is skipped, the rest are kept.
"""

from __future__ import annotations

import logging
import re

import orjson
from pydantic import ValidationError

from qu.schemas import QUOutput, Salary, TitleIntent

log = logging.getLogger(__name__)

_CALL_RE = re.compile(r"^\s*([A-Za-z_]\w*)\s*\((.*)\)\s*;?\s*$", re.MULTILINE)
_BARE_KEY_RE = re.compile(r'([{,]\s*)([A-Za-z_]\w*)\s*:')    # { amount: 50 } -> { "amount": 50 }
_TRAILING_COMMA_RE = re.compile(r",\s*([}\]])")


def _js_literal(arg: str):
    """Parse a JS literal argument (string / array / object with bare keys) via JSON."""
    s = _BARE_KEY_RE.sub(r'\1"\2":', arg.strip())
    s = _TRAILING_COMMA_RE.sub(r"\1", s)
    return orjson.loads(s)


def parse_output(text: str) -> QUOutput:
    out = QUOutput()
    for m in _CALL_RE.finditer(text):
        name, arg = m.group(1), m.group(2)
        try:
            val = _js_literal(arg)
            if name == "title":
                out.titles.append(TitleIntent(title=str(val).strip()))
            elif name == "title_expansion":
                if not out.titles:
                    continue  # expansion with no title before it
                out.titles[-1].expansions.extend(str(v).strip() for v in val if str(v).strip())
            elif name == "salary":
                out.salary.append(Salary.model_validate(val))
            elif name == "location":
                out.location.append(str(val).strip())
            elif name == "other":
                out.other.append(str(val).strip())
            else:
                log.debug("unknown call %s", name)
        except (orjson.JSONDecodeError, ValidationError, TypeError) as e:
            log.debug("skip unparsable call %s(%s): %s", name, arg, e)
    for t in out.titles:  # dedup expansions, drop ones equal to the title itself
        seen, kept = {t.title.lower()}, []
        for e in t.expansions:
            if e.lower() not in seen:
                seen.add(e.lower())
                kept.append(e)
        t.expansions = kept
    return out



def to_ts(o: QUOutput) -> str:
    """QUOutput -> TypeScript-style calls (the completion format used for training labels)."""
    lines = []
    for t in o.titles:
        lines.append(f"title({orjson.dumps(t.title).decode()});")
        lines.append(f"title_expansion([{', '.join(orjson.dumps(e).decode() for e in t.expansions)}]);")
    for s in o.salary:
        d = s.model_dump(exclude_none=True)
        d = {k: (int(v) if isinstance(v, float) and v.is_integer() else v) for k, v in d.items()}
        lines.append("salary({ " + ", ".join(f"{k}: {orjson.dumps(v).decode()}" for k, v in d.items()) + " });")
    for loc in o.location:
        lines.append(f"location({orjson.dumps(loc).decode()});")
    for x in o.other:
        lines.append(f"other({orjson.dumps(x).decode()});")
    return "\n".join(lines)
