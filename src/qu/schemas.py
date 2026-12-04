"""Data structures shared across the system: context, model output, cache item, training examples.

The model generates TypeScript-style calls (see configs/prompts/qu.j2); parser.py turns them into QUOutput,
which is what the cache stores and what QUService returns to downstream.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


# ---------------- Context (fetched once per query: top CVR + taxonomy titles) ----------------
class CvrTitle(BaseModel):
    title: str                         # O*NET occupation
    applies: int = 0


class TaxonomyTitle(BaseModel):
    title_id: str
    title: str
    score: float = 0.0
    category: str | None = None


class QueryContext(BaseModel):
    query: str
    query_norm: str
    cvr_titles: list[CvrTitle] = Field(default_factory=list)
    taxonomy_titles: list[TaxonomyTitle] = Field(default_factory=list)

    def without_cvr(self) -> QueryContext:
        return self.model_copy(update={"cvr_titles": []})


# ---------------- Model output ----------------
class TitleIntent(BaseModel):
    title: str                                             # title segment from the query (spelling corrected)
    expansions: list[str] = Field(default_factory=list)    # title_expansion written right after this title


class Salary(BaseModel):
    model_config = ConfigDict(extra="allow")               # keep any extra keys the model emits
    amount: float | None = None
    min: float | None = None
    max: float | None = None
    currency: str | None = None
    unit: str | None = None                                # hour / year / month ...


class QUOutput(BaseModel):
    titles: list[TitleIntent] = Field(default_factory=list)
    salary: list[Salary] = Field(default_factory=list)
    location: list[str] = Field(default_factory=list)
    other: list[str] = Field(default_factory=list)          # filler spans to delete from the query ("jobs", "hiring now")


# ---------------- Final result / cache item ----------------
class QUResult(BaseModel):
    query: str
    query_norm: str
    output: QUOutput
    model_version: str
    source: Literal["redis", "dynamodb", "model"] = "model"


# ---------------- Training example (prompt / completion jsonl) ----------------
class ChatMessage(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str


class SFTExample(BaseModel):
    id: str
    prompt: list[ChatMessage]          # system + user (context + query)
    completion: list[ChatMessage]      # one assistant message: the TypeScript-style calls
    meta: dict = Field(default_factory=dict)
