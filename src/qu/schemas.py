"""Data structures shared across the system: context, outputs of both tasks, cache item, training examples.

The output format is the JSON the model generates, what the cache stores, and what the downstream Solr template consumes.
"""

from __future__ import annotations

from enum import Enum
from typing import Literal

from pydantic import BaseModel, Field, model_validator


class Label(str, Enum):
    TITLE = "title"
    LOCATION = "location"
    SALARY = "salary"
    OTHERS = "others"


class TaskName(str, Enum):
    TASK1 = "task1"   # misspell + segmentation + labeling
    TASK2 = "task2"   # title expansion


# ---------------- Context (fetched once per query, used by both task prompts) ----------------
class CvrTitle(BaseModel):
    title: str
    cvr: float
    clicks: int = 0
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


# ---------------- Task 1 output ----------------
class Segment(BaseModel):
    text: str
    label: Label


class Task1Output(BaseModel):
    corrected_query: str
    segments: list[Segment]

    @model_validator(mode="after")
    def _segments_cover_query(self):
        # Loose check: segments concatenated in order should equal corrected_query (ignoring whitespace)
        joined = "".join(s.text for s in self.segments).replace(" ", "").lower()
        if joined != self.corrected_query.replace(" ", "").lower():
            raise ValueError("segments do not cover corrected_query")
        return self


# ---------------- Task 2 output ----------------
class ExpandedTitle(BaseModel):
    title: str
    source: Literal["cvr", "taxonomy"]


class Task2Output(BaseModel):
    expanded_titles: list[ExpandedTitle]


# ---------------- Final result / cache item ----------------
class QUResult(BaseModel):
    query: str
    query_norm: str
    task1: Task1Output
    task2: Task2Output
    model_version: str
    source: Literal["redis", "dynamodb", "model"] = "model"


# ---------------- Training example (chat-format jsonl) ----------------
class ChatMessage(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str


class SFTExample(BaseModel):
    id: str
    task: TaskName
    messages: list[ChatMessage]
    meta: dict = Field(default_factory=dict)
