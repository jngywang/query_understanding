"""QUResult -> Solr template params (must / should). Integration point for the downstream search team.

★ Business logic (all of it must be adapted to your Solr schema / template):
  which labels go to must vs. should, boost weights for expanded titles, etc.
"""

from __future__ import annotations

from qu.schemas import Label, QUResult

# TODO(business): change to the actual Solr field names
FIELD_MAP = {
    Label.TITLE: "job_title",
    Label.LOCATION: "location",
    Label.SALARY: "salary_range",
    Label.OTHERS: "text",
}
MUST_LABELS = {Label.LOCATION}                 # TODO(business)
SHOULD_LABELS = {Label.TITLE, Label.OTHERS, Label.SALARY}
CVR_BOOST, TAXONOMY_BOOST = 1.5, 1.0           # TODO(business)


def to_solr_params(r: QUResult) -> dict:
    must, should = [], []
    for seg in r.task1.segments:
        clause = {"field": FIELD_MAP[seg.label], "value": seg.text}
        (must if seg.label in MUST_LABELS else should).append(clause)
    for t in r.task2.expanded_titles:
        should.append({"field": FIELD_MAP[Label.TITLE], "value": t.title,
                       "boost": CVR_BOOST if t.source == "cvr" else TAXONOMY_BOOST})
    return {"must": must, "should": should, "corrected_query": r.task1.corrected_query}
