"""Render a QueryContext into chat messages. Training (SFT/distillation) and inference use the same builder so prompts stay identical."""

from __future__ import annotations

from jinja2 import Environment, FileSystemLoader, StrictUndefined

from qu.config import PROJECT_ROOT, Settings
from qu.schemas import ChatMessage, QueryContext


class PromptBuilder:
    def __init__(self, s: Settings):
        self.s = s
        env = Environment(loader=FileSystemLoader(PROJECT_ROOT / s.prompts.dir), undefined=StrictUndefined,
                          trim_blocks=False, keep_trailing_newline=False)
        self.system = env.get_template(s.prompts.system_template).render().strip()
        self.template = env.get_template(s.prompts.template)

    def user_prompt(self, ctx: QueryContext) -> str:
        # ★ Business logic: always 4 slots, "query [own occupation | applied 1 | applied 2 | applied 3]"; missing = empty
        own = [t.title for t in ctx.taxonomy_titles[:1]] or [""]
        cvr = [f"{t.title} ({t.applies})" for t in ctx.cvr_titles]
        cvr += [""] * (self.s.retrieval.top_cvr_k - len(cvr))
        return self.template.render(query=ctx.query, slots=own + cvr).strip()

    def prompt(self, ctx: QueryContext) -> list[ChatMessage]:
        return [ChatMessage(role="system", content=self.system),
                ChatMessage(role="user", content=self.user_prompt(ctx))]
