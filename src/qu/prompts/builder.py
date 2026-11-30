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
        return self.template.render(
            query=ctx.query,
            cvr_titles=ctx.cvr_titles,
            taxonomy_titles=ctx.taxonomy_titles,
        ).strip()

    def prompt(self, ctx: QueryContext) -> list[ChatMessage]:
        return [ChatMessage(role="system", content=self.system),
                ChatMessage(role="user", content=self.user_prompt(ctx))]
