"""Render a QueryContext into chat messages for both tasks. Training (SFT/distillation) and inference use the same builder so prompts stay identical."""

from __future__ import annotations

from jinja2 import Environment, FileSystemLoader, StrictUndefined

from qu.config import PROJECT_ROOT, Settings
from qu.schemas import ChatMessage, QueryContext, TaskName


class PromptBuilder:
    def __init__(self, s: Settings):
        self.s = s
        env = Environment(loader=FileSystemLoader(PROJECT_ROOT / s.prompts.dir), undefined=StrictUndefined,
                          trim_blocks=False, keep_trailing_newline=False)
        self.system = env.get_template(s.prompts.system_template).render().strip()
        self.templates = {
            TaskName.TASK1: env.get_template(s.prompts.task1_template),
            TaskName.TASK2: env.get_template(s.prompts.task2_template),
        }

    def user_prompt(self, task: TaskName, ctx: QueryContext) -> str:
        return self.templates[task].render(
            query=ctx.query,
            labels=self.s.labels,
            cvr_titles=ctx.cvr_titles,
            taxonomy_titles=ctx.taxonomy_titles,
        ).strip()

    def messages(self, task: TaskName, ctx: QueryContext, answer: str | None = None) -> list[ChatMessage]:
        msgs = [ChatMessage(role="system", content=self.system),
                ChatMessage(role="user", content=self.user_prompt(task, ctx))]
        if answer is not None:
            msgs.append(ChatMessage(role="assistant", content=answer))
        return msgs
