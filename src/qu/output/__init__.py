"""Post-processing of model output, shared by dev (teacher generate, eval, data building) and production (QUService):
parse the TypeScript-style text into QUOutput, then guardrail the title expansions."""

from qu.output.guardrail import Guardrail
from qu.output.parser import parse_output, to_ts

__all__ = ["Guardrail", "parse_output", "to_ts"]
