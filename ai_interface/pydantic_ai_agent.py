"""Adapter for pydantic-ai Agent objects."""

from __future__ import annotations

import inspect
import json
from dataclasses import dataclass, field
from typing import Any, Callable

from common.agent import AgentCapability, BaseAgent
from common.messages import AgentMessage, MessageRole


def _unwrap_output(result: Any) -> Any:
    if hasattr(result, 'output'):
        return result.output
    if hasattr(result, 'data'):
        return result.data
    return result


def _format_output(output: Any) -> str:
    if isinstance(output, str):
        return output
    if hasattr(output, 'model_dump'):
        try:
            payload = output.model_dump(mode='json')
        except TypeError:
            payload = output.model_dump()
        return json.dumps(payload, ensure_ascii=False)
    if isinstance(output, (dict, list, tuple)):
        return json.dumps(output, ensure_ascii=False)
    return str(output)


def _extract_metadata(result: Any) -> dict[str, Any]:
    metadata: dict[str, Any] = {'adapter': 'pydantic_ai'}
    for attr in ('run_id', 'usage'):
        value = getattr(result, attr, None)
        if value is not None:
            metadata[attr] = value if isinstance(value, (str, int, float, bool, dict, list)) else str(value)
    return metadata


@dataclass
class PydanticAIAgent(BaseAgent):
    name: str
    agent: Any
    description: str = ''
    capabilities: list[AgentCapability] = field(default_factory=list)
    deps: Any = None
    fallback_output_factory: Callable[[AgentMessage, Exception], Any] | None = None

    async def handle(self, message: AgentMessage) -> AgentMessage:
        try:
            if hasattr(self.agent, 'run'):
                result = self.agent.run(message.content, deps=self.deps)
                if inspect.isawaitable(result):
                    result = await result
            elif hasattr(self.agent, 'run_sync'):
                result = self.agent.run_sync(message.content, deps=self.deps)
            else:
                raise TypeError('agent must provide run() or run_sync()')

            output = _unwrap_output(result)
            return message.child(
                role=MessageRole.agent,
                sender=self.name,
                content=_format_output(output),
                metadata=_extract_metadata(result),
            )
        except Exception as exc:
            if self.fallback_output_factory is None:
                raise
            output = self.fallback_output_factory(message, exc)
            metadata = {
                'adapter': 'pydantic_ai',
                'fallback_used': True,
                'fallback_reason': str(exc),
                'fallback_error_type': exc.__class__.__name__,
            }
            return message.child(
                role=MessageRole.agent,
                sender=self.name,
                content=_format_output(output),
                metadata=metadata,
            )
