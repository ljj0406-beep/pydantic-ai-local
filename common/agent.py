"""Agent abstractions for the framework."""

from __future__ import annotations

import inspect
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Awaitable, Callable

from common.messages import AgentMessage, MessageRole


@dataclass(frozen=True)
class AgentCapability:
    name: str
    description: str


class BaseAgent(ABC):
    name: str
    capabilities: list[AgentCapability] = []

    @abstractmethod
    async def handle(self, message: AgentMessage) -> AgentMessage:
        raise NotImplementedError


@dataclass
class FunctionAgent(BaseAgent):
    name: str
    func: Callable[[str], str | Awaitable[str]]
    description: str = ''
    capabilities: list[AgentCapability] = field(default_factory=list)

    async def handle(self, message: AgentMessage) -> AgentMessage:
        result = self.func(message.content)
        if inspect.isawaitable(result):
            result = await result
        return message.child(
            role=MessageRole.agent,
            sender=self.name,
            content=str(result),
        )
