"""In-memory message bus."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable

from common.messages import AgentMessage

MessageHandler = Callable[[AgentMessage], Awaitable[AgentMessage]]


class MessageBusError(RuntimeError):
    pass


class AgentTimeoutError(MessageBusError):
    pass


class InMemoryMessageBus:
    def __init__(self) -> None:
        self._handlers: dict[str, MessageHandler] = {}
        self._lock = asyncio.Lock()

    def bind(self, agent_name: str, handler: MessageHandler) -> None:
        self._handlers[agent_name] = handler

    async def subscribe(self, agent_name: str, handler: MessageHandler) -> None:
        async with self._lock:
            self.bind(agent_name, handler)

    async def publish(self, message: AgentMessage) -> None:
        if not message.recipient:
            raise MessageBusError('message.recipient is required')
        await self.request(message)

    async def request(self, message: AgentMessage, timeout_seconds: float | None = None) -> AgentMessage:
        if not message.recipient:
            raise MessageBusError('message.recipient is required')
        handler = self._handlers.get(message.recipient)
        if handler is None:
            raise KeyError(f'No agent subscribed for {message.recipient}')
        if timeout_seconds is None:
            return await handler(message)

        try:
            return await asyncio.wait_for(handler(message), timeout=timeout_seconds)
        except asyncio.TimeoutError as exc:
            raise AgentTimeoutError(
                f'message to {message.recipient} timed out after {timeout_seconds} seconds'
            ) from exc
