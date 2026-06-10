"""HTTP client for calling remote Agent services."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

import httpx

from a2a.a2a_adapter import (
    a2a_response_to_agent_message,
    agent_message_to_a2a_message,
)
from common.agent import AgentCapability, BaseAgent
from common.messages import AgentMessage, MessageRole


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass
class RemoteAgentClient:
    endpoint: str
    agent_name: str | None = None
    timeout_seconds: float = 15.0
    headers: dict[str, str] = field(default_factory=dict)

    async def send(self, message: AgentMessage, *, timeout_seconds: float | None = None) -> AgentMessage:
        timeout = timeout_seconds or self.timeout_seconds
        base_url = self.endpoint.rstrip('/')
        a2a_message = agent_message_to_a2a_message(message)
        try:
            async with httpx.AsyncClient(timeout=timeout, headers=self.headers) as client:
                response = await client.post(
                    f'{base_url}/a2a/message',
                    json=a2a_message.model_dump(mode='json'),
                )
                if getattr(response, 'status_code', None) in {404, 405}:
                    return await self._send_legacy_message(client, message, base_url)
                response.raise_for_status()
                payload = response.json()
                return a2a_response_to_agent_message(payload)
        except Exception as exc:
            return message.child(
                sender=self.agent_name or 'remote-agent',
                role=MessageRole.error,
                content=f'remote agent call failed: {exc}',
                metadata={
                    'endpoint': self.endpoint,
                    'error_type': exc.__class__.__name__,
                    'error': str(exc),
                    'timestamp': _utc_now_iso(),
                },
            )

    async def _send_legacy_message(
        self,
        client: httpx.AsyncClient,
        message: AgentMessage,
        base_url: str,
    ) -> AgentMessage:
        response = await client.post(
            f'{base_url}/agent/message',
            json=message.model_dump(mode='json'),
        )
        response.raise_for_status()
        return AgentMessage.model_validate(response.json())

    async def request(self, message: AgentMessage, *, timeout_seconds: float | None = None) -> AgentMessage:
        return await self.send(message, timeout_seconds=timeout_seconds)


@dataclass
class RemoteAgentProxy(BaseAgent):
    name: str
    endpoint: str
    description: str = ''
    capabilities: list[AgentCapability] = field(default_factory=list)
    tags: list[str] = field(default_factory=list)
    healthy: bool = True
    current_load: int = 0
    last_heartbeat: str | None = None
    timeout_seconds: float = 15.0
    headers: dict[str, str] = field(default_factory=dict)

    async def handle(self, message: AgentMessage) -> AgentMessage:
        client = RemoteAgentClient(
            endpoint=self.endpoint,
            agent_name=self.name,
            timeout_seconds=self.timeout_seconds,
            headers=self.headers,
        )
        response = await client.send(message)
        self.last_heartbeat = _utc_now_iso()
        self.healthy = response.role is not MessageRole.error
        return response
