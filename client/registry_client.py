"""HTTP client for the Registry service."""

from __future__ import annotations

from dataclasses import dataclass

import httpx

from a2a.a2a_models import A2AAgentCard


@dataclass
class RegistryClient:
    base_url: str
    timeout_seconds: float = 5.0

    async def discover(self, *, capability: str | None = None, limit: int = 10) -> list[A2AAgentCard]:
        params: dict[str, str | int] = {'limit': limit}
        if capability:
            params['capability'] = capability
        async with httpx.AsyncClient(timeout=self.timeout_seconds) as client:
            response = await client.get(f"{self.base_url.rstrip('/')}/registry/discover", params=params)
            response.raise_for_status()
            payload = response.json()
        return [
            A2AAgentCard.model_validate(item)
            for item in payload.get('agents', [])
        ]

    async def list_agents(self) -> list[A2AAgentCard]:
        async with httpx.AsyncClient(timeout=self.timeout_seconds) as client:
            response = await client.get(f"{self.base_url.rstrip('/')}/registry/agents")
            response.raise_for_status()
            payload = response.json()
        return [
            A2AAgentCard.model_validate(item)
            for item in payload.get('agents', [])
        ]
