"""FastAPI registry service for agent registration and discovery."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from common.agent import AgentCapability
from a2a.a2a_models import A2AAgentCard
from registry.distributed_registry import AgentDescriptorRecord, DistributedAgentRegistry


class AgentRegistrationRequest(BaseModel):
    name: str = Field(min_length=1)
    description: str = ''
    endpoint: str = ''
    capabilities: list[dict[str, str] | str] = Field(default_factory=list)
    tags: list[str] = Field(default_factory=list)
    healthy: bool = True
    current_load: int = 0
    last_heartbeat: datetime | None = None


class HeartbeatRequest(BaseModel):
    endpoint: str | None = None
    healthy: bool | None = None
    current_load: int | None = None
    last_heartbeat: datetime | None = None


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _capability_to_payload(capability: AgentCapability) -> dict[str, str]:
    return {
        'name': capability.name,
        'description': capability.description,
    }


def _normalize_capabilities(capabilities: list[dict[str, str] | str]) -> list[AgentCapability]:
    normalized: list[AgentCapability] = []
    for capability in capabilities:
        if isinstance(capability, str):
            name = capability.strip()
            if name:
                normalized.append(AgentCapability(name=name, description=''))
            continue
        name = str(capability.get('name') or '').strip()
        if not name:
            continue
        normalized.append(
            AgentCapability(
                name=name,
                description=str(capability.get('description') or ''),
            )
        )
    return normalized


def _record_to_card(record: AgentDescriptorRecord) -> A2AAgentCard:
    last_heartbeat = None
    if record.last_heartbeat:
        try:
            last_heartbeat = datetime.fromisoformat(record.last_heartbeat)
        except ValueError:
            last_heartbeat = None

    return A2AAgentCard(
        name=record.name,
        description=record.description,
        capabilities=[_capability_to_payload(capability) for capability in record.capabilities],
        endpoint=record.endpoint,
        healthy=record.healthy,
        tags=record.tags,
        current_load=record.current_load,
        last_heartbeat=last_heartbeat,
    )


class RegistryService:
    def __init__(self, registry: DistributedAgentRegistry | None = None) -> None:
        self.registry = registry or DistributedAgentRegistry()

    def register(self, payload: AgentRegistrationRequest) -> A2AAgentCard:
        record = AgentDescriptorRecord(
            name=payload.name,
            description=payload.description,
            capabilities=_normalize_capabilities(payload.capabilities),
            tags=list(payload.tags),
            healthy=payload.healthy,
            current_load=max(0, payload.current_load),
            last_heartbeat=(payload.last_heartbeat or _utc_now()).isoformat(),
            endpoint=payload.endpoint,
        )
        self.registry.register(record)
        return _record_to_card(record)

    def heartbeat(self, agent_name: str, payload: HeartbeatRequest) -> A2AAgentCard:
        record = self.registry.heartbeat(
            agent_name,
            endpoint=payload.endpoint,
            timestamp=(payload.last_heartbeat or _utc_now()).isoformat(),
            healthy=payload.healthy,
            current_load=payload.current_load,
        )
        if record is None:
            raise KeyError(agent_name)
        return _record_to_card(record)

    def get(self, agent_name: str) -> A2AAgentCard:
        record = self.registry.get(agent_name)
        if record is None:
            raise KeyError(agent_name)
        return _record_to_card(record)

    def list(self) -> list[A2AAgentCard]:
        return [_record_to_card(record) for record in self.registry.list()]

    def discover(self, *, capability: str | None = None, limit: int = 10) -> list[A2AAgentCard]:
        return [
            _record_to_card(record)
            for record in self.registry.discover(capability_name=capability, limit=limit)
        ]


def create_registry_app(service: RegistryService | None = None) -> FastAPI:
    service = service or RegistryService()
    app = FastAPI(title='Multi-Agent Registry')
    app.state.registry_service = service

    @app.get('/healthz')
    async def healthz() -> dict[str, str]:
        return {'status': 'ok'}

    @app.post('/registry/agents/register')
    async def register_agent(payload: AgentRegistrationRequest) -> dict[str, Any]:
        card = service.register(payload)
        return card.model_dump(mode='json')

    @app.post('/registry/agents/{agent_name}/heartbeat')
    async def heartbeat(agent_name: str, payload: HeartbeatRequest) -> dict[str, Any]:
        try:
            card = service.heartbeat(agent_name, payload)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail='agent not found') from exc
        return card.model_dump(mode='json')

    @app.get('/registry/agents')
    async def list_agents() -> dict[str, Any]:
        cards = service.list()
        return {'agents': [card.model_dump(mode='json') for card in cards], 'count': len(cards)}

    @app.get('/registry/agents/{agent_name}')
    async def get_agent(agent_name: str) -> dict[str, Any]:
        try:
            card = service.get(agent_name)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail='agent not found') from exc
        return card.model_dump(mode='json')

    @app.get('/registry/discover')
    async def discover_agents(capability: str | None = None, limit: int = 10) -> dict[str, Any]:
        cards = service.discover(capability=capability, limit=limit)
        return {
            'agents': [card.model_dump(mode='json') for card in cards],
            'count': len(cards),
            'capability': capability,
            'limit': limit,
        }

    return app
