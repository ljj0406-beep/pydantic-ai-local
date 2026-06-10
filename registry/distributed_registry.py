"""Distributed agent registry for transport-facing control planes."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

from common.agent import AgentCapability


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass
class AgentDescriptorRecord:
    name: str
    description: str = ''
    capabilities: list[AgentCapability] = field(default_factory=list)
    tags: list[str] = field(default_factory=list)
    healthy: bool = True
    current_load: int = 0
    last_heartbeat: str = field(default_factory=_utc_now_iso)
    endpoint: str = ''
    registered_at: str = field(default_factory=_utc_now_iso)

    def to_payload(self) -> dict[str, Any]:
        return {
            'name': self.name,
            'description': self.description,
            'capabilities': [
                {
                    'name': capability.name,
                    'description': capability.description,
                }
                for capability in self.capabilities
            ],
            'tags': self.tags,
            'healthy': self.healthy,
            'current_load': self.current_load,
            'last_heartbeat': self.last_heartbeat,
            'endpoint': self.endpoint,
            'registered_at': self.registered_at,
        }

    def update_heartbeat(self, *, timestamp: str | None = None, healthy: bool | None = None, current_load: int | None = None) -> None:
        self.last_heartbeat = timestamp or _utc_now_iso()
        if healthy is not None:
            self.healthy = healthy
        if current_load is not None:
            self.current_load = max(0, current_load)


class DistributedAgentRegistry:
    def __init__(self, *, heartbeat_timeout_seconds: int = 120) -> None:
        self._agents: dict[str, AgentDescriptorRecord] = {}
        self._heartbeat_timeout_seconds = max(1, heartbeat_timeout_seconds)

    def _parse_time(self, value: str) -> datetime | None:
        try:
            return datetime.fromisoformat(value)
        except ValueError:
            return None

    def _is_stale(self, record: AgentDescriptorRecord) -> bool:
        last_seen = self._parse_time(record.last_heartbeat)
        if last_seen is None:
            return True
        age_seconds = (datetime.now(timezone.utc) - last_seen).total_seconds()
        return age_seconds > self._heartbeat_timeout_seconds

    def refresh_health(self, agent_name: str | None = None) -> None:
        if agent_name is not None:
            record = self._agents.get(agent_name)
            if record is not None and self._is_stale(record):
                record.healthy = False
            return

        for record in self._agents.values():
            if self._is_stale(record):
                record.healthy = False

    def register(self, descriptor: AgentDescriptorRecord) -> AgentDescriptorRecord:
        descriptor.registered_at = _utc_now_iso()
        descriptor.last_heartbeat = descriptor.last_heartbeat or descriptor.registered_at
        self._agents[descriptor.name] = descriptor
        return descriptor

    def heartbeat(
        self,
        agent_name: str,
        *,
        endpoint: str | None = None,
        timestamp: str | None = None,
        healthy: bool | None = None,
        current_load: int | None = None,
    ) -> AgentDescriptorRecord | None:
        record = self._agents.get(agent_name)
        if record is None:
            return None
        if endpoint is not None:
            record.endpoint = endpoint
        record.update_heartbeat(timestamp=timestamp, healthy=healthy, current_load=current_load)
        return record

    def get(self, agent_name: str) -> AgentDescriptorRecord | None:
        self.refresh_health(agent_name)
        return self._agents.get(agent_name)

    def list(self, *, include_unhealthy: bool = True) -> list[AgentDescriptorRecord]:
        self.refresh_health()
        records = list(self._agents.values())
        if include_unhealthy:
            return records
        return [record for record in records if record.healthy]

    def discover(
        self,
        *,
        capability_name: str | None = None,
        query: str | None = None,
        limit: int = 10,
        include_unhealthy: bool = False,
    ) -> list[AgentDescriptorRecord]:
        self.refresh_health()
        capability_name = (capability_name or '').strip()
        query = (query or '').strip().lower()
        ranked: list[tuple[float, AgentDescriptorRecord]] = []
        for record in self._agents.values():
            if not include_unhealthy and not record.healthy:
                continue
            score = 0.0
            if capability_name:
                if any(capability.name == capability_name for capability in record.capabilities):
                    score += 10.0
                else:
                    continue
            if query:
                haystack = ' '.join(
                    [
                        record.name,
                        record.description,
                        ' '.join(record.tags),
                        ' '.join(capability.name for capability in record.capabilities),
                        ' '.join(capability.description for capability in record.capabilities),
                    ]
                ).lower()
                if query in haystack:
                    score += 5.0
                else:
                    token_score = sum(1.0 for token in query.split() if token and token in haystack)
                    score += token_score
            ranked.append((score, record))
        ranked.sort(key=lambda item: (-item[0], item[1].name))
        return [record for score, record in ranked if score > 0 or not (capability_name or query)][: max(0, limit)]
