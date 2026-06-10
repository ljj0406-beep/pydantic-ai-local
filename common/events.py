"""Trace and streaming events for multi-agent execution."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from common.messages import AgentMessage


@dataclass(frozen=True)
class TraceEvent:
    event_type: str
    trace_id: str
    sequence: int
    agent_name: str
    message: AgentMessage
    status: str = 'running'
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_payload(self) -> dict[str, Any]:
        return {
            'event_type': self.event_type,
            'trace_id': self.trace_id,
            'sequence': self.sequence,
            'agent_name': self.agent_name,
            'status': self.status,
            'message': self.message.model_dump(mode='json'),
            'metadata': self.metadata,
        }
