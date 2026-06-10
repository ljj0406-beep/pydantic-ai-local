"""Adapter for normal HTTP JSON requests.

This layer converts external user-facing request payloads into the internal
``AgentMessage`` model. It deliberately avoids any A2A naming.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any
from uuid import uuid4

from common.messages import AgentMessage, MessageRole


def _payload_dict(payload: Any) -> dict[str, Any]:
    if isinstance(payload, Mapping):
        return dict(payload)
    if hasattr(payload, 'model_dump'):
        return dict(payload.model_dump(mode='python', exclude_none=True))
    if hasattr(payload, '__dict__'):
        return {
            key: value
            for key, value in vars(payload).items()
            if not key.startswith('_')
        }
    raise TypeError(f'unsupported request payload type: {type(payload)!r}')


def _normalize_agents(agents: Any) -> list[str]:
    if not isinstance(agents, list):
        return []
    return [
        str(item).strip()
        for item in agents
        if str(item).strip()
    ]


def parse_user_request_to_agent_message(payload: Any) -> AgentMessage:
    """Convert a normal HTTP JSON payload into the internal AgentMessage."""

    data = _payload_dict(payload)
    content = str(data.get('content') or '').strip()
    if not content:
        raise ValueError('content is required')

    metadata = dict(data.get('metadata') or {})
    capability = str(data.get('capability') or data.get('capability_name') or '').strip()
    context_id = str(data.get('context_id') or '').strip()
    task_id = str(data.get('task_id') or '').strip()
    recipient = str(data.get('recipient') or '').strip()
    agents = _normalize_agents(data.get('agents'))

    if capability:
        metadata.setdefault('capability', capability)
    if context_id:
        metadata.setdefault('context_id', context_id)
    if task_id:
        metadata.setdefault('task_id', task_id)
    if agents:
        metadata.setdefault('agents', agents)
    if recipient:
        metadata.setdefault('recipient', recipient)

    trace_id = str(data.get('trace_id') or metadata.get('trace_id') or context_id or uuid4().hex)
    message_id = str(data.get('message_id') or uuid4().hex)

    if not recipient and len(agents) == 1:
        recipient = agents[0]

    return AgentMessage(
        message_id=message_id,
        trace_id=trace_id,
        parent_message_id=None,
        sender=str(data.get('sender') or 'user'),
        recipient=recipient or None,
        role=MessageRole.user,
        content=content,
        metadata=metadata,
    )
