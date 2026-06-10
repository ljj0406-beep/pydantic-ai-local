"""Message protocol for multi-agent communication."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any
from uuid import uuid4

from pydantic import BaseModel, Field


class MessageRole(str, Enum):
    user = 'user'
    agent = 'agent'
    tool = 'tool'
    system = 'system'
    error = 'error'


def new_trace_id() -> str:
    return uuid4().hex


def new_message_id() -> str:
    return uuid4().hex


class AgentMessage(BaseModel):
    message_id: str = Field(default_factory=new_message_id)
    trace_id: str = Field(default_factory=new_trace_id)
    parent_message_id: str | None = None
    sender: str = 'user'
    recipient: str | None = None
    role: MessageRole = MessageRole.user
    content: str
    metadata: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

    @classmethod
    def user(cls, content: str, *, sender: str = 'user', recipient: str | None = None) -> 'AgentMessage':
        return cls(sender=sender, recipient=recipient, role=MessageRole.user, content=content)

    def child(
        self,
        *,
        sender: str,
        content: str,
        role: MessageRole = MessageRole.agent,
        recipient: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> 'AgentMessage':
        payload = {
            'trace_id': self.trace_id,
            'parent_message_id': self.message_id,
            'sender': sender,
            'recipient': recipient,
            'role': role,
            'content': content,
            'metadata': metadata or {},
        }
        return AgentMessage(**payload)
