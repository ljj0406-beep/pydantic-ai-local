"""A2A-facing protocol models.

A2A is used only at Agent-to-Agent HTTP boundaries. User-facing HTTP JSON is
converted by ``request_adapter`` into the internal ``AgentMessage`` model.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field


def new_task_id() -> str:
    return uuid4().hex


def new_context_id() -> str:
    return uuid4().hex


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


class A2APart(BaseModel):
    model_config = ConfigDict(extra='allow')

    type: str = 'text'
    content: str


class A2AMessage(BaseModel):
    model_config = ConfigDict(extra='allow')

    message_id: str = Field(default_factory=lambda: uuid4().hex)
    task_id: str | None = None
    context_id: str | None = None
    sender: str = 'user'
    recipient: str | None = None
    role: str = 'user'
    parts: list[A2APart] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)
    trace_id: str | None = None
    parent_message_id: str | None = None

    @property
    def content(self) -> str:
        return '\n'.join(part.content for part in self.parts if part.type == 'text').strip()


class A2AResponse(BaseModel):
    model_config = ConfigDict(extra='allow')

    message: A2AMessage
    status: str = 'completed'
    error: str | None = None
    task_id: str | None = None
    context_id: str | None = None
    trace_id: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class A2ATask(BaseModel):
    model_config = ConfigDict(extra='allow')

    task_id: str = Field(default_factory=new_task_id)
    context_id: str = Field(default_factory=new_context_id)
    status: str = 'pending'
    messages: list[A2AMessage] = Field(default_factory=list)
    result: A2AMessage | None = None
    error: str | None = None
    trace_id: str | None = None
    created_at: datetime = Field(default_factory=utc_now)
    updated_at: datetime = Field(default_factory=utc_now)


class A2AAgentCard(BaseModel):
    model_config = ConfigDict(extra='allow')

    name: str
    description: str = ''
    capabilities: list[dict[str, str]] = Field(default_factory=list)
    endpoint: str = ''
    healthy: bool = True
    tags: list[str] = Field(default_factory=list)
    current_load: int = 0
    last_heartbeat: datetime | None = None
