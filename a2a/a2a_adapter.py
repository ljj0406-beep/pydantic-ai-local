"""Adapters between A2A payloads and the internal runtime model."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any

from a2a.a2a_models import A2AResponse, A2AMessage, A2APart, A2ATask
from common.messages import AgentMessage, MessageRole

if TYPE_CHECKING:
    from orchestrator.orchestrator import TaskExecution


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _role_value(role: object) -> str:
    if isinstance(role, MessageRole):
        return role.value
    value = str(role or 'user').strip()
    return value or 'user'


def _message_role(value: str) -> MessageRole:
    try:
        return MessageRole(value)
    except ValueError:
        return MessageRole.user


def _coerce_part(part: Any) -> A2APart | None:
    if isinstance(part, A2APart):
        return part
    if not isinstance(part, dict):
        return None
    content = part.get('content')
    if content is None:
        return None
    return A2APart(type=str(part.get('type') or 'text'), content=str(content))


def _coerce_a2a_message(payload: A2AMessage | dict[str, Any]) -> A2AMessage:
    if isinstance(payload, A2AMessage):
        return payload

    normalized = dict(payload)
    if 'message' in normalized and isinstance(normalized['message'], dict):
        normalized = dict(normalized['message'])

    if 'parts' not in normalized:
        content = normalized.get('content')
        normalized['parts'] = [{'type': 'text', 'content': str(content)}] if content is not None else []

    return A2AMessage.model_validate(normalized)


def parse_message_content(payload: Any) -> str:
    if isinstance(payload, A2AMessage):
        parts = payload.parts
    elif isinstance(payload, dict):
        content = payload.get('content')
        if isinstance(content, str) and content.strip():
            return content.strip()
        parts = payload.get('parts')
    else:
        return ''

    if not isinstance(parts, list):
        return ''

    texts: list[str] = []
    for raw_part in parts:
        part = _coerce_part(raw_part)
        if part is None or part.type != 'text':
            continue
        text = part.content.strip()
        if text:
            texts.append(text)
    return '\n'.join(texts).strip()


def a2a_message_to_agent_message(payload: A2AMessage | dict[str, Any]) -> AgentMessage:
    """Convert an A2A message into the internal AgentMessage protocol."""

    message = _coerce_a2a_message(payload)
    metadata = dict(message.metadata)
    if message.task_id:
        metadata.setdefault('task_id', message.task_id)
    if message.context_id:
        metadata.setdefault('context_id', message.context_id)
    if message.trace_id:
        metadata.setdefault('trace_id', message.trace_id)
    if message.parent_message_id:
        metadata.setdefault('parent_message_id', message.parent_message_id)

    return AgentMessage(
        message_id=message.message_id,
        trace_id=str(message.trace_id or metadata.get('trace_id') or message.context_id or message.task_id or message.message_id),
        parent_message_id=message.parent_message_id or metadata.get('parent_message_id'),
        sender=message.sender or 'user',
        recipient=message.recipient,
        role=_message_role(message.role),
        content=parse_message_content(message),
        metadata=metadata,
    )


def agent_message_to_a2a_message(
    message: AgentMessage,
    *,
    task_id: str | None = None,
    context_id: str | None = None,
) -> A2AMessage:
    """Convert an internal AgentMessage into an A2A message."""

    metadata = dict(message.metadata)
    task_id = task_id or metadata.get('task_id')
    context_id = context_id or metadata.get('context_id') or message.trace_id
    trace_id = metadata.get('trace_id') or message.trace_id
    parent_message_id = metadata.get('parent_message_id') or message.parent_message_id
    metadata.setdefault('trace_id', trace_id)
    if task_id:
        metadata.setdefault('task_id', task_id)
    if context_id:
        metadata.setdefault('context_id', context_id)
    if parent_message_id:
        metadata.setdefault('parent_message_id', parent_message_id)

    return A2AMessage(
        message_id=message.message_id,
        task_id=task_id,
        context_id=context_id,
        sender=message.sender,
        recipient=message.recipient,
        role=_role_value(message.role),
        parts=[A2APart(type='text', content=message.content)],
        metadata=metadata,
        trace_id=trace_id,
        parent_message_id=parent_message_id,
    )


def agent_message_to_a2a_response(
    message: AgentMessage,
    *,
    task_id: str | None = None,
    context_id: str | None = None,
    status: str = 'completed',
    error: str | None = None,
) -> A2AResponse:
    a2a_message = agent_message_to_a2a_message(message, task_id=task_id, context_id=context_id)
    return A2AResponse(
        message=a2a_message,
        status=status,
        error=error,
        task_id=a2a_message.task_id,
        context_id=a2a_message.context_id,
        trace_id=a2a_message.trace_id,
        metadata=dict(a2a_message.metadata),
    )


def a2a_response_to_agent_message(payload: A2AResponse | dict[str, Any]) -> AgentMessage:
    response = payload if isinstance(payload, A2AResponse) else A2AResponse.model_validate(payload)
    message = a2a_message_to_agent_message(response.message)
    if response.status == 'failed' and message.role is not MessageRole.error:
        message = message.model_copy(update={'role': MessageRole.error})
    if response.error:
        message.metadata.setdefault('response_error', response.error)
    message.metadata.setdefault('response_status', response.status)
    if response.task_id:
        message.metadata.setdefault('task_id', response.task_id)
    if response.context_id:
        message.metadata.setdefault('context_id', response.context_id)
    if response.trace_id:
        message.metadata.setdefault('trace_id', response.trace_id)
    return message


def task_execution_to_a2a_task(
    task_id: str,
    execution: 'TaskExecution',
    *,
    context_id: str | None = None,
    input_message: AgentMessage | None = None,
    created_at: datetime | str | None = None,
    updated_at: datetime | str | None = None,
    error: str | None = None,
) -> A2ATask:
    """Build an A2A task view from an internal task execution."""

    resolved_context_id = context_id or execution.trace_id
    messages: list[A2AMessage] = []
    if input_message is not None:
        messages.append(agent_message_to_a2a_message(input_message, task_id=task_id, context_id=resolved_context_id))
    messages.extend(
        agent_message_to_a2a_message(message, task_id=task_id, context_id=resolved_context_id)
        for message in execution.agent_messages
    )

    result = agent_message_to_a2a_message(
        execution.final_message,
        task_id=task_id,
        context_id=resolved_context_id,
    )

    def parse_time(value: datetime | str | None) -> datetime:
        if isinstance(value, datetime):
            return value
        if isinstance(value, str) and value:
            try:
                return datetime.fromisoformat(value)
            except ValueError:
                return _utc_now()
        return _utc_now()

    return A2ATask(
        task_id=task_id,
        context_id=resolved_context_id,
        status=execution.status,
        messages=messages,
        result=result,
        error=error,
        trace_id=execution.trace_id,
        created_at=parse_time(created_at),
        updated_at=parse_time(updated_at),
    )
