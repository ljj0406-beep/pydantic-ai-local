"""Task and trace persistence for the multi-agent framework."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
import os
from typing import Any, Protocol

from a2a.a2a_adapter import task_execution_to_a2a_task
from common.messages import AgentMessage
from orchestrator.orchestrator import TaskExecution


DEFAULT_TASK_STORE_BACKEND = os.getenv('MULTI_AGENT_TASK_STORE_BACKEND', 'auto')
DEFAULT_REDIS_URL = os.getenv('MULTI_AGENT_REDIS_URL', 'redis://127.0.0.1:6379/0')
DEFAULT_REDIS_KEY_PREFIX = os.getenv('MULTI_AGENT_REDIS_KEY_PREFIX', 'multi_agent_framework')
DEFAULT_REDIS_RECENT_LIMIT = int(os.getenv('MULTI_AGENT_REDIS_RECENT_LIMIT', '200'))


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass(frozen=True)
class TaskRecord:
    task_id: str
    content: str
    agents: list[str]
    trace_id: str
    status: str
    execution: TaskExecution
    created_at: str
    context_id: str | None = None
    input: str | None = None
    updated_at: str | None = None
    steps: list[dict[str, Any]] = field(default_factory=list)
    final_result: dict[str, Any] | None = None
    error: str | None = None

    def to_payload(self) -> dict[str, Any]:
        return {
            'task_id': self.task_id,
            'content': self.content,
            'agents': self.agents,
            'trace_id': self.trace_id,
            'status': self.status,
            'created_at': self.created_at,
            'updated_at': self.updated_at or self.created_at,
            'context_id': self.context_id,
            'input': self.input or self.content,
            'steps': self.steps,
            'final_result': self.final_result
            or self.execution.final_message.model_dump(mode='json'),
            'error': self.error,
            'execution': {
                'trace_id': self.execution.trace_id,
                'status': self.execution.status,
                'final_message': self.execution.final_message.model_dump(mode='json'),
                'agent_messages': [message.model_dump(mode='json') for message in self.execution.agent_messages],
            },
        }

    @classmethod
    def from_payload(cls, payload: dict[str, Any]) -> 'TaskRecord':
        execution_payload = payload.get('execution')
        if isinstance(execution_payload, dict):
            execution = TaskExecution(
                trace_id=execution_payload.get('trace_id', payload['trace_id']),
                status=execution_payload.get('status', payload['status']),
                final_message=AgentMessage.model_validate(execution_payload['final_message']),
                agent_messages=[AgentMessage.model_validate(item) for item in execution_payload['agent_messages']],
            )
        else:
            messages_payload = list(payload.get('messages') or [])
            messages = [AgentMessage.model_validate(item) for item in messages_payload]
            result_payload = payload.get('result')
            if result_payload is not None:
                final_message = AgentMessage.model_validate(result_payload)
            elif messages:
                final_message = messages[-1]
            else:
                final_message = AgentMessage.user(content=str(payload.get('content') or ''))

            agent_messages = [
                message
                for message in messages
                if message.message_id != final_message.message_id
                and message.sender != 'user'
            ]
            execution = TaskExecution(
                trace_id=payload.get('trace_id') or final_message.trace_id,
                status=str(payload.get('status') or 'completed'),
                final_message=final_message,
                agent_messages=agent_messages,
            )
        content = str(payload.get('content') or '')
        if not content and execution_payload is None and messages:
            content = messages[0].content

        return cls(
            task_id=payload['task_id'],
            content=content,
            agents=list(payload.get('agents') or []),
            trace_id=payload['trace_id'],
            status=payload['status'],
            execution=execution,
            created_at=payload['created_at'],
            context_id=payload.get('context_id') or payload.get('trace_id'),
            input=payload.get('input') or payload.get('content'),
            updated_at=payload.get('updated_at') or payload.get('created_at'),
            steps=list(payload.get('steps') or []),
            final_result=payload.get('final_result'),
            error=payload.get('error'),
        )

    def to_a2a_task_payload(self) -> dict[str, Any]:
        input_message = AgentMessage(
            message_id=f'{self.task_id}:input',
            trace_id=self.trace_id,
            sender='user',
            recipient=self.agents[0] if self.agents else None,
            content=self.content,
            metadata={
                'task_id': self.task_id,
                'context_id': self.context_id or self.trace_id,
            },
        )
        task = task_execution_to_a2a_task(
            self.task_id,
            self.execution,
            context_id=self.context_id or self.trace_id,
            input_message=input_message,
            created_at=self.created_at,
            updated_at=self.updated_at or self.created_at,
            error=self.error,
        )
        payload = task.model_dump(mode='json')
        payload['id'] = payload['task_id']
        payload['status_detail'] = {
            'state': self.status.upper(),
            'message': self.status,
            'progress': 100 if self.status == 'completed' else 0,
        }
        return payload


class TaskStore(Protocol):
    def save(self, record: TaskRecord) -> None: ...

    def recent(self, limit: int = 20) -> list[TaskRecord]: ...

    def get_task(self, task_id: str) -> TaskRecord: ...

    def get_trace(self, trace_id: str) -> TaskRecord: ...


class InMemoryTaskStore:
    def __init__(self) -> None:
        self._tasks: dict[str, TaskRecord] = {}
        self._trace_to_task: dict[str, str] = {}
        self._ordered_task_ids: list[str] = []

    def save(self, record: TaskRecord) -> None:
        self._tasks[record.task_id] = record
        self._trace_to_task[record.trace_id] = record.task_id
        if record.task_id in self._ordered_task_ids:
            self._ordered_task_ids.remove(record.task_id)
        self._ordered_task_ids.append(record.task_id)

    def recent(self, limit: int = 20) -> list[TaskRecord]:
        task_ids = list(reversed(self._ordered_task_ids))[:limit]
        return [self._tasks[task_id] for task_id in task_ids]

    def get_task(self, task_id: str) -> TaskRecord:
        return self._tasks[task_id]

    def get_trace(self, trace_id: str) -> TaskRecord:
        return self._tasks[self._trace_to_task[trace_id]]


class RedisTaskStore:
    def __init__(
        self,
        url: str = DEFAULT_REDIS_URL,
        key_prefix: str = DEFAULT_REDIS_KEY_PREFIX,
        recent_limit: int = DEFAULT_REDIS_RECENT_LIMIT,
    ) -> None:
        import redis  # type: ignore

        self._client = redis.Redis.from_url(url, decode_responses=True)
        self._client.ping()
        self._key_prefix = key_prefix
        self._recent_limit = recent_limit

    def _task_key(self, task_id: str) -> str:
        return f'{self._key_prefix}:task:{task_id}'

    def _trace_key(self, trace_id: str) -> str:
        return f'{self._key_prefix}:trace:{trace_id}'

    def _recent_key(self) -> str:
        return f'{self._key_prefix}:recent_tasks'

    def save(self, record: TaskRecord) -> None:
        payload = json.dumps(record.to_payload(), ensure_ascii=False)
        self._client.set(self._task_key(record.task_id), payload)
        self._client.set(self._trace_key(record.trace_id), record.task_id)
        self._client.lpush(self._recent_key(), record.task_id)
        self._client.ltrim(self._recent_key(), 0, self._recent_limit - 1)

    def _load_task(self, task_id: str) -> TaskRecord:
        payload = self._client.get(self._task_key(task_id))
        if not payload:
            raise KeyError(task_id)
        return TaskRecord.from_payload(json.loads(payload))

    def recent(self, limit: int = 20) -> list[TaskRecord]:
        task_ids = self._client.lrange(self._recent_key(), 0, limit - 1)
        records: list[TaskRecord] = []
        for task_id in task_ids:
            try:
                records.append(self._load_task(task_id))
            except KeyError:
                continue
        return records

    def get_task(self, task_id: str) -> TaskRecord:
        return self._load_task(task_id)

    def get_trace(self, trace_id: str) -> TaskRecord:
        task_id = self._client.get(self._trace_key(trace_id))
        if not task_id:
            raise KeyError(trace_id)
        return self._load_task(task_id)


def create_task_store() -> TaskStore:
    backend = DEFAULT_TASK_STORE_BACKEND.lower().strip()
    if backend in {'redis', 'auto'}:
        try:
            return RedisTaskStore()
        except Exception:
            if backend == 'redis':
                return InMemoryTaskStore()
    return InMemoryTaskStore()
