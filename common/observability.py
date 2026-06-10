"""Observability helpers for the multi-agent framework."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from threading import Lock
from typing import Any


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass
class FrameworkMetrics:
    tasks_submitted: int = 0
    tasks_completed: int = 0
    tasks_failed: int = 0
    stream_requests: int = 0
    tool_retrieval_requests: int = 0
    tool_calls: int = 0
    agent_messages: int = 0
    started_at: str = field(default_factory=_utc_now_iso)
    last_task_at: str | None = None
    last_error: str | None = None

    def to_payload(self) -> dict[str, Any]:
        return {
            'tasks_submitted': self.tasks_submitted,
            'tasks_completed': self.tasks_completed,
            'tasks_failed': self.tasks_failed,
            'stream_requests': self.stream_requests,
            'tool_retrieval_requests': self.tool_retrieval_requests,
            'tool_calls': self.tool_calls,
            'agent_messages': self.agent_messages,
            'started_at': self.started_at,
            'last_task_at': self.last_task_at,
            'last_error': self.last_error,
        }


@dataclass
class HeartbeatEntry:
    agent: str
    last_seen_at: str
    age_seconds: float
    healthy: bool

    def to_payload(self) -> dict[str, Any]:
        return {
            'agent': self.agent,
            'last_seen_at': self.last_seen_at,
            'age_seconds': round(self.age_seconds, 3),
            'healthy': self.healthy,
        }


class HeartbeatMonitor:
    def __init__(self, *, stale_after_seconds: int = 120) -> None:
        self._stale_after_seconds = stale_after_seconds
        self._last_seen: dict[str, datetime] = {}
        self._lock = Lock()

    def mark_alive(self, agent_name: str) -> None:
        with self._lock:
            self._last_seen[agent_name] = datetime.now(timezone.utc)

    def snapshot(self, agents: list[str]) -> list[dict[str, Any]]:
        now = datetime.now(timezone.utc)
        with self._lock:
            entries: list[HeartbeatEntry] = []
            for agent in agents:
                last_seen = self._last_seen.get(agent)
                if last_seen is None:
                    entries.append(
                        HeartbeatEntry(
                            agent=agent,
                            last_seen_at='未记录',
                            age_seconds=float('inf'),
                            healthy=False,
                        )
                    )
                    continue
                age_seconds = (now - last_seen).total_seconds()
                entries.append(
                    HeartbeatEntry(
                        agent=agent,
                        last_seen_at=last_seen.isoformat(),
                        age_seconds=age_seconds,
                        healthy=age_seconds <= self._stale_after_seconds,
                    )
                )
            return [entry.to_payload() for entry in entries]


class CircuitBreaker:
    def __init__(self, *, failure_threshold: int = 3, recovery_timeout_seconds: int = 30) -> None:
        self.failure_threshold = failure_threshold
        self.recovery_timeout_seconds = recovery_timeout_seconds
        self._failure_count = 0
        self._opened_at: datetime | None = None
        self._state = 'closed'
        self._lock = Lock()

    def allow_request(self) -> bool:
        with self._lock:
            if self._state == 'closed':
                return True
            if self._state == 'open':
                if self._opened_at is None:
                    return False
                elapsed = (datetime.now(timezone.utc) - self._opened_at).total_seconds()
                if elapsed >= self.recovery_timeout_seconds:
                    self._state = 'half_open'
                    return True
                return False
            return True

    def record_success(self) -> None:
        with self._lock:
            self._failure_count = 0
            self._opened_at = None
            self._state = 'closed'

    def record_failure(self) -> None:
        with self._lock:
            self._failure_count += 1
            if self._failure_count >= self.failure_threshold:
                self._state = 'open'
                self._opened_at = datetime.now(timezone.utc)

    def to_payload(self) -> dict[str, Any]:
        with self._lock:
            return {
                'state': self._state,
                'failure_count': self._failure_count,
                'failure_threshold': self.failure_threshold,
                'recovery_timeout_seconds': self.recovery_timeout_seconds,
                'opened_at': self._opened_at.isoformat() if self._opened_at else None,
            }


@dataclass
class FrameworkObservability:
    metrics: FrameworkMetrics = field(default_factory=FrameworkMetrics)
    heartbeat: HeartbeatMonitor = field(default_factory=HeartbeatMonitor)
    circuit_breaker: CircuitBreaker = field(default_factory=CircuitBreaker)

    def to_payload(self, agents: list[str]) -> dict[str, Any]:
        return {
            'metrics': self.metrics.to_payload(),
            'heartbeat': self.heartbeat.snapshot(agents),
            'circuit_breaker': self.circuit_breaker.to_payload(),
        }
