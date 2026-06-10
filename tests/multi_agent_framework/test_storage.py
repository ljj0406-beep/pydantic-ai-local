import sys
import types

from multi_agent_framework.messages import AgentMessage
from multi_agent_framework.orchestrator import TaskExecution
from multi_agent_framework.storage import RedisTaskStore, TaskRecord


class FakeRedisClient:
    def __init__(self) -> None:
        self.values: dict[str, object] = {}

    @classmethod
    def from_url(cls, url: str, decode_responses: bool = True) -> 'FakeRedisClient':
        return cls()

    def ping(self) -> None:
        return None

    def set(self, key: str, value: str) -> None:
        self.values[key] = value

    def get(self, key: str) -> str | None:
        value = self.values.get(key)
        return value if isinstance(value, str) else None

    def lpush(self, key: str, value: str) -> None:
        items = self.values.setdefault(key, [])
        assert isinstance(items, list)
        items.insert(0, value)

    def ltrim(self, key: str, start: int, end: int) -> None:
        items = self.values.setdefault(key, [])
        assert isinstance(items, list)
        self.values[key] = items[start : end + 1]

    def lrange(self, key: str, start: int, end: int) -> list[str]:
        items = self.values.get(key, [])
        assert isinstance(items, list)
        return items[start : end + 1]


def _make_task_record() -> TaskRecord:
    root = AgentMessage.user(content='设计一个多智能体框架')
    planner = root.child(sender='planner', content='先拆解')
    writer = planner.child(sender='writer', content='输出方案')
    execution = TaskExecution(
        trace_id=root.trace_id,
        status='completed',
        final_message=writer,
        agent_messages=[planner, writer],
    )
    return TaskRecord(
        task_id='task-123',
        content=root.content,
        agents=['planner', 'writer'],
        trace_id=root.trace_id,
        status='completed',
        execution=execution,
        created_at='2026-04-25T00:00:00+00:00',
    )


def test_redis_task_store_round_trips_task_and_trace(monkeypatch):
    fake_module = types.ModuleType('redis')
    fake_module.Redis = FakeRedisClient
    monkeypatch.setitem(sys.modules, 'redis', fake_module)

    store = RedisTaskStore(url='redis://127.0.0.1:6379/0', key_prefix='demo')
    record = _make_task_record()

    store.save(record)

    loaded_task = store.get_task('task-123')
    loaded_trace = store.get_trace(record.trace_id)
    recent = store.recent(limit=10)

    assert loaded_task.task_id == record.task_id
    assert loaded_task.execution.final_message.content == '输出方案'
    assert loaded_trace.trace_id == record.trace_id
    assert recent[0].task_id == record.task_id
    assert loaded_task.input == record.content
    assert loaded_task.updated_at == record.created_at
    assert loaded_task.final_result['content'] == '输出方案'
