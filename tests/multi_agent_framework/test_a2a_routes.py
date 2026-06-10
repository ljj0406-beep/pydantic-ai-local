import pytest
from fastapi.testclient import TestClient

from multi_agent_framework.web import create_app


def test_a2a_task_send_and_lookup_routes_work():
    client = TestClient(create_app())
    planner = client.app.state.runtime.orchestrator.registry.get('planner')

    class FakeRunResult:
        def __init__(self, output: str) -> None:
            self.output = output
            self.run_id = 'run-a2a-route-1'
            self.usage = {'requests': 1}

    async def fake_run(content, **kwargs):
        return FakeRunResult(output=f'LLM planned: {content}')

    monkeypatch = pytest.MonkeyPatch()
    monkeypatch.setattr(planner.agent, 'run', fake_run)

    try:
        agents = client.get('/a2a/agents')
        assert agents.status_code == 200
        assert agents.json()['count'] >= 1

        message_response = client.post(
            '/a2a/message',
            json={
                'role': 'user',
                'sender': 'user',
                'recipient': 'planner',
                'context_id': 'ctx-a2a-message-1',
                'task_id': 'task-a2a-message-1',
                'trace_id': 'trace-a2a-message-1',
                'parts': [{'type': 'text', 'content': 'build a multi agent framework'}],
                'metadata': {
                    'agents': ['planner', 'researcher', 'writer'],
                },
            },
        )
        assert message_response.status_code == 200
        message_payload = message_response.json()
        assert message_payload['status'] == 'completed'
        assert message_payload['task_id'] == 'task-a2a-message-1'
        assert message_payload['context_id'] == 'ctx-a2a-message-1'
        assert message_payload['message']['trace_id'] == 'trace-a2a-message-1'

        response = client.post(
            '/a2a/tasks/send',
            json={
                'role': 'user',
                'sender': 'user',
                'recipient': 'planner',
                'context_id': 'ctx-a2a-route-1',
                'task_id': 'task-a2a-route-1',
                'parts': [{'type': 'text', 'content': 'build a multi agent framework'}],
                'metadata': {
                    'agents': ['planner', 'researcher', 'writer'],
                },
            },
        )

        assert response.status_code == 200
        payload = response.json()
        assert payload['task_id'] == 'task-a2a-route-1'
        assert payload['context_id'] == 'ctx-a2a-route-1'
        assert payload['status'] == 'completed'
        assert payload['task']['context_id'] == 'ctx-a2a-route-1'
        assert payload['task']['messages'][0]['parts'][0]['content'] == 'build a multi agent framework'

        task = client.get('/a2a/tasks/task-a2a-route-1')
        assert task.status_code == 200
        assert task.json()['task_id'] == 'task-a2a-route-1'

        trace = client.get('/tasks/task-a2a-route-1/trace')
        assert trace.status_code == 200
        assert trace.json()['task_id'] == 'task-a2a-route-1'

        stream = client.get('/tasks/task-a2a-route-1/stream')
        assert stream.status_code == 200
        assert stream.headers['content-type'].startswith('text/event-stream')
    finally:
        monkeypatch.undo()
