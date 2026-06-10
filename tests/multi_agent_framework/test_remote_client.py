from common.messages import AgentMessage, MessageRole
from client.remote_client import RemoteAgentClient


class _FakeResponse:
    def __init__(self, payload, *, status_code=200):
        self._payload = payload
        self.status_code = status_code

    def raise_for_status(self):
        return None

    def json(self):
        return self._payload


class _FakeAsyncClient:
    posted: list[tuple[str, dict]] = []

    def __init__(self, *args, **kwargs):
        self.raise_error = kwargs.pop('raise_error', False)

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb):
        return False

    async def post(self, url, json):
        self.__class__.posted.append((url, json))
        if self.raise_error:
            raise RuntimeError('network down')
        return _FakeResponse(
            {
                'message': {
                    'message_id': json['message_id'],
                    'task_id': json.get('task_id'),
                    'context_id': json.get('context_id'),
                    'trace_id': json.get('trace_id'),
                    'parent_message_id': json.get('parent_message_id'),
                    'sender': 'math',
                    'recipient': json['sender'],
                    'role': 'agent',
                    'parts': [{'type': 'text', 'content': '1+7 = 8'}],
                    'metadata': {'remote': True},
                },
                'status': 'completed',
                'task_id': json.get('task_id'),
                'context_id': json.get('context_id'),
                'trace_id': json.get('trace_id'),
            }
        )


def test_remote_agent_client_uses_a2a_message_and_returns_agent_message(monkeypatch):
    import client.remote_client as remote_client_module

    _FakeAsyncClient.posted.clear()
    monkeypatch.setattr(remote_client_module.httpx, 'AsyncClient', _FakeAsyncClient)

    async def run():
        client = RemoteAgentClient(endpoint='http://127.0.0.1:8002', agent_name='math')
        message = AgentMessage.user(content='1+7', recipient='math')
        message.metadata.update({'task_id': 'task-1', 'context_id': 'ctx-1'})
        response = await client.send(message)

        assert response.sender == 'math'
        assert response.content == '1+7 = 8'
        assert response.role is MessageRole.agent
        assert response.metadata['response_status'] == 'completed'

    import asyncio

    asyncio.run(run())

    assert _FakeAsyncClient.posted[0][0] == 'http://127.0.0.1:8002/a2a/message'
    posted_payload = _FakeAsyncClient.posted[0][1]
    assert posted_payload['task_id'] == 'task-1'
    assert posted_payload['context_id'] == 'ctx-1'
    assert posted_payload['recipient'] == 'math'
    assert posted_payload['parts'][0]['content'] == '1+7'


def test_remote_agent_client_falls_back_to_error_message(monkeypatch):
    import client.remote_client as remote_client_module

    monkeypatch.setattr(remote_client_module.httpx, 'AsyncClient', lambda *args, **kwargs: _FakeAsyncClient(raise_error=True))

    async def run():
        client = RemoteAgentClient(endpoint='http://127.0.0.1:8002', agent_name='math')
        message = AgentMessage.user(content='1+7', recipient='math')
        response = await client.send(message)

        assert response.role is MessageRole.error
        assert response.sender == 'math'

    import asyncio

    asyncio.run(run())
