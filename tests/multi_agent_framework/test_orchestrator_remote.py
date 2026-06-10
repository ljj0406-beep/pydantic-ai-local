import asyncio
from datetime import datetime, timezone

from a2a.a2a_adapter import (
    a2a_response_to_agent_message as real_a2a_response_to_agent_message,
    agent_message_to_a2a_message as real_agent_message_to_a2a_message,
)
from multi_agent_framework import AgentCapability, FunctionAgent, Orchestrator
from multi_agent_framework.a2a_models import A2AAgentCard
from multi_agent_framework.remote_client import RemoteAgentProxy
from multi_agent_framework.registry_client import RegistryClient
from multi_agent_framework.runtime import FrameworkRuntime


def test_orchestrator_uses_a2a_adapter_for_remote_agents(monkeypatch):
    async def run():
        proxy = RemoteAgentProxy(
            name='math',
            endpoint='http://127.0.0.1:8002',
            capabilities=[AgentCapability(name='calc', description='calculate')],
        )
        orchestrator = Orchestrator.from_agents([proxy])
        captured: dict[str, object] = {}

        class FakeResponse:
            def __init__(self, payload):
                self._payload = payload

            def raise_for_status(self):
                return None

            def json(self):
                return self._payload

        class FakeAsyncClient:
            def __init__(self, *args, **kwargs):
                pass

            async def __aenter__(self):
                return self

            async def __aexit__(self, exc_type, exc, tb):
                return False

            async def post(self, url, json):
                captured['url'] = url
                captured['payload'] = json
                return FakeResponse(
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

        def spy_to_a2a(message, *, task_id=None, context_id=None):
            captured['to_a2a'] = True
            return real_agent_message_to_a2a_message(message, task_id=task_id, context_id=context_id)

        def spy_from_a2a(payload):
            captured['from_a2a'] = True
            return real_a2a_response_to_agent_message(payload)

        import client.remote_client as remote_client_module

        monkeypatch.setattr(remote_client_module.httpx, 'AsyncClient', FakeAsyncClient)
        monkeypatch.setattr(remote_client_module, 'agent_message_to_a2a_message', spy_to_a2a)
        monkeypatch.setattr(remote_client_module, 'a2a_response_to_agent_message', spy_from_a2a)

        result = await orchestrator.run(agent_name='math', content='1+7')

        assert result.status == 'completed'
        assert result.final_message.sender == 'math'
        assert captured['url'] == 'http://127.0.0.1:8002/a2a/message'
        assert captured['to_a2a'] is True
        assert captured['from_a2a'] is True

    asyncio.run(run())


def test_orchestrator_default_sequence_still_works_for_local_agents():
    async def run():
        planner = FunctionAgent(name='planner', func=lambda text: f'plan: {text}')
        researcher = FunctionAgent(name='researcher', func=lambda text: f'research: {text}')
        writer = FunctionAgent(name='writer', func=lambda text: f'write: {text}')

        orchestrator = Orchestrator.from_agents([planner, researcher, writer])
        result = await orchestrator.run(content='build a framework')

        assert result.status == 'completed'
        assert [message.sender for message in result.agent_messages] == ['planner', 'researcher', 'writer']

    asyncio.run(run())


def test_runtime_discovers_remote_math_agent_and_routes_calc(monkeypatch):
    async def run():
        reviewer = FunctionAgent(name='reviewer', func=lambda text: text)
        runtime = FrameworkRuntime(
            orchestrator=Orchestrator.from_agents([reviewer]),
            registry_url='http://registry.local',
        )

        discovered: list[tuple[str, str | None, int]] = []
        captured: dict[str, str] = {}

        async def fake_discover(self, *, capability=None, limit=10):
            discovered.append((self.base_url, capability, limit))
            return [
                A2AAgentCard(
                    name='math',
                    description='math agent',
                    capabilities=[{'name': 'calc', 'description': 'calculate'}],
                    endpoint='http://127.0.0.1:8002',
                    healthy=True,
                    current_load=0,
                    tags=['math'],
                    last_heartbeat=datetime.now(timezone.utc),
                )
            ]

        import client.remote_client as remote_client_module

        class FakeResponse:
            def __init__(self, payload):
                self._payload = payload

            def raise_for_status(self):
                return None

            def json(self):
                return self._payload

        class FakeAsyncClient:
            def __init__(self, *args, **kwargs):
                pass

            async def __aenter__(self):
                return self

            async def __aexit__(self, exc_type, exc, tb):
                return False

            async def post(self, url, json):
                captured['endpoint'] = url
                return FakeResponse(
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

        monkeypatch.setattr(RegistryClient, 'discover', fake_discover)
        monkeypatch.setattr(remote_client_module.httpx, 'AsyncClient', FakeAsyncClient)

        record = await runtime.submit_task(content='计算 1+7')

        assert discovered == [('http://registry.local', 'calc', 10)]
        assert captured['endpoint'] == 'http://127.0.0.1:8002/a2a/message'
        assert record.status == 'completed'
        assert record.agents == ['math', 'reviewer']
        assert any(message.sender == 'math' and '1+7 = 8' in message.content for message in record.execution.agent_messages)

    asyncio.run(run())
