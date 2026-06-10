from types import SimpleNamespace

from fastapi.testclient import TestClient

from multi_agent_framework.registry_api import RegistryService, create_registry_app


def test_registry_api_registers_discovers_and_updates_health():
    client = TestClient(create_registry_app())

    register = client.post(
        '/registry/agents/register',
        json={
            'name': 'math',
            'description': 'math agent',
            'endpoint': 'http://127.0.0.1:8002',
            'capabilities': [{'name': 'calc', 'description': 'calculate'}],
            'tags': ['math'],
            'healthy': True,
            'current_load': 0,
        },
    )
    assert register.status_code == 200

    list_response = client.get('/registry/agents')
    assert list_response.status_code == 200
    assert list_response.json()['count'] == 1

    discover = client.get('/registry/discover', params={'capability': 'calc'})
    assert discover.status_code == 200
    assert discover.json()['agents'][0]['name'] == 'math'

    heartbeat = client.post(
        '/registry/agents/math/heartbeat',
        json={'healthy': True, 'current_load': 2},
    )
    assert heartbeat.status_code == 200
    assert heartbeat.json()['current_load'] == 2


def test_registry_service_marks_stale_agents_unhealthy():
    service = RegistryService()
    service.register(
        SimpleNamespace(
            name='writer',
            description='writer agent',
            endpoint='http://127.0.0.1:8003',
            capabilities=[{'name': 'write', 'description': ''}],
            tags=[],
            healthy=True,
            current_load=0,
            last_heartbeat=None,
        )
    )
    record = service.registry.get('writer')
    record.last_heartbeat = '2020-01-01T00:00:00+00:00'
    service.registry.refresh_health()

    assert service.registry.list(include_unhealthy=False) == []
