from fastapi.testclient import TestClient

from multi_agent_framework.adapters.pydantic_ai_agent import PydanticAIAgent
from multi_agent_framework.web import create_app


def test_default_runtime_uses_pydantic_ai_for_core_workflow_roles():
    client = TestClient(create_app())
    runtime = client.app.state.runtime

    researcher = runtime.orchestrator.registry.get('researcher')
    writer = runtime.orchestrator.registry.get('writer')
    reviewer = runtime.orchestrator.registry.get('reviewer')

    assert isinstance(researcher, PydanticAIAgent)
    assert isinstance(writer, PydanticAIAgent)
    assert isinstance(reviewer, PydanticAIAgent)
    assert '研究员' in researcher.agent._system_prompts[0]
    assert '写作者' in writer.agent._system_prompts[0]
    assert '审校员' in reviewer.agent._system_prompts[0]


def test_general_advice_query_does_not_pull_framework_tools():
    client = TestClient(create_app())
    runtime = client.app.state.runtime

    assert runtime.recommend_tools('如何写简历') == []


def test_framework_query_can_still_recommend_internal_tools():
    client = TestClient(create_app())
    runtime = client.app.state.runtime

    hits = runtime.recommend_tools('redis 在我的项目里存储哪些数据')
    assert hits
    assert any(hit.tool.name == 'redis_store' for hit in hits)
