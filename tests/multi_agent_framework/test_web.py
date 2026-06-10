import pytest
from fastapi.testclient import TestClient

from multi_agent_framework.adapters.pydantic_ai_agent import PydanticAIAgent
from multi_agent_framework.messages import AgentMessage
from multi_agent_framework.orchestrator import TaskExecution
from multi_agent_framework.storage import TaskRecord
from multi_agent_framework.web import PlannerPlan
from multi_agent_framework.web import create_app


def test_control_plane_submits_task_and_returns_trace():
    client = TestClient(create_app())
    planner = client.app.state.runtime.orchestrator.registry.get("planner")
    assert isinstance(planner, PydanticAIAgent)

    class FakeRunResult:
        def __init__(self, output: str) -> None:
            self.output = output
            self.run_id = "run-123"
            self.usage = {"requests": 1}

    async def fake_run(content, **kwargs):
        return FakeRunResult(output=f"LLM planned: {content}")

    monkeypatch = pytest.MonkeyPatch()
    monkeypatch.setattr(planner.agent, "run", fake_run)

    try:
        health = client.get("/healthz")
        assert health.status_code == 200
        assert health.json()["status"] == "ok"

        agents = client.get("/api/agents")
        assert agents.status_code == 200
        assert "planner" in {item["name"] for item in agents.json()["agents"]}

        submit = client.post(
            "/api/tasks",
            json={
                "content": "构建一个多智能体通信框架，给我一个代码骨架",
                "agents": ["planner", "researcher", "writer"],
            },
        )
        assert submit.status_code == 200
        payload = submit.json()
        assert payload["status"] == "completed"
        assert payload["trace_id"]
        assert payload["task_id"]
        assert payload["trace_view_url"].startswith("/trace/")
        assert payload["final_message"]["sender"] == "reviewer"
        assert "session" not in payload
        assert "session_id" not in payload
        assert "session_turn" not in payload
        assert payload["selected_tools"] == []

        trace = client.get(f"/api/traces/{payload['trace_id']}")
        assert trace.status_code == 200
        trace_payload = trace.json()
        assert trace_payload["trace_id"] == payload["trace_id"]
        assert len(trace_payload["messages"]) == 4
        assert [item["sender"] for item in trace_payload["messages"]] == [
            "planner",
            "researcher",
            "writer",
            "reviewer",
        ]
    finally:
        monkeypatch.undo()


def test_homepage_contains_submit_form_and_trace_panel():
    client = TestClient(create_app())
    html = client.get("/").text

    assert "多智能体控制台" in html
    assert "提交任务" in html
    assert "planner,researcher,writer,reviewer" in html
    assert "reviewer" in html
    assert "工具召回" in html
    assert "查看工具召回" in html
    assert "追踪" in html
    assert "暂无追踪记录。" in html
    assert "正在提交任务..." in html
    assert "工具召回结果" in html
    assert "tool-retrieval-panel" in html
    assert "查看追踪" in html
    assert "当前会话" not in html
    assert "新会话" not in html
    assert "session-id" not in html


def test_default_runtime_uses_pydantic_ai_planner():
    client = TestClient(create_app())
    planner = client.app.state.runtime.orchestrator.registry.get("planner")

    assert isinstance(planner, PydanticAIAgent)
    assert planner.agent.output_type is PlannerPlan
    assert "把用户问题整理成后续 Agent" in planner.agent._system_prompts[0]


def test_control_plane_exposes_agent_discovery_and_agent_card():
    client = TestClient(create_app())

    response = client.get("/api/agents/discover", params={"capability": "plan"})
    assert response.status_code == 200
    payload = response.json()
    assert payload["count"] >= 1
    assert payload["agents"][0]["name"] == "planner"
    assert payload["agents"][0]["capabilities"][0]["name"] == "plan"

    card = client.get("/.well-known/agent-card.json")
    assert card.status_code == 200
    card_payload = card.json()
    assert card_payload["discovery_endpoint"] == "/api/agents/discover"
    assert card_payload["tool_retrieval_endpoint"] == "/api/tools/retrieve"
    assert card_payload["tool_list_endpoint"] == "/api/tools/list"
    assert card_payload["tool_call_endpoint"] == "/api/tools/call"
    assert card_payload["metrics_endpoint"] == "/api/metrics"
    assert card_payload["agent_health_endpoint"] == "/api/health/agents"
    assert card_payload["stream_endpoint"] == "/api/tasks/stream"
    assert card_payload["tasks_endpoint"] == "/tasks"
    assert card_payload["a2a_message_endpoint"] == "/a2a/message"
    assert card_payload["a2a_agents_endpoint"] == "/a2a/agents"
    assert card_payload["a2a_task_endpoint"] == "/a2a/tasks/send"
    assert card_payload["a2a_task_detail_endpoint"] == "/a2a/tasks/{task_id}"
    assert card_payload["a2a_task_trace_endpoint"] == "/a2a/tasks/{task_id}/trace"
    assert card_payload["a2a_task_stream_endpoint"] == "/a2a/tasks/{task_id}/stream"

    tools = client.get("/api/tools/retrieve", params={"query": "trace and messages"})
    assert tools.status_code == 200
    tools_payload = tools.json()
    assert tools_payload["count"] >= 1
    assert tools_payload["tools"][0]["name"] in {"trace_lookup", "task_history"}

    tool_list = client.get("/api/tools/list")
    assert tool_list.status_code == 200
    tool_list_payload = tool_list.json()
    assert tool_list_payload["count"] >= 1
    assert {"weather_query", "calculator_query"} <= {tool["name"] for tool in tool_list_payload["tools"]}

    metrics = client.get("/api/metrics")
    assert metrics.status_code == 200
    metrics_payload = metrics.json()
    assert metrics_payload["tasks_submitted"] >= 0
    assert metrics_payload["tool_calls"] >= 0

    health = client.get("/api/health/agents")
    assert health.status_code == 200
    health_payload = health.json()
    assert {item["agent"] for item in health_payload["heartbeat"]} >= {
        "planner",
        "researcher",
        "writer",
        "reviewer",
        "weather",
        "calculator",
    }


def test_control_plane_routes_weather_queries_to_weather_agent(monkeypatch):
    client = TestClient(create_app())
    weather_agent = client.app.state.runtime.orchestrator.registry.get("weather")

    captured: dict[str, str] = {}

    def fake_query(text: str) -> str:
        captured["text"] = text
        return "武汉天气：晴，28°C"

    monkeypatch.setattr(weather_agent, "func", fake_query)

    submit = client.post(
        "/api/tasks",
        json={
            "content": "武汉今天天气怎么样",
            "agents": ["planner", "researcher", "writer"],
        },
    )

    assert submit.status_code == 200
    payload = submit.json()
    assert payload["status"] == "completed"
    assert payload["final_message"]["sender"] == "reviewer"
    assert [message["sender"] for message in payload["agent_messages"]] == ["weather", "writer", "reviewer"]
    assert "武汉今天天气怎么样" in captured["text"]
    assert "weather_query" in {tool["name"] for tool in payload["selected_tools"]}


def test_control_plane_keeps_weather_task_completed_when_weather_service_fails(monkeypatch):
    client = TestClient(create_app())

    def fake_fetch_weather_payload(location: str):
        raise RuntimeError("upstream down")

    monkeypatch.setattr("multi_agent_framework.weather.fetch_weather_payload", fake_fetch_weather_payload)

    submit = client.post(
        "/api/tasks",
        json={
            "content": "武汉今天天气怎么样",
            "agents": ["planner", "researcher", "writer"],
        },
    )

    assert submit.status_code == 200
    payload = submit.json()
    assert payload["status"] == "completed"
    assert payload["final_message"]["sender"] == "reviewer"
    assert "天气服务暂时不可用" in payload["final_message"]["content"]
    assert [message["sender"] for message in payload["agent_messages"]] == ["weather", "writer", "reviewer"]


def test_control_plane_routes_calculation_queries_to_calculator_agent(monkeypatch):
    client = TestClient(create_app())
    calculator_agent = client.app.state.runtime.orchestrator.registry.get("calculator")

    captured: dict[str, str] = {}

    def fake_calculate(text: str) -> str:
        captured["text"] = text
        return "计算结果：2 + 3 * 4 = 14"

    monkeypatch.setattr(calculator_agent, "func", fake_calculate)

    submit = client.post(
        "/api/tasks",
        json={
            "content": "帮我算一下 2 + 3 * 4",
            "agents": ["planner", "researcher", "writer"],
        },
    )

    assert submit.status_code == 200
    payload = submit.json()
    assert payload["status"] == "completed"
    assert payload["final_message"]["sender"] == "reviewer"
    assert [message["sender"] for message in payload["agent_messages"]] == ["calculator", "reviewer"]
    assert "帮我算一下 2 + 3 * 4" in captured["text"]
    assert "calculator_query" in {tool["name"] for tool in payload["selected_tools"]}


def test_control_plane_tasks_route_does_not_depend_on_a2a_adapter(monkeypatch):
    client = TestClient(create_app())
    planner = client.app.state.runtime.orchestrator.registry.get("planner")

    class FakeRunResult:
        def __init__(self, output: str) -> None:
            self.output = output
            self.run_id = "run-no-a2a-1"
            self.usage = {"requests": 1}

    async def fake_run(content, **kwargs):
        return FakeRunResult(output=f"LLM planned: {content}")

    def fail_if_called(*args, **kwargs):
        raise AssertionError("A2A adapter should not be used for /tasks")

    monkeypatch.setattr(planner.agent, "run", fake_run)
    monkeypatch.setattr("server.web.a2a_message_to_agent_message", fail_if_called)

    response = client.post(
        "/api/tasks",
        json={
            "content": "build a multi agent framework",
            "context_id": "ctx-no-a2a-1",
            "agents": ["planner", "researcher", "writer"],
        },
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["context_id"] == "ctx-no-a2a-1"
    assert payload["status"] == "completed"


def test_chat_route_uses_the_same_user_request_path(monkeypatch):
    client = TestClient(create_app())
    planner = client.app.state.runtime.orchestrator.registry.get("planner")

    class FakeRunResult:
        def __init__(self, output: str) -> None:
            self.output = output
            self.run_id = "run-chat-1"
            self.usage = {"requests": 1}

    async def fake_run(content, **kwargs):
        return FakeRunResult(output=f"LLM planned: {content}")

    monkeypatch.setattr(planner.agent, "run", fake_run)

    response = client.post(
        "/chat",
        json={
            "content": "build a multi agent framework",
            "context_id": "ctx-chat-1",
            "agents": ["planner", "researcher", "writer"],
        },
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["context_id"] == "ctx-chat-1"
    assert payload["status"] == "completed"


def test_control_plane_streams_task_events():
    client = TestClient(create_app())
    planner = client.app.state.runtime.orchestrator.registry.get("planner")

    class FakeRunResult:
        def __init__(self, output: str) -> None:
            self.output = output
            self.run_id = "run-stream-1"
            self.usage = {"requests": 1}

    async def fake_run(content, **kwargs):
        return FakeRunResult(output=f"LLM planned: {content}")

    monkeypatch = pytest.MonkeyPatch()
    monkeypatch.setattr(planner.agent, "run", fake_run)

    try:
        response = client.post(
            "/api/tasks/stream",
            json={
                "content": "build a multi-agent communication framework",
                "agents": ["planner", "researcher", "writer"],
            },
        )

        assert response.status_code == 200
        assert response.headers["content-type"].startswith("text/event-stream")
        body = response.text
        assert '"event_type": "message"' in body
        assert '"event_type": "stored"' in body
        assert '"trace_view_url"' in body
    finally:
        monkeypatch.undo()


def test_submit_task_injects_relevant_tool_context():
    client = TestClient(create_app())
    planner = client.app.state.runtime.orchestrator.registry.get("planner")
    captured: dict[str, str] = {}

    class FakeRunResult:
        def __init__(self, output: str) -> None:
            self.output = output
            self.run_id = "run-tool-1"
            self.usage = {"requests": 1}

    async def fake_run(content, **kwargs):
        captured["content"] = content
        return FakeRunResult(output=f"LLM planned: {content}")

    monkeypatch = pytest.MonkeyPatch()
    monkeypatch.setattr(planner.agent, "run", fake_run)

    try:
        submit = client.post(
            "/api/tasks",
            json={
                "content": "我想查看 trace 和原始消息，怎么定位问题？",
                "agents": ["planner", "researcher", "writer"],
            },
        )

        assert submit.status_code == 200
        assert captured["content"].splitlines()[0] == "我想查看 trace 和原始消息，怎么定位问题？"
        assert "参考工具" in captured["content"]
        assert "trace_lookup" in captured["content"]
    finally:
        monkeypatch.undo()


def test_submit_task_falls_back_and_still_completes_when_agent_fails():
    client = TestClient(create_app())
    planner = client.app.state.runtime.orchestrator.registry.get("planner")

    async def fake_run(content, **kwargs):
        raise RuntimeError("model service unavailable")

    monkeypatch = pytest.MonkeyPatch()
    monkeypatch.setattr(planner.agent, "run", fake_run)

    try:
        submit = client.post(
            "/api/tasks",
            json={
                "content": "构建一个多智能体通信框架，给我一个代码骨架",
                "agents": ["planner", "researcher", "writer"],
            },
        )

        assert submit.status_code == 200
        payload = submit.json()
        assert payload["status"] == "completed"
        assert payload["trace_view_url"].startswith("/trace/")
        assert payload["final_message"]["sender"] == "reviewer"
        assert payload["agent_messages"][0]["metadata"]["fallback_used"] is True
        assert "可以，针对" in payload["final_message"]["content"]
        assert "分析摘要：" in payload["final_message"]["content"]
        assert "避免空转" in payload["final_message"]["content"]
        assert "```text" not in payload["final_message"]["content"]
        assert "multi_agent_framework/" not in payload["final_message"]["content"]

        recent = client.get("/api/tasks/recent")
        assert recent.status_code == 200
        recent_payload = recent.json()
        assert recent_payload["tasks"][0]["task_id"] == payload["task_id"]
        assert recent_payload["tasks"][0]["status"] == "completed"

        trace_page = client.get(payload["trace_view_url"])
        assert trace_page.status_code == 200
        assert "任务失败" not in trace_page.text
    finally:
        monkeypatch.undo()


def test_submit_task_fallback_answers_follow_question_topic():
    client = TestClient(create_app())
    planner = client.app.state.runtime.orchestrator.registry.get("planner")

    async def fake_run(content, **kwargs):
        raise RuntimeError("model service unavailable")

    monkeypatch = pytest.MonkeyPatch()
    monkeypatch.setattr(planner.agent, "run", fake_run)

    try:
        submit = client.post(
            "/api/tasks",
            json={
                "content": "如何学习Java语言",
                "agents": ["planner", "researcher", "writer"],
            },
        )

        assert submit.status_code == 200
        payload = submit.json()
        assert payload["status"] == "completed"
        assert "Java语言" in payload["final_message"]["content"]
        assert "基础概念" in payload["final_message"]["content"]
        assert "拆分消息、智能体、路由和编排模块" not in payload["final_message"]["content"]
        assert [message["sender"] for message in payload["agent_messages"]] == ["planner", "researcher", "writer", "reviewer"]
    finally:
        monkeypatch.undo()


def test_trace_page_renders_call_chain_graph():
    client = TestClient(create_app())
    planner = client.app.state.runtime.orchestrator.registry.get("planner")

    class FakeRunResult:
        def __init__(self, output: str) -> None:
            self.output = output
            self.run_id = "run-789"
            self.usage = {"requests": 1}

    async def fake_run(content, **kwargs):
        return FakeRunResult(output='{"objective":"plan","steps":["a","b"]}')

    monkeypatch = pytest.MonkeyPatch()
    monkeypatch.setattr(planner.agent, "run", fake_run)

    try:
        submit = client.post(
            "/api/tasks",
            json={
                "content": "build a multi-agent communication framework",
                "agents": ["planner", "researcher", "writer"],
            },
        )
        payload = submit.json()
        trace_page = client.get(payload["trace_view_url"])

        assert trace_page.status_code == 200
        html = trace_page.text
        assert "<svg" in html
        assert "追踪图" in html
        assert "最终答案" in html
        assert "planner" in html
        assert "researcher" in html
        assert "writer" in html
        assert "reviewer" in html
        assert "完整调用链" in html
        assert "原始消息" in html
    finally:
        monkeypatch.undo()


def test_recent_tasks_sanitizes_corrupted_content():
    client = TestClient(create_app())
    user_message = AgentMessage.user(content='内容编码异常', recipient='planner')
    final_message = user_message.child(sender='writer', content='done')
    client.app.state.runtime.task_store.save(
        TaskRecord(
            task_id='bad-task',
            content='内容编码异常',
            agents=['planner', 'researcher', 'writer'],
            trace_id=user_message.trace_id,
            status='completed',
            execution=TaskExecution(
                trace_id=user_message.trace_id,
                status='completed',
                final_message=final_message,
                agent_messages=[user_message, final_message],
            ),
            created_at='2026-04-25T00:00:00+00:00',
        )
    )

    recent = client.get('/api/tasks/recent')
    assert recent.status_code == 200
    assert recent.json()['tasks'][0]['content_display'] == '内容编码异常'

    html = client.get('/').text
    assert 'task.content_display || task.content' in html
