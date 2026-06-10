# Python Multi-Agent Communication Framework Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Build a Python multi-agent orchestration and communication framework on top of the current Pydantic AI project, focusing on agent collaboration, message routing, task scheduling, observability, and failure handling.

**Architecture:** Create a new independent package named `multi_agent_framework` instead of expanding `enterprise_qa_agent`. The framework should expose a small core runtime: message schema, agent registry, in-process message bus, orchestrator, task state machine, and optional FastAPI control plane. Pydantic AI is used as one type of agent implementation, not the whole system.

**Tech Stack:** Python 3.11+, Pydantic, Pydantic AI, FastAPI, asyncio, Redis optional, pytest, httpx, WebSocket/SSE optional, OpenAI-compatible API.

## Positioning

This project should not be another RAG question-answering system. The resume angle is:

**Python 多智能体通信与任务编排框架**

It answers these engineering questions:

- How do multiple agents discover and call each other?
- How are tasks split, routed, retried, timed out, and merged?
- How do we trace one user request across multiple agent calls?
- How do we support different agent types under one protocol?
- How do we observe agent health, task state, latency, and failures?

The existing `enterprise_qa_agent` can later become one business agent plugged into this framework.

## Suggested Project Structure

```text
multi_agent_framework/
  __init__.py
  messages.py
  agent.py
  registry.py
  bus.py
  orchestrator.py
  state.py
  runtime.py
  transports/
    __init__.py
    in_memory.py
    redis_bus.py
  adapters/
    __init__.py
    pydantic_ai_agent.py
    function_agent.py
  observability/
    __init__.py
    events.py
    metrics.py
  web.py
  examples/
    research_team.py
tests/
  multi_agent_framework/
    test_messages.py
    test_registry.py
    test_in_memory_bus.py
    test_orchestrator.py
    test_pydantic_ai_adapter.py
    test_web.py
```

## Task 1: Define the Agent Message Protocol

**Files:**

- Create: `multi_agent_framework/messages.py`
- Test: `tests/multi_agent_framework/test_messages.py`

**Step 1: Write the failing tests**

```python
from multi_agent_framework.messages import AgentMessage, MessageRole, new_trace_id


def test_agent_message_has_trace_and_parent_fields():
    msg = AgentMessage.user(content="分析这个需求")

    assert msg.role is MessageRole.user
    assert msg.trace_id
    assert msg.message_id
    assert msg.parent_message_id is None


def test_child_message_preserves_trace_id():
    parent = AgentMessage.user(content="root")
    child = parent.child(role=MessageRole.agent, sender="planner", content="plan")

    assert child.trace_id == parent.trace_id
    assert child.parent_message_id == parent.message_id
```

**Step 2: Run test to verify it fails**

Run:

```powershell
.\.venv\Scripts\python.exe -m pytest tests\multi_agent_framework\test_messages.py -v
```

Expected: FAIL because the package does not exist.

**Step 3: Implement the message models**

Use Pydantic models:

- `MessageRole`: `user`, `agent`, `tool`, `system`, `error`
- `AgentMessage`: `message_id`, `trace_id`, `parent_message_id`, `sender`, `recipient`, `role`, `content`, `metadata`, `created_at`
- `TaskRequest`: user task plus constraints
- `TaskResult`: final answer plus intermediate messages

**Step 4: Run test**

Expected: PASS.

## Task 2: Add Agent Interface and Registry

**Files:**

- Create: `multi_agent_framework/agent.py`
- Create: `multi_agent_framework/registry.py`
- Test: `tests/multi_agent_framework/test_registry.py`

**Step 1: Write the failing tests**

```python
import pytest

from multi_agent_framework.agent import AgentCapability, BaseAgent
from multi_agent_framework.messages import AgentMessage
from multi_agent_framework.registry import AgentRegistry


class EchoAgent(BaseAgent):
    name = "echo"
    capabilities = [AgentCapability(name="echo", description="Echo input")]

    async def handle(self, message: AgentMessage) -> AgentMessage:
        return message.child(sender=self.name, content=f"echo: {message.content}")


@pytest.mark.asyncio
async def test_registry_can_route_by_agent_name():
    registry = AgentRegistry()
    registry.register(EchoAgent())

    agent = registry.get("echo")
    result = await agent.handle(AgentMessage.user(content="hello"))

    assert result.content == "echo: hello"
```

**Step 2: Implement minimal interfaces**

- `BaseAgent`: abstract async `handle(message)`
- `AgentCapability`: name, description, input/output description
- `AgentRegistry`: register, get, list, find_by_capability

**Step 3: Run test**

Expected: PASS.

## Task 3: Implement In-Memory Message Bus

**Files:**

- Create: `multi_agent_framework/bus.py`
- Create: `multi_agent_framework/transports/in_memory.py`
- Test: `tests/multi_agent_framework/test_in_memory_bus.py`

**Step 1: Write the failing tests**

```python
import pytest

from multi_agent_framework.messages import AgentMessage
from multi_agent_framework.transports.in_memory import InMemoryMessageBus


@pytest.mark.asyncio
async def test_message_bus_delivers_to_subscriber():
    bus = InMemoryMessageBus()
    received = []

    async def handler(message):
        received.append(message)

    await bus.subscribe("planner", handler)
    await bus.publish(AgentMessage.user(recipient="planner", content="make plan"))

    assert received[0].content == "make plan"
```

**Step 2: Implement message bus**

Capabilities:

- `publish(message)`
- `subscribe(agent_name, handler)`
- `request(message, timeout_seconds)`
- track `trace_id`
- timeout raises `AgentTimeoutError`

**Step 3: Run test**

Expected: PASS.

## Task 4: Add Task State Machine and Orchestrator

**Files:**

- Create: `multi_agent_framework/state.py`
- Create: `multi_agent_framework/orchestrator.py`
- Test: `tests/multi_agent_framework/test_orchestrator.py`

**Step 1: Write the failing tests**

```python
import pytest

from multi_agent_framework.agent import BaseAgent
from multi_agent_framework.messages import AgentMessage
from multi_agent_framework.orchestrator import Orchestrator
from multi_agent_framework.registry import AgentRegistry


class PlannerAgent(BaseAgent):
    name = "planner"
    capabilities = []

    async def handle(self, message: AgentMessage) -> AgentMessage:
        return message.child(sender="planner", content="call researcher then writer")


@pytest.mark.asyncio
async def test_orchestrator_runs_single_agent_task():
    registry = AgentRegistry()
    registry.register(PlannerAgent())

    orchestrator = Orchestrator(registry=registry)
    result = await orchestrator.run(agent_name="planner", content="write report")

    assert result.final_message.content == "call researcher then writer"
    assert result.status == "completed"
```

**Step 2: Implement state model**

Task states:

- `created`
- `running`
- `waiting`
- `completed`
- `failed`
- `timeout`
- `cancelled`

**Step 3: Implement orchestrator**

Responsibilities:

- create root message
- call target agent
- collect intermediate messages
- enforce timeout
- return structured `TaskExecution`

**Step 4: Run test**

Expected: PASS.

## Task 5: Add Multi-Agent Workflow Patterns

**Files:**

- Modify: `multi_agent_framework/orchestrator.py`
- Create: `multi_agent_framework/runtime.py`
- Test: `tests/multi_agent_framework/test_orchestrator.py`

**Step 1: Add tests for workflow modes**

```python
@pytest.mark.asyncio
async def test_orchestrator_can_run_sequential_agents():
    result = await orchestrator.run_sequence(
        agents=["planner", "researcher", "writer"],
        content="生成技术方案",
    )

    assert result.status == "completed"
    assert [m.sender for m in result.messages[-3:]] == ["planner", "researcher", "writer"]
```

**Step 2: Implement three workflow modes**

- `run(agent_name, content)`: single agent
- `run_sequence(agents, content)`: pipeline
- `run_parallel(agents, content)`: fan-out and aggregate

**Step 3: Keep scope small**

Do not implement complex autonomous planning yet. Start with explicit workflows because they are easier to debug and easier to explain in interviews.

## Task 6: Add Pydantic AI Adapter

**Files:**

- Create: `multi_agent_framework/adapters/pydantic_ai_agent.py`
- Create: `multi_agent_framework/adapters/function_agent.py`
- Test: `tests/multi_agent_framework/test_pydantic_ai_adapter.py`

**Step 1: Write adapter tests with a fake model**

Use a fake callable first instead of hitting a real model API.

```python
import pytest

from multi_agent_framework.adapters.function_agent import FunctionAgent
from multi_agent_framework.messages import AgentMessage


@pytest.mark.asyncio
async def test_function_agent_wraps_python_callable():
    agent = FunctionAgent(name="classifier", func=lambda text: f"classified: {text}")
    result = await agent.handle(AgentMessage.user(content="bug report"))

    assert result.sender == "classifier"
    assert result.content == "classified: bug report"
```

**Step 2: Implement `FunctionAgent`**

This is the simplest adapter and makes tests deterministic.

**Step 3: Implement `PydanticAIAgent`**

Wrap existing Pydantic AI `Agent`:

- convert `AgentMessage` to model prompt
- call `agent.run(...)`
- convert output to `AgentMessage`
- capture usage and latency in metadata

## Task 7: Add Redis-Backed Runtime Store

**Files:**

- Create: `multi_agent_framework/storage.py`
- Modify: `multi_agent_framework/runtime.py`
- Test: `tests/multi_agent_framework/test_storage.py`

**Step 1: Start with in-memory storage**

Do not require Redis in tests. Define a protocol first:

- `record_message(message)`
- `record_task(task)`
- `get_trace(trace_id)`
- `recent_tasks(limit)`

**Step 2: Add Redis implementation behind optional import**

If `redis` is installed and `MULTI_AGENT_REDIS_URL` is configured, use Redis. Otherwise fall back to memory.

**Step 3: Store useful data**

- task state
- message trace
- latency
- error reason
- agent name
- workflow mode

This gives the project a real systems-engineering point without blocking local development.

## Task 8: Add FastAPI Control Plane

**Files:**

- Create: `multi_agent_framework/web.py`
- Test: `tests/multi_agent_framework/test_web.py`

**Step 1: Add API tests**

```python
def test_health_endpoint(client):
    response = client.get("/healthz")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_agents_endpoint_lists_registered_agents(client):
    response = client.get("/api/agents")
    assert response.status_code == 200
    assert "agents" in response.json()
```

**Step 2: Implement endpoints**

- `GET /healthz`
- `GET /api/agents`
- `POST /api/tasks`
- `GET /api/tasks/recent`
- `GET /api/traces/{trace_id}`

**Step 3: Add simple UI**

The UI should show:

- registered agents
- submit task form
- task status timeline
- message trace tree
- latency/error information

Keep it vanilla HTML/CSS/JS, same style as the current enterprise QA UI.

## Task 9: Add Example Multi-Agent Team

**Files:**

- Create: `multi_agent_framework/examples/research_team.py`
- Create: `multi_agent_framework/__main__.py`
- Test: `tests/multi_agent_framework/test_examples.py`

**Example agents:**

- `PlannerAgent`: splits user task into steps
- `ResearchAgent`: searches or summarizes evidence
- `CriticAgent`: checks missing information
- `WriterAgent`: writes final answer

**CLI command:**

```powershell
.\.venv\Scripts\python.exe -m multi_agent_framework --task "给我设计一个登录模块"
```

Expected output:

- task id
- trace id
- agents called
- final response
- timing summary

## Task 10: Connect the Existing Enterprise QA Agent as a Plugin

**Files:**

- Create: `multi_agent_framework/examples/enterprise_qa_plugin.py`
- Modify only if necessary: `enterprise_qa_agent/agent.py`
- Test: `tests/multi_agent_framework/test_enterprise_qa_plugin.py`

**Goal:**

Show that the old RAG project can become one specialized agent inside the new multi-agent framework.

Example workflow:

```text
User task
  -> PlannerAgent decides whether knowledge lookup is needed
  -> EnterpriseKnowledgeAgent retrieves documents
  -> WriterAgent creates final response
  -> CriticAgent checks whether citations are present
```

This is the key resume bridge: the RAG system is no longer a standalone demo; it becomes a capability in a broader agent platform.

## Interview Talking Points

Use this wording:

> 我做了一个 Python 多智能体通信与任务编排框架，核心不是单个 Agent 问答，而是解决多个 Agent 之间如何通信、路由、追踪、容错和协作的问题。框架里定义了统一消息协议、Agent 注册中心、异步消息总线、任务状态机和 Orchestrator，支持串行、并行和聚合式工作流。业务 Agent 可以通过适配器接入，例如 Pydantic AI Agent、普通 Python Function Agent，以及我之前做的企业知识库 RAG Agent。

Resume version:

- **项目描述**：基于 Python 构建多智能体通信与任务编排框架，支持 Agent 注册发现、异步消息通信、任务状态流转、超时重试、调用链追踪和 FastAPI 可观测控制台。
- **核心技术栈**：Python、asyncio、Pydantic、Pydantic AI、FastAPI、Redis、OpenAI-Compatible API、pytest
- **项目亮点**：
  - 设计统一 `AgentMessage` 协议，支持 `trace_id`、父子消息、角色类型和元数据扩展，实现多 Agent 调用链追踪。
  - 实现 Agent Registry 和 Message Bus，支持按名称、能力和任务类型进行 Agent 路由。
  - 构建 Orchestrator 任务编排器，支持串行 Pipeline、并行 Fan-out、结果聚合、超时控制和失败状态管理。
  - 封装 Pydantic AI 适配器，使 LLM Agent、函数 Agent 和企业知识库 Agent 能以统一接口接入。
  - 基于 FastAPI 提供任务提交、Agent 列表、调用链查询和运行状态观测接口，提升系统可调试性。

## Recommended Milestones

### Milestone 1: Minimum Viable Framework

Deliver:

- message protocol
- base agent
- registry
- in-memory bus
- single-agent orchestrator
- tests

This is enough to prove the framework works.

### Milestone 2: Real Multi-Agent Workflow

Deliver:

- sequence workflow
- parallel workflow
- task state machine
- function agent adapter
- example team

This is enough to show multi-agent collaboration.

### Milestone 3: Platform Features

Deliver:

- Redis-backed trace store
- FastAPI control plane
- web UI
- Pydantic AI adapter
- enterprise QA plugin

This is enough to put on resume as a serious engineering project.

## What Not To Build Yet

Avoid these until the core is stable:

- distributed gRPC transport
- Kubernetes deployment
- complex autonomous self-planning
- visual drag-and-drop workflow editor
- long-term memory system
- full permission system

These sound impressive but will dilute the core project. The first version should be small, testable, and explainable.
