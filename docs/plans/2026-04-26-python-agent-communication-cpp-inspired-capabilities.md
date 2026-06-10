# Python Agent Communication Framework C++-Inspired Capabilities Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** 把 C++ 通讯框架里最值得借鉴的能力落到 Python 多智能体框架里，包括能力发现、流式执行、Trace 可观测和控制面 API。

**Architecture:** 在现有 `AgentRegistry + Orchestrator + FastAPI + Redis` 基础上，补一层“发现与路由”能力，让 Agent 可以像服务卡一样被查询和选择；再补一层“流式 Trace 事件”，让任务执行过程像 RPC stream 一样可以逐步观察；最后把这两层能力接到 Web 控制面和测试里，保证可用、可测、可展示。

**Tech Stack:** Python, FastAPI, Pydantic, Redis, Pytest, SSE/StreamingResponse, Pydantic AI

### Task 1: Agent 卡片与能力发现

**Files:**
- Create: `multi_agent_framework/discovery.py`
- Modify: `multi_agent_framework/registry.py`
- Modify: `multi_agent_framework/web.py`
- Test: `tests/multi_agent_framework/test_registry_discovery.py`

**Step 1: Write the failing test**

```python
def test_registry_can_discover_agent_cards_by_capability():
    ...
```

验证注册中心可以按能力名返回排序后的 Agent 卡片，并能暴露基础信息、能力列表和标签。

**Step 2: Run test to verify it fails**

Run: `pytest tests/multi_agent_framework/test_registry_discovery.py -v`
Expected: fail because `AgentCard` / discover API does not exist yet.

**Step 3: Write minimal implementation**

实现 `AgentCard` 数据模型、注册中心搜索接口，以及 `/api/agents/discover` 和 `/.well-known/agent-card.json`。

**Step 4: Run test to verify it passes**

Run: `pytest tests/multi_agent_framework/test_registry_discovery.py -v`
Expected: pass.

### Task 2: 流式执行与 Trace 事件

**Files:**
- Create: `multi_agent_framework/events.py`
- Modify: `multi_agent_framework/orchestrator.py`
- Modify: `multi_agent_framework/runtime.py`
- Test: `tests/multi_agent_framework/test_orchestrator_stream.py`

**Step 1: Write the failing test**

```python
def test_run_sequence_stream_yields_each_agent_step():
    ...
```

验证 Orchestrator 可以在 planner / researcher / writer 每步完成后输出事件，并保留最终执行结果。

**Step 2: Run test to verify it fails**

Run: `pytest tests/multi_agent_framework/test_orchestrator_stream.py -v`
Expected: fail because streaming API does not exist yet.

**Step 3: Write minimal implementation**

实现流式事件对象和 `run_sequence_stream()`，让任务执行过程可以逐步产出 Trace 事件。

**Step 4: Run test to verify it passes**

Run: `pytest tests/multi_agent_framework/test_orchestrator_stream.py -v`
Expected: pass.

### Task 3: 控制面 API 接入与页面展示

**Files:**
- Modify: `multi_agent_framework/web.py`
- Modify: `tests/multi_agent_framework/test_web.py`

**Step 1: Write the failing test**

```python
def test_control_plane_exposes_discovery_and_streaming_endpoints():
    ...
```

验证网页控制面能返回 Agent 卡片、能力搜索结果、流式任务输出，以及最终 Trace 页面仍保留完整链路信息。

**Step 2: Run test to verify it fails**

Run: `pytest tests/multi_agent_framework/test_web.py -v`
Expected: fail because endpoints or payload fields do not exist yet.

**Step 3: Write minimal implementation**

在 FastAPI 中接入发现接口、流式接口和 Trace 展示，保持现有任务提交逻辑不变。

**Step 4: Run test to verify it passes**

Run: `pytest tests/multi_agent_framework/test_web.py -v`
Expected: pass.

### Task 4: 回归验证与文案整理

**Files:**
- Modify: `multi_agent_framework/web.py`
- Modify: `tests/multi_agent_framework/test_registry_routing.py`
- Modify: `tests/multi_agent_framework/test_storage.py`

**Step 1: Write the failing test**

补充对 discover / stream / trace 回归的断言，确保旧的顺序编排、Redis 持久化和 Web UI 不回退。

**Step 2: Run test to verify it fails**

Run: `pytest tests/multi_agent_framework -v`
Expected: fail on missing regression coverage before implementation收口。

**Step 3: Write minimal implementation**

修正文案、状态映射和展示字段，让页面输出更适合演示和简历展示。

**Step 4: Run test to verify it passes**

Run: `pytest tests/multi_agent_framework -v`
Expected: pass.
