# Python Multi-Agent Communication Framework

这是一个面向 Python / FastAPI 的多 Agent 编排与通信框架。项目借鉴了 C++ + gRPC + Protobuf 版 Agent Communication 的架构思想，但 Python 版不实现 gRPC / Protobuf，而是用 HTTP + A2A 风格接口完成控制面、注册发现、远程调用和任务追踪。

## 项目定位

- 控制面：`FastAPI`
- 内部统一消息：`AgentMessage`
- Agent-to-Agent 协议：`A2A`
- 注册发现：`Registry`
- 编排路由：`Orchestrator` + `Router`
- 工具召回：`ToolCatalog` + `ToolVectorIndex`
- 任务状态：`RedisTaskStore` / `InMemoryTaskStore`

## 协议边界

### 普通用户请求

普通用户请求不使用 A2A。入口是普通 HTTP JSON：

- `POST /tasks`
- `POST /chat`

流程是：

`HTTP JSON -> request_adapter.py -> AgentMessage -> Orchestrator`

支持字段：

- `content`
- `context_id`
- `capability`
- `recipient`
- `metadata`

### 系统内部处理

系统内部统一处理 `AgentMessage`，包括：

- `Orchestrator`
- `Router`
- 本地 Agent
- `TaskStore`
- `TraceEvent`

### A2A 通信

A2A 只用于 Agent-to-Agent 通信，尤其是：

- Orchestrator 调用远程 Agent
- 远程 Agent 之间转发消息
- 任务结果和 trace 的协议表达

流程是：

`AgentMessage -> a2a_adapter.py -> A2AMessage -> /a2a/message -> remote Agent`

注意：A2A 不是给普通用户问答入口用的。

## 目录结构

```text
a2a/                   A2A 协议模型和转换层
ai_interface/          第三方 Agent 适配层
client/                本地总线、远程 HTTP 客户端、Registry 客户端
common/                消息、配置、存储、可观测性等通用基础
docs/                  设计文档和计划
examples/              示例 Agent 和插件
mcp/                   工具目录、检索和具体工具实现
orchestrator/          编排、路由、运行时
registry/              注册中心、发现和 HTTP API
scripts/               启动脚本
server/                FastAPI 控制面和 Agent HTTP 服务
tests/                 pytest 测试
multi_agent_framework/  兼容入口，只保留旧导入路径
```

## 核心接口

### 普通任务

- `POST /tasks`
- `POST /chat`
- `GET /tasks/{task_id}`
- `GET /tasks/{task_id}/trace`
- `GET /tasks/{task_id}/stream`

### A2A

- `GET /.well-known/agent-card.json`
- `GET /a2a/agents`
- `POST /a2a/message`
- `POST /a2a/tasks/send`
- `GET /a2a/tasks/{task_id}`
- `GET /a2a/tasks/{task_id}/trace`
- `GET /a2a/tasks/{task_id}/stream`

### Registry

- `POST /registry/agents/register`
- `POST /registry/agents/{agent_name}/heartbeat`
- `GET /registry/agents`
- `GET /registry/agents/{agent_name}`
- `GET /registry/discover?capability=calc`

### 工具召回

- `GET /api/tools/retrieve?query=...`
- `GET /api/tools/list`
- `POST /api/tools/call`

## 启动方式

### 1. Registry

```bash
python scripts/start_registry.py
```

默认端口：`8500`

### 2. Orchestrator

```bash
python scripts/start_orchestrator.py
```

默认端口：`8001`

### 3. Math Agent

```bash
python scripts/start_math_agent.py
```

默认端口：`8002`

### 4. Writer Agent

```bash
python scripts/start_writer_agent.py
```

默认端口：`8003`

### 5. 一键启动

```bash
bash scripts/start_all.sh
```

## 最小闭环

1. 启动 Registry
2. 启动 Orchestrator
3. 启动 Math Agent
4. Math Agent 启动后自动注册到 Registry
5. 用户提交 `计算 1+7`
6. Orchestrator 通过 capability 找到 Math Agent
7. Orchestrator 通过 HTTP 远程调用 Math Agent
8. Math Agent 调用 calculator 工具
9. 返回 `1+7 = 8`
10. TaskStore 保存状态和 trace

## 请求示例

### 普通任务

```bash
curl -X POST http://127.0.0.1:8001/tasks \
  -H "Content-Type: application/json" \
  -d '{
    "content": "计算 1+7",
    "capability": "calc",
    "metadata": {"priority": "normal"}
  }'
```

### 普通聊天

```bash
curl -X POST http://127.0.0.1:8001/chat \
  -H "Content-Type: application/json" \
  -d '{
    "content": "帮我写一个多 Agent 架构说明",
    "context_id": "ctx-001",
    "metadata": {"topic": "architecture"}
  }'
```

### A2A 请求

```bash
curl -X POST http://127.0.0.1:8001/a2a/message \
  -H "Content-Type: application/json" \
  -d '{
    "role": "user",
    "sender": "user",
    "recipient": "math",
    "context_id": "ctx-1",
    "task_id": "task-1",
    "parts": [
      {"type": "text", "content": "计算 1+7"}
    ],
    "metadata": {
      "agents": ["math"]
    }
  }'
```

### Registry 发现

```bash
curl "http://127.0.0.1:8500/registry/discover?capability=calc"
```

### Trace 查询

```bash
curl "http://127.0.0.1:8001/tasks/<task_id>/trace"
```

## 注册和心跳

Agent 启动后会自动向 Registry 注册，并周期性发送 heartbeat。Registry 会在心跳超时后把 Agent 标记为 `unhealthy`，路由时默认跳过。

## 测试

```bash
pytest tests/multi_agent_framework
```

## 备注

- `InMemoryMessageBus` 仍然保留，用于本地测试和单元测试
- `multi_agent_framework/` 只保留兼容导入，不再作为新代码的主要组织方式
