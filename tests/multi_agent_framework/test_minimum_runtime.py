import asyncio

import pytest

from multi_agent_framework import AgentMessage, FunctionAgent, InMemoryMessageBus, Orchestrator
from multi_agent_framework.messages import MessageRole


def test_agent_message_creates_traceable_child_message():
    parent = AgentMessage.user(content="设计一个登录模块")

    child = parent.child(
        role=MessageRole.agent,
        sender="planner",
        recipient="writer",
        content="先拆任务，再写方案",
    )

    assert parent.role is MessageRole.user
    assert parent.trace_id
    assert parent.message_id
    assert child.trace_id == parent.trace_id
    assert child.parent_message_id == parent.message_id
    assert child.sender == "planner"
    assert child.recipient == "writer"


def test_in_memory_bus_delivers_message_to_subscriber():
    async def run() -> None:
        bus = InMemoryMessageBus()
        received: list[AgentMessage] = []

        async def handler(message: AgentMessage) -> AgentMessage:
            received.append(message)
            return message.child(sender="planner", content="收到")

        await bus.subscribe("planner", handler)
        response = await bus.request(AgentMessage.user(recipient="planner", content="拆解任务"))

        assert received[0].content == "拆解任务"
        assert response.sender == "planner"
        assert response.content == "收到"

    asyncio.run(run())


def test_orchestrator_runs_three_function_agents_in_sequence():
    async def run() -> None:
        planner = FunctionAgent(
            name="planner",
            func=lambda text: f"计划: {text} -> 调研 -> 撰写",
        )
        researcher = FunctionAgent(
            name="researcher",
            func=lambda text: f"调研结果: 已分析[{text}]",
        )
        writer = FunctionAgent(
            name="writer",
            func=lambda text: f"最终方案: 基于[{text}]输出",
        )

        orchestrator = Orchestrator.from_agents([planner, researcher, writer])
        result = await orchestrator.run_sequence(
            agents=["planner", "researcher", "writer"],
            content="做一个多智能体通信框架",
        )

        assert result.status == "completed"
        assert result.final_message.sender == "writer"
        assert result.final_message.content.startswith("最终方案:")
        assert result.trace_id
        assert [message.sender for message in result.agent_messages] == [
            "planner",
            "researcher",
            "writer",
        ]

    asyncio.run(run())
