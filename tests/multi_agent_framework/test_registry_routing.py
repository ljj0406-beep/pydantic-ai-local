import asyncio

from multi_agent_framework import AgentCapability, FunctionAgent, Orchestrator, RoutingStrategy


def test_orchestrator_routes_by_registry_capability():
    async def run() -> None:
        planner = FunctionAgent(
            name="planner",
            func=lambda text: f"planner handled: {text}",
            capabilities=[AgentCapability(name="plan", description="Split a task")],
        )
        writer = FunctionAgent(
            name="writer",
            func=lambda text: f"writer handled: {text}",
            capabilities=[AgentCapability(name="write", description="Write a response")],
        )

        orchestrator = Orchestrator.from_agents([planner, writer])
        result = await orchestrator.run_by_capability(capability_name="plan", content="设计一个框架")

        assert result.status == "completed"
        assert result.final_message.sender == "planner"
        assert result.final_message.content == "planner handled: 设计一个框架"

    asyncio.run(run())


def test_orchestrator_uses_router_load_balancing_for_capability_routing():
    async def run() -> None:
        first = FunctionAgent(
            name="first",
            func=lambda text: f"first handled: {text}",
            capabilities=[AgentCapability(name="plan", description="Split a task")],
        )
        second = FunctionAgent(
            name="second",
            func=lambda text: f"second handled: {text}",
            capabilities=[AgentCapability(name="plan", description="Split a task")],
        )

        orchestrator = Orchestrator.from_agents([first, second])
        orchestrator.router.set_strategy(RoutingStrategy.LEAST_LOAD)
        orchestrator.router.update_agent_load("first", 4)
        orchestrator.router.update_agent_load("second", 1)

        result = await orchestrator.run_by_capability(capability_name="plan", content="设计一个框架")

        assert result.status == "completed"
        assert result.final_message.sender == "second"

    asyncio.run(run())
