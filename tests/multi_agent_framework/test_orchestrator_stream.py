import asyncio

from multi_agent_framework import AgentCapability, FunctionAgent, Orchestrator


def test_orchestrator_streams_each_agent_step_and_final_event():
    async def run() -> None:
        planner = FunctionAgent(
            name='planner',
            description='splits tasks into steps',
            func=lambda text: f'plan: {text}',
            capabilities=[AgentCapability(name='plan', description='Split a task')],
        )
        researcher = FunctionAgent(
            name='researcher',
            description='gathers evidence',
            func=lambda text: f'research: {text}',
            capabilities=[AgentCapability(name='research', description='Gather evidence')],
        )
        writer = FunctionAgent(
            name='writer',
            description='writes final answers',
            func=lambda text: f'write: {text}',
            capabilities=[AgentCapability(name='write', description='Write a response')],
        )

        orchestrator = Orchestrator.from_agents([planner, researcher, writer])
        events = []
        async for event in orchestrator.run_sequence_stream(
            agents=['planner', 'researcher', 'writer'],
            content='build a communication framework',
        ):
            events.append(event)

        assert [event.event_type for event in events] == ['message', 'message', 'message', 'final']
        assert [event.agent_name for event in events[:3]] == ['planner', 'researcher', 'writer']
        assert events[-1].status == 'completed'
        assert events[-1].message.sender == 'writer'
        assert events[-1].trace_id == events[0].trace_id

    asyncio.run(run())
