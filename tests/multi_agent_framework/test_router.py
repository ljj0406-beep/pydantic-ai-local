from multi_agent_framework.agent import AgentCapability, FunctionAgent
from multi_agent_framework.router import AgentRouter, RoutingStrategy


def test_agent_router_prefers_healthy_least_load_candidate_for_skill_match():
    planner = FunctionAgent(
        name='planner',
        description='splits tasks into steps',
        func=lambda text: f'planner: {text}',
        capabilities=[AgentCapability(name='plan', description='Split a task')],
    )
    backup = FunctionAgent(
        name='backup',
        description='backup planner',
        func=lambda text: f'backup: {text}',
        capabilities=[AgentCapability(name='plan', description='Split a task')],
    )

    router = AgentRouter(strategy=RoutingStrategy.LEAST_LOAD)
    router.add_agent(planner)
    router.add_agent(backup)
    router.update_agent_load('planner', 4)
    router.update_agent_load('backup', 1)
    router.mark_agent_unhealthy('planner')

    selected = router.select_agent('please plan this task', required_skills=['plan'])

    assert selected is not None
    assert selected.name == 'backup'


def test_agent_router_round_robin_cycles_through_matching_agents():
    first = FunctionAgent(
        name='first',
        func=lambda text: f'first: {text}',
        capabilities=[AgentCapability(name='write', description='Write a response')],
    )
    second = FunctionAgent(
        name='second',
        func=lambda text: f'second: {text}',
        capabilities=[AgentCapability(name='write', description='Write a response')],
    )

    router = AgentRouter(strategy=RoutingStrategy.ROUND_ROBIN)
    router.add_agent(first)
    router.add_agent(second)

    first_pick = router.select_agent('write this answer')
    second_pick = router.select_agent('write this answer')

    assert first_pick is not None
    assert second_pick is not None
    assert first_pick.name == 'first'
    assert second_pick.name == 'second'
