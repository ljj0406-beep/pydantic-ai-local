from multi_agent_framework import AgentCapability, FunctionAgent, Orchestrator


def test_registry_discovers_agent_cards_by_capability():
    planner = FunctionAgent(
        name='planner',
        description='splits tasks into steps',
        func=lambda text: f'planner: {text}',
        capabilities=[AgentCapability(name='plan', description='Split a task')],
    )
    writer = FunctionAgent(
        name='writer',
        description='writes final answers',
        func=lambda text: f'writer: {text}',
        capabilities=[AgentCapability(name='write', description='Write a response')],
    )

    orchestrator = Orchestrator.from_agents([planner, writer])
    cards = orchestrator.registry.discover(capability_name='plan', query='split', limit=5)

    assert len(cards) == 1
    assert cards[0].name == 'planner'
    assert cards[0].description == 'splits tasks into steps'
    assert cards[0].capabilities[0]['name'] == 'plan'
    assert cards[0].score > 0


def test_registry_discover_supports_keyword_search():
    planner = FunctionAgent(
        name='planner',
        description='splits tasks into steps',
        func=lambda text: f'planner: {text}',
        capabilities=[AgentCapability(name='plan', description='Split a task')],
    )
    writer = FunctionAgent(
        name='writer',
        description='writes final answers',
        func=lambda text: f'writer: {text}',
        capabilities=[AgentCapability(name='write', description='Write a response')],
    )

    orchestrator = Orchestrator.from_agents([planner, writer])
    cards = orchestrator.registry.discover(query='final answers', limit=5)

    assert [card.name for card in cards][0] == 'writer'
