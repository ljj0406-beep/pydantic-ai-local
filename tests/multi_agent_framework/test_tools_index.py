from multi_agent_framework.tools import ToolCatalog, ToolDefinition, ToolVectorIndex, build_default_tool_catalog


def test_tool_vector_index_ranks_relevant_tools():
    catalog = ToolCatalog(
        [
            ToolDefinition(
                name='trace_lookup',
                description='look up trace and messages',
                schema={'trace_id': 'string'},
                tags=['trace', 'debug'],
            ),
            ToolDefinition(
                name='task_history',
                description='list recent tasks',
                schema={'limit': 'integer'},
                tags=['history'],
            ),
            ToolDefinition(
                name='agent_discovery',
                description='search agents by capability',
                schema={'query': 'string'},
                tags=['discovery'],
            ),
        ]
    )

    index = ToolVectorIndex.from_catalog(catalog)
    hits = index.search('how to inspect trace and raw messages', top_k=2)

    assert hits[0].tool.name == 'trace_lookup'
    assert hits[0].score > 0
    assert len(hits) == 2


def test_default_tool_catalog_contains_framework_tools():
    catalog = build_default_tool_catalog()
    names = {tool.name for tool in catalog.list()}

    assert {'agent_discovery', 'trace_lookup', 'task_history', 'task_stream', 'redis_store', 'weather_query', 'calculator_query'} <= names


def test_tool_definition_exposes_parameters_schema_and_source():
    tool = ToolDefinition(
        name='math_tool',
        description='calculate',
        schema={'expression': 'string'},
        source='mcp',
        tags=['math'],
    )

    assert tool.parameters_schema == {'expression': 'string'}
    assert tool.to_payload()['parameters_schema'] == {'expression': 'string'}
    assert tool.to_payload()['source'] == 'mcp'
