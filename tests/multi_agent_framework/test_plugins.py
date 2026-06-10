from pathlib import Path

from fastapi.testclient import TestClient

from multi_agent_framework.web import create_app


def test_runtime_loads_plugins_and_exposes_plugin_tools(tmp_path: Path):
    plugin_dir = tmp_path / 'plugins'
    plugin_dir.mkdir()
    (plugin_dir / 'sample_plugin.py').write_text(
        """
from multi_agent_framework.tools import ToolDefinition

PLUGIN_NAME = "sample_plugin"


def register(context):
    def handler(arguments):
        text = arguments.get("text", "")
        return {"echo": text, "length": len(text)}

    context.register_tool(
        ToolDefinition(
            name="plugin_echo",
            description="Echo text through a plugin tool",
            schema={"text": "string"},
            tags=["plugin", "echo"],
        ),
        handler,
    )
""".strip(),
        encoding='utf-8',
    )

    client = TestClient(create_app())
    runtime = client.app.state.runtime

    loaded = runtime.load_plugins(plugin_dir)
    assert loaded[0]['name'] == 'sample_plugin'

    plugins = client.get('/api/plugins')
    assert plugins.status_code == 200
    plugin_payload = plugins.json()
    assert plugin_payload['count'] == 1
    assert plugin_payload['plugins'][0]['name'] == 'sample_plugin'

    tools = client.get('/api/tools/list')
    assert tools.status_code == 200
    tool_names = {tool['name'] for tool in tools.json()['tools']}
    assert 'plugin_echo' in tool_names

    call = client.post(
        '/api/tools/call',
        json={'name': 'plugin_echo', 'arguments': {'text': 'hello'}},
    )
    assert call.status_code == 200
    assert call.json()['output'] == {'echo': 'hello', 'length': 5}
