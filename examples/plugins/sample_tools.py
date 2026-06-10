"""Example plugin tools for the multi-agent framework.

Load manually through:
POST /api/plugins/load {"path": "examples/plugins"}
"""

from __future__ import annotations

from mcp.tools import ToolDefinition


PLUGIN_NAME = 'sample_tools'


def register(context):
    def summarize(arguments):
        text = str(arguments.get('text') or '')
        return {
            'summary': text[:80],
            'length': len(text),
        }

    context.register_tool(
        ToolDefinition(
            name='sample_summary',
            description='插件示例：返回输入文本的简短摘要和长度',
            schema={'text': 'string'},
            tags=['plugin', 'summary', 'example'],
        ),
        summarize,
    )
