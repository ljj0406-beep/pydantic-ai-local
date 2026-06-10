from __future__ import annotations

import uvicorn

from common.agent import AgentCapability, FunctionAgent
from mcp.calculator import calculate_expression
from server.agent_server import AgentServerConfig, create_agent_app


def build_agent() -> FunctionAgent:
    return FunctionAgent(
        name='math',
        description='Calculates arithmetic expressions.',
        func=calculate_expression,
        capabilities=[AgentCapability(name='calc', description='Arithmetic calculation')],
    )


def main() -> None:
    app = create_agent_app(
        build_agent(),
        config=AgentServerConfig(
            endpoint='http://127.0.0.1:8002',
            registry_url='http://127.0.0.1:8500',
            heartbeat_interval_seconds=10,
        ),
    )
    uvicorn.run(app, host='127.0.0.1', port=8002)


if __name__ == '__main__':
    main()
