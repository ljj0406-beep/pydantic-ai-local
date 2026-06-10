from __future__ import annotations

import uvicorn

from common.agent import AgentCapability, FunctionAgent
from server.agent_server import AgentServerConfig, create_agent_app


def build_agent() -> FunctionAgent:
    return FunctionAgent(
        name='writer-remote',
        description='Remote writer agent for demo purposes.',
        func=lambda text: f'writer draft: {text}',
        capabilities=[AgentCapability(name='write', description='Draft final responses')],
    )


def main() -> None:
    app = create_agent_app(
        build_agent(),
        config=AgentServerConfig(
            endpoint='http://127.0.0.1:8003',
            registry_url='http://127.0.0.1:8500',
            heartbeat_interval_seconds=10,
        ),
    )
    uvicorn.run(app, host='127.0.0.1', port=8003)


if __name__ == '__main__':
    main()
