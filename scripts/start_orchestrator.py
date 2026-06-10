from __future__ import annotations

import uvicorn

from common.agent import AgentCapability, FunctionAgent
from orchestrator.orchestrator import Orchestrator
from orchestrator.runtime import FrameworkRuntime
from server.web import create_app


REGISTRY_URL = 'http://127.0.0.1:8500'


def build_runtime() -> FrameworkRuntime:
    planner = FunctionAgent(
        name='planner',
        description='Breaks a task into clear steps.',
        func=lambda text: f'plan: {text}',
        capabilities=[AgentCapability(name='plan', description='Task decomposition')],
    )
    researcher = FunctionAgent(
        name='researcher',
        description='Collects supporting details.',
        func=lambda text: f'research notes: {text}',
        capabilities=[AgentCapability(name='research', description='Information gathering')],
    )
    writer = FunctionAgent(
        name='writer',
        description='Shapes the final answer.',
        func=lambda text: f'final draft: {text}',
        capabilities=[AgentCapability(name='write', description='Final answer drafting')],
    )
    reviewer = FunctionAgent(
        name='reviewer',
        description='Reviews the output.',
        func=lambda text: text,
        capabilities=[AgentCapability(name='review', description='Review output')],
    )
    orchestrator = Orchestrator.from_agents([planner, researcher, writer, reviewer])
    return FrameworkRuntime(orchestrator=orchestrator, registry_url=REGISTRY_URL)


def main() -> None:
    uvicorn.run(create_app(build_runtime()), host='127.0.0.1', port=8001)


if __name__ == '__main__':
    main()
