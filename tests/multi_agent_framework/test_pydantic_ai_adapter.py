import json
import asyncio

from multi_agent_framework.adapters.pydantic_ai_agent import PydanticAIAgent
from multi_agent_framework.messages import AgentMessage


class FakeRunResult:
    def __init__(self, output: str) -> None:
        self.output = output
        self.run_id = 'run-123'
        self.usage = {'requests': 1}


class FakePydanticAgent:
    def __init__(self) -> None:
        self.calls: list[tuple[str, dict[str, object]]] = []

    async def run(self, user_prompt: str, **kwargs):
        self.calls.append((user_prompt, kwargs))
        return FakeRunResult(output=f'llm: {user_prompt}')


def test_pydantic_ai_adapter_wraps_output_and_metadata():
    async def run() -> None:
        fake_agent = FakePydanticAgent()
        adapter = PydanticAIAgent(name='planner', agent=fake_agent)

        result = await adapter.handle(AgentMessage.user(content='写一个计划'))

        assert result.sender == 'planner'
        assert result.content == 'llm: 写一个计划'
        assert result.metadata['adapter'] == 'pydantic_ai'
        assert result.metadata['run_id'] == 'run-123'
        assert fake_agent.calls[0][0] == '写一个计划'

    asyncio.run(run())


def test_pydantic_ai_adapter_serializes_structured_output():
    class StructuredOutput:
        def model_dump(self) -> dict[str, object]:
            return {
                'objective': 'build a framework',
                'steps': ['plan', 'research', 'write'],
            }

    class StructuredRunResult:
        def __init__(self) -> None:
            self.output = StructuredOutput()
            self.run_id = 'run-456'
            self.usage = {'requests': 2}

    class StructuredPydanticAgent:
        async def run(self, user_prompt: str, **kwargs):
            return StructuredRunResult()

    async def run() -> None:
        adapter = PydanticAIAgent(name='planner', agent=StructuredPydanticAgent())
        result = await adapter.handle(AgentMessage.user(content='make a plan'))

        assert json.loads(result.content) == {
            'objective': 'build a framework',
            'steps': ['plan', 'research', 'write'],
        }
        assert result.metadata['run_id'] == 'run-456'

    asyncio.run(run())
