import asyncio

import pytest

from multi_agent_framework.bus import AgentTimeoutError, InMemoryMessageBus
from multi_agent_framework.messages import AgentMessage


def test_message_bus_times_out_slow_handler():
    async def run() -> None:
        bus = InMemoryMessageBus()

        async def slow_handler(message: AgentMessage) -> AgentMessage:
            await asyncio.sleep(0.05)
            return message.child(sender='slow', content='done')

        await bus.subscribe('slow', slow_handler)

        with pytest.raises(AgentTimeoutError):
            await bus.request(AgentMessage.user(recipient='slow', content='hello'), timeout_seconds=0.001)

    asyncio.run(run())
