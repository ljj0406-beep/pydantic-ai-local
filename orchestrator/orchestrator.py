"""Task orchestration for multi-agent workflows."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any
from typing import AsyncIterator

from common.agent import BaseAgent
from client.bus import InMemoryMessageBus
from common.events import TraceEvent
from common.messages import AgentMessage, MessageRole
from client.remote_client import RemoteAgentClient
from orchestrator.router import AgentRouter
from registry.registry import AgentRegistry


@dataclass(frozen=True)
class TaskExecution:
    trace_id: str
    status: str
    final_message: AgentMessage
    agent_messages: list[AgentMessage] = field(default_factory=list)
    steps: list[dict[str, Any]] = field(default_factory=list)


class Orchestrator:
    def __init__(
        self,
        *,
        registry: AgentRegistry | None = None,
        bus: InMemoryMessageBus | None = None,
        router: AgentRouter | None = None,
        default_timeout_seconds: float = 15.0,
    ) -> None:
        self.registry = registry or AgentRegistry()
        self.bus = bus or InMemoryMessageBus()
        self.router = router or AgentRouter.from_agents(self.registry.list())
        self.default_timeout_seconds = default_timeout_seconds

    @classmethod
    def from_agents(cls, agents: list[BaseAgent]) -> 'Orchestrator':
        registry = AgentRegistry()
        registry.register_many(agents)
        bus = InMemoryMessageBus()
        orchestrator = cls(registry=registry, bus=bus)
        orchestrator._bind_agents(agents)
        return orchestrator

    def _bind_agents(self, agents: list[BaseAgent]) -> None:
        for agent in agents:
            if not getattr(agent, 'endpoint', ''):
                self.bus.bind(agent.name, agent.handle)

    def register_agent(self, agent: BaseAgent) -> BaseAgent:
        self.registry.register(agent)
        if not getattr(agent, 'endpoint', ''):
            self.bus.bind(agent.name, agent.handle)
        self.router.add_agent(agent)
        return agent

    def _default_agent_sequence(self) -> list[str]:
        preferred = ['planner', 'researcher', 'writer', 'reviewer']
        registry_names = {agent.name for agent in self.registry.list()}
        sequence = [name for name in preferred if name in registry_names]
        if sequence:
            return sequence
        return [agent.name for agent in self.registry.list()]

    async def _dispatch_to_agent(
        self,
        message: AgentMessage,
        *,
        timeout_seconds: float | None = None,
    ) -> AgentMessage:
        if not message.recipient:
            raise ValueError('message.recipient is required')
        agent = self.registry.get(message.recipient)
        endpoint = getattr(agent, 'endpoint', '')
        if endpoint:
            client = RemoteAgentClient(
                endpoint=endpoint,
                agent_name=agent.name,
                timeout_seconds=timeout_seconds or self.default_timeout_seconds,
            )
            return await client.send(message, timeout_seconds=timeout_seconds)
        return await self.bus.request(message, timeout_seconds=timeout_seconds)

    async def run(
        self,
        *,
        agent_name: str | None = None,
        content: str | None = None,
        message: AgentMessage | None = None,
        timeout_seconds: float | None = None,
    ) -> TaskExecution:
        if message is None:
            if content is None:
                raise ValueError('content is required')
            message = AgentMessage.user(content=content, recipient=agent_name)
        elif agent_name and not message.recipient:
            message = message.model_copy(update={'recipient': agent_name})

        if agent_name is None and message.recipient:
            agent_name = message.recipient

        if agent_name is None:
            agents = self._default_agent_sequence()
            if not agents:
                raise ValueError('no agents registered')
            if len(agents) == 1:
                return await self.run(agent_name=agents[0], message=message, timeout_seconds=timeout_seconds)
            return await self.run_sequence(agents=agents, message=message, timeout_seconds=timeout_seconds)

        if content is not None and message.content != content:
            message = message.model_copy(update={'content': content})
        if message.recipient != agent_name:
            message = message.model_copy(update={'recipient': agent_name})
        message.metadata['root_question'] = message.metadata.get('root_question') or message.content
        final_message = await self._dispatch_to_agent(message, timeout_seconds=timeout_seconds)
        return TaskExecution(
            trace_id=message.trace_id,
            status='failed' if final_message.role is MessageRole.error else 'completed',
            final_message=final_message,
            agent_messages=[final_message],
            steps=[final_message.model_dump(mode='json')],
        )

    async def run_by_capability(
        self,
        *,
        capability_name: str,
        content: str | None = None,
        message: AgentMessage | None = None,
        timeout_seconds: float | None = None,
    ) -> TaskExecution:
        if message is None:
            if content is None:
                raise ValueError('content is required')
            message = AgentMessage.user(content=content)

        query = content or message.content
        selected_agent = self.router.select_agent(query, required_skills=[capability_name])
        if selected_agent is not None:
            return await self.run(
                agent_name=selected_agent.name,
                message=message,
                timeout_seconds=timeout_seconds,
            )

        candidates = self.registry.find_by_capability(capability_name)
        if not candidates:
            raise KeyError(f'No agent registered for capability {capability_name}')
        return await self.run(
            agent_name=candidates[0].name,
            message=message,
            timeout_seconds=timeout_seconds,
        )

    async def run_sequence(
        self,
        *,
        agents: list[str],
        content: str | None = None,
        message: AgentMessage | None = None,
        timeout_seconds: float | None = None,
    ) -> TaskExecution:
        agent_messages: list[AgentMessage] = []
        final_message: AgentMessage | None = None
        trace_id: str | None = None

        async for event in self.run_sequence_stream(
            agents=agents,
            content=content,
            message=message,
            timeout_seconds=timeout_seconds,
        ):
            trace_id = event.trace_id
            if event.event_type in {'message', 'error'}:
                agent_messages.append(event.message)
                final_message = event.message

        if trace_id is None or final_message is None:
            raise RuntimeError('sequence execution produced no messages')

        return TaskExecution(
            trace_id=trace_id,
            status='failed' if final_message.role is MessageRole.error else 'completed',
            final_message=final_message,
            agent_messages=agent_messages,
            steps=[message.model_dump(mode='json') for message in agent_messages],
        )

    async def run_sequence_stream(
        self,
        *,
        agents: list[str],
        content: str | None = None,
        message: AgentMessage | None = None,
        timeout_seconds: float | None = None,
    ) -> AsyncIterator[TraceEvent]:
        if not agents:
            raise ValueError('agents must not be empty')

        if message is None:
            if content is None:
                raise ValueError('content is required')
            current_message = AgentMessage.user(content=content, recipient=agents[0])
        else:
            current_message = message
            if current_message.recipient != agents[0]:
                current_message = current_message.model_copy(update={'recipient': agents[0]})
        if content is not None and current_message.content != content:
            current_message = current_message.model_copy(update={'content': content})
        current_message.metadata['root_question'] = current_message.metadata.get('root_question') or current_message.content
        trace_id = current_message.trace_id
        agent_messages: list[AgentMessage] = []
        status = 'completed'

        for index, agent_name in enumerate(agents):
            if index > 0:
                root_question = current_message.metadata.get('root_question', content)
                metadata = dict(current_message.metadata)
                metadata['root_question'] = root_question
                current_message = current_message.child(
                    role=MessageRole.agent,
                    sender=current_message.sender,
                    recipient=agent_name,
                    content=current_message.content,
                    metadata=metadata,
                )
            current_message = await self._dispatch_to_agent(current_message, timeout_seconds=timeout_seconds)
            current_message.metadata['root_question'] = current_message.metadata.get('root_question') or current_message.content
            agent_messages.append(current_message)
            if current_message.role is MessageRole.error:
                status = 'failed'
                yield TraceEvent(
                    event_type='error',
                    trace_id=trace_id,
                    sequence=index + 1,
                    agent_name=current_message.sender,
                    message=current_message,
                    status='failed',
                    metadata={'error': current_message.content},
                )
                break
            yield TraceEvent(
                event_type='message',
                trace_id=trace_id,
                sequence=index + 1,
                agent_name=current_message.sender,
                message=current_message,
                status='running' if index < len(agents) - 1 else 'completed',
            )

        yield TraceEvent(
            event_type='final',
            trace_id=trace_id,
            sequence=len(agent_messages) + 1,
            agent_name=current_message.sender,
            message=current_message,
            status=status,
        )
