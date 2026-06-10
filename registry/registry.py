"""Agent registry."""

from __future__ import annotations

from collections.abc import Iterable

from common.agent import AgentCapability, BaseAgent
from registry.discovery import AgentCard, discover_agent_cards, build_agent_card


class AgentRegistry:
    def __init__(self) -> None:
        self._agents: dict[str, BaseAgent] = {}

    def register(self, agent: BaseAgent) -> BaseAgent:
        self._agents[agent.name] = agent
        return agent

    def register_many(self, agents: Iterable[BaseAgent]) -> None:
        for agent in agents:
            self.register(agent)

    def get(self, name: str) -> BaseAgent:
        return self._agents[name]

    def list(self) -> list[BaseAgent]:
        return list(self._agents.values())

    def agent_card(self, name: str) -> AgentCard:
        return build_agent_card(self.get(name))

    def agent_cards(self) -> list[AgentCard]:
        return [build_agent_card(agent) for agent in self.list()]

    def find_by_capability(self, capability_name: str, *, healthy_only: bool = True) -> list[BaseAgent]:
        return [
            agent
            for agent in self._agents.values()
            for capability in getattr(agent, 'capabilities', [])
            if isinstance(capability, AgentCapability)
            and capability.name == capability_name
            and (not healthy_only or getattr(agent, 'healthy', True))
        ]

    def discover(
        self,
        *,
        capability_name: str | None = None,
        query: str | None = None,
        limit: int = 10,
    ) -> list[AgentCard]:
        return discover_agent_cards(
            self.list(),
            capability_name=capability_name,
            query=query,
            limit=limit,
        )
