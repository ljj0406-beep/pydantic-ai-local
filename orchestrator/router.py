"""Agent routing strategies for the framework."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from random import Random
from threading import Lock
from typing import Iterable

from common.agent import AgentCapability, BaseAgent


class RoutingStrategy(str, Enum):
    SKILL_MATCH = 'skill_match'
    ROUND_ROBIN = 'round_robin'
    RANDOM = 'random'
    LEAST_LOAD = 'least_load'


@dataclass
class _AgentRouteState:
    agent: BaseAgent
    healthy: bool = True
    current_load: int = 0
    last_heartbeat: datetime = field(default_factory=lambda: datetime.now(timezone.utc))


def _capability_name(capability: object) -> str:
    if isinstance(capability, AgentCapability):
        return capability.name
    if isinstance(capability, dict):
        return str(capability.get('name', '')).strip()
    return ''


class AgentRouter:
    def __init__(self, *, strategy: RoutingStrategy = RoutingStrategy.SKILL_MATCH) -> None:
        self._strategy = strategy
        self._agents: dict[str, _AgentRouteState] = {}
        self._round_robin_index = 0
        self._random = Random()
        self._lock = Lock()

    @classmethod
    def from_agents(
        cls,
        agents: Iterable[BaseAgent],
        *,
        strategy: RoutingStrategy = RoutingStrategy.SKILL_MATCH,
    ) -> 'AgentRouter':
        router = cls(strategy=strategy)
        for agent in agents:
            router.add_agent(agent)
        return router

    def add_agent(self, agent: BaseAgent, *, healthy: bool = True, current_load: int = 0) -> BaseAgent:
        with self._lock:
            self._agents[agent.name] = _AgentRouteState(
                agent=agent,
                healthy=bool(getattr(agent, 'healthy', healthy)),
                current_load=max(0, int(getattr(agent, 'current_load', current_load))),
            )
        return agent

    def update_agent_list(self, agents: Iterable[BaseAgent]) -> None:
        with self._lock:
            self._agents = {
                agent.name: _AgentRouteState(
                    agent=agent,
                    healthy=bool(getattr(agent, 'healthy', True)),
                    current_load=max(0, int(getattr(agent, 'current_load', 0))),
                )
                for agent in agents
            }

    def remove_agent(self, agent_name: str) -> bool:
        with self._lock:
            return self._agents.pop(agent_name, None) is not None

    def get_agent(self, agent_name: str) -> BaseAgent | None:
        with self._lock:
            state = self._agents.get(agent_name)
            return state.agent if state else None

    def get_all_agents(self) -> list[BaseAgent]:
        with self._lock:
            return [state.agent for state in self._agents.values()]

    def get_healthy_agents(self) -> list[BaseAgent]:
        with self._lock:
            return [state.agent for state in self._agents.values() if state.healthy]

    def mark_agent_unhealthy(self, agent_name: str) -> None:
        with self._lock:
            state = self._agents.get(agent_name)
            if state is not None:
                state.healthy = False

    def mark_agent_healthy(self, agent_name: str) -> None:
        with self._lock:
            state = self._agents.get(agent_name)
            if state is not None:
                state.healthy = True
                state.last_heartbeat = datetime.now(timezone.utc)

    def is_agent_healthy(self, agent_name: str) -> bool:
        with self._lock:
            state = self._agents.get(agent_name)
            return bool(state and state.healthy)

    def update_heartbeat(self, agent_name: str) -> None:
        with self._lock:
            state = self._agents.get(agent_name)
            if state is not None:
                state.last_heartbeat = datetime.now(timezone.utc)

    def update_agent_load(self, agent_name: str, load: int) -> None:
        with self._lock:
            state = self._agents.get(agent_name)
            if state is not None:
                state.current_load = max(0, load)

    def set_strategy(self, strategy: RoutingStrategy) -> None:
        with self._lock:
            self._strategy = strategy
            self._round_robin_index = 0

    def get_strategy(self) -> RoutingStrategy:
        with self._lock:
            return self._strategy

    def get_agent_count(self) -> int:
        with self._lock:
            return len(self._agents)

    def get_healthy_agent_count(self) -> int:
        with self._lock:
            return sum(1 for state in self._agents.values() if state.healthy)

    def find_agents_by_skill(self, skill: str) -> list[BaseAgent]:
        with self._lock:
            return [
                state.agent
                for state in self._agents.values()
                if self._agent_has_skill(state.agent, skill)
            ]

    def find_agents_by_tags(self, tags: list[str]) -> list[BaseAgent]:
        with self._lock:
            return [
                state.agent
                for state in self._agents.values()
                if self._agent_has_tags(state.agent, tags)
            ]

    def find_healthy_agents_with_skills(self, required_skills: list[str]) -> list[BaseAgent]:
        with self._lock:
            return [
                state.agent
                for state in self._agents.values()
                if state.healthy and self._agent_has_any_skill(state.agent, required_skills)
            ]

    def select_agent(
        self,
        question: str,
        required_skills: list[str] | None = None,
    ) -> BaseAgent | None:
        with self._lock:
            if not self._agents:
                return None

            skills_to_match = [skill.strip() for skill in (required_skills or []) if skill and skill.strip()]
            if not skills_to_match and self._strategy == RoutingStrategy.SKILL_MATCH:
                detected_skill = self._analyze_required_skill(question)
                if detected_skill:
                    skills_to_match.append(detected_skill)

            candidates = [
                state.agent
                for state in self._agents.values()
                if state.healthy and (not skills_to_match or self._agent_has_any_skill(state.agent, skills_to_match))
            ]

            if not candidates:
                candidates = [state.agent for state in self._agents.values() if state.healthy]

            if not candidates:
                return None

            return self._select_by_strategy(candidates)

    def _agent_has_skill(self, agent: BaseAgent, skill: str) -> bool:
        if not skill:
            return False
        for capability in getattr(agent, 'capabilities', []):
            if _capability_name(capability) == skill:
                return True
        return False

    def _agent_has_any_skill(self, agent: BaseAgent, skills: list[str]) -> bool:
        return any(self._agent_has_skill(agent, skill) for skill in skills)

    def _agent_has_tags(self, agent: BaseAgent, tags: list[str]) -> bool:
        agent_tags = {
            tag.strip()
            for tag in getattr(agent, 'tags', [])
            if isinstance(tag, str) and tag.strip()
        }
        if not agent_tags:
            agent_tags = {
                _capability_name(capability)
                for capability in getattr(agent, 'capabilities', [])
                if _capability_name(capability)
            }
        return all(tag in agent_tags for tag in tags)

    def _analyze_required_skill(self, question: str) -> str:
        lowered = question.lower()

        if any(keyword in lowered for keyword in ('plan', 'outline', 'split', 'organize', 'organise')):
            return 'plan'
        if any(keyword in lowered for keyword in ('research', 'evidence', 'investigate', 'lookup', 'search')):
            return 'research'
        if any(keyword in lowered for keyword in ('write', 'draft', 'compose', 'summarize', 'summarise')):
            return 'write'
        if any(keyword in lowered for keyword in ('calculate', 'compute', 'math', 'equation', 'formula', 'calc')):
            return 'calc'
        if any(keyword in lowered for keyword in ('code', 'program', 'debug', 'function')):
            return 'code'
        if any(keyword in lowered for keyword in ('weather', 'forecast')):
            return 'weather'
        if any(keyword in lowered for keyword in ('translate', 'translation')):
            return 'translation'
        return ''

    def _select_by_strategy(self, candidates: list[BaseAgent]) -> BaseAgent:
        if len(candidates) == 1:
            return candidates[0]

        strategy = self._strategy
        if strategy == RoutingStrategy.ROUND_ROBIN:
            return self._select_round_robin(candidates)
        if strategy == RoutingStrategy.RANDOM:
            return self._select_random(candidates)
        if strategy == RoutingStrategy.LEAST_LOAD:
            return self._select_least_load(candidates)
        return self._select_round_robin(candidates)

    def _select_round_robin(self, candidates: list[BaseAgent]) -> BaseAgent:
        index = self._round_robin_index % len(candidates)
        self._round_robin_index += 1
        return candidates[index]

    def _select_random(self, candidates: list[BaseAgent]) -> BaseAgent:
        return self._random.choice(candidates)

    def _select_least_load(self, candidates: list[BaseAgent]) -> BaseAgent:
        candidate_names = {candidate.name for candidate in candidates}
        candidate_states = [
            state
            for state in self._agents.values()
            if state.agent.name in candidate_names
        ]
        candidate_states.sort(key=lambda state: (state.current_load, state.agent.name))
        return candidate_states[0].agent
