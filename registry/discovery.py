"""Agent discovery and card models."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from common.agent import AgentCapability, BaseAgent


@dataclass(frozen=True)
class AgentCard:
    name: str
    kind: str
    description: str
    capabilities: list[dict[str, str]]
    labels: list[str] = field(default_factory=list)
    score: float = 0.0

    def to_payload(self) -> dict[str, Any]:
        return {
            'name': self.name,
            'kind': self.kind,
            'description': self.description,
            'capabilities': self.capabilities,
            'labels': self.labels,
            'score': self.score,
        }


def _agent_kind(agent: BaseAgent) -> str:
    return agent.__class__.__name__


def _agent_description(agent: BaseAgent) -> str:
    description = getattr(agent, 'description', '')
    return description or f'{agent.name} agent'


def build_agent_card(agent: BaseAgent, *, score: float = 0.0) -> AgentCard:
    capabilities: list[dict[str, str]] = []
    labels: list[str] = []
    for capability in getattr(agent, 'capabilities', []):
        if isinstance(capability, AgentCapability):
            capabilities.append(
                {
                    'name': capability.name,
                    'description': capability.description,
                }
            )
            labels.append(capability.name)

    return AgentCard(
        name=agent.name,
        kind=_agent_kind(agent),
        description=_agent_description(agent),
        capabilities=capabilities,
        labels=labels,
        score=score,
    )


def _match_score(text: str, query: str) -> float:
    if not query:
        return 0.0
    lowered_text = text.lower()
    lowered_query = query.lower()
    if lowered_query in lowered_text:
        return 5.0
    score = 0.0
    for token in lowered_query.split():
        if token and token in lowered_text:
            score += 1.0
    return score


def score_agent(agent: BaseAgent, *, capability_name: str | None = None, query: str | None = None) -> float:
    score = 0.0
    capability_name = (capability_name or '').strip()
    query = (query or '').strip()

    if capability_name:
        for capability in getattr(agent, 'capabilities', []):
            if isinstance(capability, AgentCapability) and capability.name == capability_name:
                score += 10.0
                break

    if query:
        parts = [
            agent.name,
            _agent_description(agent),
            ' '.join(capability.name for capability in getattr(agent, 'capabilities', []) if isinstance(capability, AgentCapability)),
            ' '.join(capability.description for capability in getattr(agent, 'capabilities', []) if isinstance(capability, AgentCapability)),
        ]
        score += sum(_match_score(part, query) for part in parts)

    return score


def discover_agent_cards(
    agents: list[BaseAgent],
    *,
    capability_name: str | None = None,
    query: str | None = None,
    limit: int = 10,
) -> list[AgentCard]:
    ranked: list[AgentCard] = []
    for agent in agents:
        score = score_agent(agent, capability_name=capability_name, query=query)
        if capability_name and score <= 0:
            continue
        ranked.append(build_agent_card(agent, score=score))

    ranked.sort(key=lambda card: (-card.score, card.name))
    return ranked[: max(0, limit)]
