"""Tiny three-agent demo for the framework."""

from __future__ import annotations

from common.agent import FunctionAgent
from orchestrator.orchestrator import Orchestrator


def build_research_team() -> Orchestrator:
    planner = FunctionAgent(
        name='planner',
        func=lambda text: f'Planner: split task -> research -> write | input={text}',
    )
    researcher = FunctionAgent(
        name='researcher',
        func=lambda text: f'Researcher: collected evidence from [{text}]',
    )
    writer = FunctionAgent(
        name='writer',
        func=lambda text: f'Writer: final answer based on [{text}]',
    )
    return Orchestrator.from_agents([planner, researcher, writer])
