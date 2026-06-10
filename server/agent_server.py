"""FastAPI app for running a single Agent as an HTTP service."""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

import httpx
from fastapi import FastAPI

from a2a.a2a_adapter import (
    a2a_message_to_agent_message,
    agent_message_to_a2a_response,
)
from a2a.a2a_models import A2AMessage
from common.agent import AgentCapability, BaseAgent
from common.messages import AgentMessage, MessageRole
from registry.registry_api import AgentRegistrationRequest


logger = logging.getLogger(__name__)


@dataclass
class AgentServerConfig:
    endpoint: str
    registry_url: str = 'http://127.0.0.1:8500'
    heartbeat_interval_seconds: int = 15
    timeout_seconds: float = 15.0


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _capabilities_payload(agent: BaseAgent) -> list[dict[str, str]]:
    payload: list[dict[str, str]] = []
    for capability in getattr(agent, 'capabilities', []):
        if isinstance(capability, AgentCapability):
            payload.append(
                {
                    'name': capability.name,
                    'description': capability.description,
                }
            )
    return payload


def _agent_registration_payload(agent: BaseAgent, config: AgentServerConfig) -> AgentRegistrationRequest:
    return AgentRegistrationRequest(
        name=agent.name,
        description=getattr(agent, 'description', ''),
        endpoint=config.endpoint,
        capabilities=_capabilities_payload(agent),
        tags=list(getattr(agent, 'tags', [])),
        healthy=bool(getattr(agent, 'healthy', True)),
        current_load=max(0, int(getattr(agent, 'current_load', 0))),
        last_heartbeat=datetime.now(timezone.utc),
    )


async def _post_json(url: str, payload: dict[str, Any], *, timeout: float) -> None:
    async with httpx.AsyncClient(timeout=timeout) as client:
        await client.post(url, json=payload)


def create_agent_app(agent: BaseAgent, *, config: AgentServerConfig) -> FastAPI:
    app = FastAPI(title=f'Agent: {agent.name}')
    app.state.agent = agent
    app.state.agent_server_config = config
    app.state.heartbeat_task = None
    app.state.shutdown_event = asyncio.Event()

    async def register_agent() -> None:
        payload = _agent_registration_payload(agent, config)
        try:
            await _post_json(
                f"{config.registry_url.rstrip('/')}/registry/agents/register",
                payload.model_dump(mode='json'),
                timeout=config.timeout_seconds,
            )
        except Exception as exc:  # pragma: no cover - network failure path
            logger.warning('agent registration failed for %s: %s', agent.name, exc)

    async def send_heartbeat() -> None:
        payload = {
            'endpoint': config.endpoint,
            'healthy': bool(getattr(agent, 'healthy', True)),
            'current_load': max(0, int(getattr(agent, 'current_load', 0))),
            'last_heartbeat': _utc_now_iso(),
        }
        try:
            await _post_json(
                f"{config.registry_url.rstrip('/')}/registry/agents/{agent.name}/heartbeat",
                payload,
                timeout=config.timeout_seconds,
            )
        except Exception as exc:  # pragma: no cover - network failure path
            logger.warning('agent heartbeat failed for %s: %s', agent.name, exc)

    async def heartbeat_loop() -> None:
        await send_heartbeat()
        while not app.state.shutdown_event.is_set():
            try:
                await asyncio.wait_for(
                    app.state.shutdown_event.wait(),
                    timeout=config.heartbeat_interval_seconds,
                )
            except asyncio.TimeoutError:
                await send_heartbeat()

    @app.on_event('startup')
    async def on_startup() -> None:
        await register_agent()
        app.state.heartbeat_task = asyncio.create_task(heartbeat_loop())

    @app.on_event('shutdown')
    async def on_shutdown() -> None:
        app.state.shutdown_event.set()
        heartbeat_task = app.state.heartbeat_task
        if heartbeat_task is not None:
            heartbeat_task.cancel()
            try:
                await heartbeat_task
            except asyncio.CancelledError:
                pass

    @app.get('/healthz')
    async def healthz() -> dict[str, str]:
        return {'status': 'ok'}

    @app.post('/a2a/message')
    async def handle_a2a_message(payload: A2AMessage) -> dict[str, Any]:
        try:
            internal_message = a2a_message_to_agent_message(payload)
            result = await agent.handle(internal_message)
            response = agent_message_to_a2a_response(
                result,
                task_id=payload.task_id,
                context_id=payload.context_id,
                status='failed' if result.role is MessageRole.error else 'completed',
                error=result.content if result.role is MessageRole.error else None,
            )
            return response.model_dump(mode='json')
        except Exception as exc:
            internal_message = a2a_message_to_agent_message(payload)
            error_message = internal_message.child(
                sender=agent.name,
                role=MessageRole.error,
                content=f'agent handler failed: {exc}',
                metadata={
                    'error_type': exc.__class__.__name__,
                    'error': str(exc),
                    'timestamp': _utc_now_iso(),
                },
            )
            response = agent_message_to_a2a_response(
                error_message,
                task_id=payload.task_id,
                context_id=payload.context_id,
                status='failed',
                error=str(exc),
            )
            return response.model_dump(mode='json')

    @app.post('/agent/message')
    async def handle_message(payload: AgentMessage) -> dict[str, Any]:
        try:
            result = await agent.handle(payload)
            return result.model_dump(mode='json')
        except Exception as exc:
            error_message = payload.child(
                sender=agent.name,
                role=MessageRole.error,
                content=f'agent handler failed: {exc}',
                metadata={
                    'error_type': exc.__class__.__name__,
                    'error': str(exc),
                    'timestamp': _utc_now_iso(),
                },
            )
            return error_message.model_dump(mode='json')

    return app
