"""Runtime state and task storage for the control plane."""

from __future__ import annotations

import os
import inspect
from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any, AsyncIterator
from uuid import uuid4

from common.agent import AgentCapability, BaseAgent
from client.remote_client import RemoteAgentProxy
from client.registry_client import RegistryClient
from common.messages import AgentMessage, MessageRole
from common.observability import FrameworkObservability
from mcp.plugins import PluginManager, ToolHandler
from orchestrator.orchestrator import Orchestrator, TaskExecution
from common.storage import TaskRecord, TaskStore, create_task_store, utc_now_iso
from mcp.tools import ToolCatalog, ToolDefinition, ToolHit, ToolVectorIndex, build_default_tool_catalog
from mcp.calculator import is_calculation_query
from mcp.calculator import calculate_expression
from mcp.weather import is_weather_query
from mcp.weather import query_weather


_FRAMEWORK_TOOL_KEYWORDS = (
    '工具',
    'tool',
    'trace',
    'task',
    'agent',
    'redis',
    '路由',
    '编排',
    '调度',
    '追踪',
    '历史',
    '注册',
    '健康',
    '心跳',
    '插件',
    '流式',
    'a2a',
    'mcp',
    '协议',
    '召回',
    'runtime',
    'orchestrator',
    'registry',
    'api',
)


@dataclass
class FrameworkRuntime:
    orchestrator: Orchestrator
    task_store: TaskStore = field(default_factory=create_task_store)
    tool_catalog: ToolCatalog = field(default_factory=build_default_tool_catalog)
    observability: FrameworkObservability = field(default_factory=FrameworkObservability)
    plugin_manager: PluginManager = field(default_factory=PluginManager)
    registry_url: str | None = os.getenv('MULTI_AGENT_REGISTRY_URL')
    tool_index: ToolVectorIndex = field(init=False)
    tool_handlers: dict[str, ToolHandler] = field(default_factory=dict, init=False)

    def __post_init__(self) -> None:
        self.tool_index = ToolVectorIndex.from_catalog(self.tool_catalog)
        for agent in self.orchestrator.registry.list():
            self.observability.heartbeat.mark_alive(agent.name)
        plugin_dir = os.getenv('MULTI_AGENT_PLUGIN_DIR')
        if plugin_dir:
            self.load_plugins(Path(plugin_dir))

    @classmethod
    def from_agents(cls, agents: list[BaseAgent]) -> 'FrameworkRuntime':
        return cls(orchestrator=Orchestrator.from_agents(agents))

    async def sync_remote_agents(self, capability_name: str | None = None) -> list[str]:
        if not self.registry_url:
            return []

        try:
            cards = await RegistryClient(self.registry_url).discover(capability=capability_name, limit=10)
        except Exception as exc:
            self.observability.metrics.last_error = f'registry sync failed: {exc}'
            return []

        synced: list[str] = []
        registry_names = {agent.name for agent in self.orchestrator.registry.list()}
        for card in cards:
            if not card.endpoint or not card.healthy:
                continue
            if card.name in registry_names:
                existing = self.orchestrator.registry.get(card.name)
                if getattr(existing, 'endpoint', ''):
                    existing.endpoint = card.endpoint
                    existing.description = card.description
                    existing.capabilities = [
                        AgentCapability(name=item['name'], description=item.get('description', ''))
                        for item in card.capabilities
                        if item.get('name')
                    ]
                    existing.tags = list(card.tags)
                    existing.healthy = card.healthy
                    existing.current_load = card.current_load
                    existing.last_heartbeat = card.last_heartbeat.isoformat() if card.last_heartbeat else None
                    self.orchestrator.router.add_agent(existing)
                continue

            proxy = RemoteAgentProxy(
                name=card.name,
                endpoint=card.endpoint,
                description=card.description,
                capabilities=[
                    AgentCapability(name=item['name'], description=item.get('description', ''))
                    for item in card.capabilities
                    if item.get('name')
                ],
                tags=list(card.tags),
                healthy=card.healthy,
                current_load=card.current_load,
                last_heartbeat=card.last_heartbeat.isoformat() if card.last_heartbeat else None,
            )
            self.orchestrator.register_agent(proxy)
            synced.append(proxy.name)

        return synced

    def _resolve_request_message(
        self,
        *,
        request_message: AgentMessage | None,
        content: str | None,
        agents: list[str] | None,
        capability_name: str | None,
        context_id: str | None,
        task_id: str | None,
    ) -> tuple[AgentMessage, str, list[str] | None, str | None, str | None, str | None]:
        if request_message is None:
            if content is None:
                raise ValueError('content is required')
            metadata: dict[str, Any] = {}
            if context_id:
                metadata['context_id'] = context_id
            if task_id:
                metadata['task_id'] = task_id
            if capability_name:
                metadata['capability'] = capability_name
            if agents:
                metadata['agents'] = agents
            message = AgentMessage.user(
                content=content,
                recipient=agents[0] if agents and len(agents) == 1 else None,
            )
            message.metadata.update(metadata)
            return message, content, agents, capability_name, context_id, task_id

        metadata = request_message.metadata
        resolved_content = request_message.content
        if agents is None:
            raw_agents = metadata.get('agents')
            if isinstance(raw_agents, list):
                agents = [
                    str(item).strip()
                    for item in raw_agents
                    if str(item).strip()
                ] or None
        if not agents and request_message.recipient:
            agents = [request_message.recipient]

        if capability_name is None:
            capability = metadata.get('capability') or metadata.get('capability_name')
            if isinstance(capability, str) and capability.strip():
                capability_name = capability.strip()

        if context_id is None:
            raw_context_id = metadata.get('context_id')
            context_id = str(raw_context_id).strip() if raw_context_id else request_message.trace_id
        if task_id is None:
            raw_task_id = metadata.get('task_id')
            task_id = str(raw_task_id).strip() if raw_task_id else None

        return request_message, resolved_content, agents, capability_name, context_id, task_id

    async def submit_task(
        self,
        *,
        content: str | None = None,
        request_message: AgentMessage | None = None,
        agents: list[str] | None = None,
        capability_name: str | None = None,
        context_id: str | None = None,
        task_id: str | None = None,
    ) -> TaskRecord:
        self.observability.metrics.tasks_submitted += 1
        self.observability.metrics.last_task_at = utc_now_iso()
        if not self.observability.circuit_breaker.allow_request():
            self.observability.metrics.tasks_failed += 1
            self.observability.metrics.last_error = 'circuit breaker is open'
            raise RuntimeError('circuit breaker is open')

        base_message, content, agents, capability_name, context_id, task_id = self._resolve_request_message(
            request_message=request_message,
            content=content,
            agents=agents,
            capability_name=capability_name,
            context_id=context_id,
            task_id=task_id,
        )

        inferred_capability = capability_name
        if inferred_capability is None:
            if is_calculation_query(content):
                inferred_capability = 'calc'
            elif is_weather_query(content):
                inferred_capability = 'weather'
        if inferred_capability:
            await self.sync_remote_agents(inferred_capability)

        agent_names = self._resolve_agent_names(content=content, agents=agents, capability_name=capability_name)
        selected_tools = self.recommend_tools(content, limit=4)
        augmented_content = self._augment_content_with_tools(content, selected_tools)
        resolved_context_id = (context_id or '').strip() or None
        execution_message = base_message.model_copy(update={'content': augmented_content})

        try:
            if capability_name:
                execution = await self.orchestrator.run_by_capability(capability_name=capability_name, message=execution_message)
                agent_names = [execution.final_message.sender]
            elif len(agent_names) == 1:
                execution = await self.orchestrator.run(agent_name=agent_names[0], message=execution_message)
            else:
                execution = await self.orchestrator.run_sequence(agents=agent_names, message=execution_message)
            self.observability.circuit_breaker.record_success()
        except Exception as exc:
            self.observability.circuit_breaker.record_failure()
            self.observability.metrics.last_error = str(exc) or exc.__class__.__name__
            user_message = execution_message
            error_message = user_message.child(
                sender='orchestrator',
                role=MessageRole.error,
                content=f'Task failed: {exc}',
                metadata={
                    'error_type': exc.__class__.__name__,
                },
            )
            execution = TaskExecution(
                trace_id=user_message.trace_id,
                status='failed',
                final_message=error_message,
                agent_messages=[user_message, error_message],
            )

        if execution.status == 'completed':
            self.observability.metrics.tasks_completed += 1
        else:
            self.observability.metrics.tasks_failed += 1
        self._record_execution_metrics(execution)
        task_id = (task_id or '').strip() or uuid4().hex
        updated_at = utc_now_iso()
        record = TaskRecord(
            task_id=task_id,
            content=content,
            agents=agent_names,
            trace_id=execution.trace_id,
            status=execution.status,
            execution=execution,
            created_at=utc_now_iso(),
            context_id=resolved_context_id or execution.trace_id,
            input=content,
            updated_at=updated_at,
            steps=[message.model_dump(mode='json') for message in execution.agent_messages],
            final_result=execution.final_message.model_dump(mode='json'),
            error=execution.final_message.content if execution.status == 'failed' else None,
        )
        self.task_store.save(record)
        return record

    async def stream_task(
        self,
        *,
        content: str | None = None,
        request_message: AgentMessage | None = None,
        agents: list[str] | None = None,
        capability_name: str | None = None,
        context_id: str | None = None,
        task_id: str | None = None,
    ) -> AsyncIterator[dict[str, Any]]:
        self.observability.metrics.stream_requests += 1
        self.observability.metrics.tasks_submitted += 1
        self.observability.metrics.last_task_at = utc_now_iso()
        if not self.observability.circuit_breaker.allow_request():
            self.observability.metrics.tasks_failed += 1
            self.observability.metrics.last_error = 'circuit breaker is open'
            raise RuntimeError('circuit breaker is open')

        base_message, content, agents, capability_name, context_id, task_id = self._resolve_request_message(
            request_message=request_message,
            content=content,
            agents=agents,
            capability_name=capability_name,
            context_id=context_id,
            task_id=task_id,
        )

        inferred_capability = capability_name
        if inferred_capability is None:
            if is_calculation_query(content):
                inferred_capability = 'calc'
            elif is_weather_query(content):
                inferred_capability = 'weather'
        if inferred_capability:
            await self.sync_remote_agents(inferred_capability)

        agent_names = self._resolve_agent_names(content=content, agents=agents, capability_name=capability_name)
        selected_tools = self.recommend_tools(content, limit=4)
        augmented_content = self._augment_content_with_tools(content, selected_tools)
        task_id = (task_id or '').strip() or uuid4().hex
        resolved_context_id = (context_id or '').strip() or None
        execution_message = base_message.model_copy(update={'content': augmented_content})
        agent_messages: list[AgentMessage] = []
        execution: TaskExecution | None = None
        status = 'running'

        try:
            async for event in self.orchestrator.run_sequence_stream(agents=agent_names, message=execution_message):
                payload = event.to_payload()
                payload['task_id'] = task_id
                payload['agents'] = agent_names
                payload['selected_tools'] = [hit.to_payload() for hit in selected_tools]
                payload['context_id'] = resolved_context_id or event.trace_id
                if event.event_type == 'message':
                    agent_messages.append(event.message)
                yield payload

            if not agent_messages:
                raise RuntimeError('stream produced no agent messages')

            execution = TaskExecution(
                trace_id=agent_messages[0].trace_id,
                status='completed',
                final_message=agent_messages[-1],
                agent_messages=agent_messages,
            )
            status = 'completed'
            self.observability.circuit_breaker.record_success()
        except Exception as exc:
            self.observability.circuit_breaker.record_failure()
            self.observability.metrics.last_error = str(exc) or exc.__class__.__name__
            user_message = execution_message
            error_message = user_message.child(
                sender='orchestrator',
                role=MessageRole.error,
                content=f'Task failed: {exc}',
                metadata={
                    'error_type': exc.__class__.__name__,
                },
            )
            execution = TaskExecution(
                trace_id=user_message.trace_id,
                status='failed',
                final_message=error_message,
                agent_messages=[user_message, error_message],
            )
            status = 'failed'
            yield {
                'event_type': 'error',
                'task_id': task_id,
                'trace_id': execution.trace_id,
                'context_id': resolved_context_id or execution.trace_id,
                'status': status,
                'agents': agent_names,
                'selected_tools': [hit.to_payload() for hit in selected_tools],
                'message': error_message.model_dump(mode='json'),
            }

        if execution is None:
            raise RuntimeError('streaming execution failed before execution state was built')

        if status == 'completed':
            self.observability.metrics.tasks_completed += 1
        else:
            self.observability.metrics.tasks_failed += 1
        self._record_execution_metrics(execution)
        updated_at = utc_now_iso()
        record = TaskRecord(
            task_id=task_id,
            content=content,
            agents=agent_names,
            trace_id=execution.trace_id,
            status=status,
            execution=execution,
            created_at=updated_at,
            context_id=resolved_context_id or execution.trace_id,
            input=content,
            updated_at=updated_at,
            steps=[message.model_dump(mode='json') for message in execution.agent_messages],
            final_result=execution.final_message.model_dump(mode='json'),
            error=execution.final_message.content if status == 'failed' else None,
        )
        self.task_store.save(record)
        yield {
            'event_type': 'stored',
            'task_id': task_id,
            'trace_id': execution.trace_id,
            'context_id': record.context_id,
            'trace_view_url': f'/trace/{execution.trace_id}',
            'status': status,
            'agents': agent_names,
            'selected_tools': [hit.to_payload() for hit in selected_tools],
        }

    def recent_tasks(self, limit: int = 20) -> list[TaskRecord]:
        return self.task_store.recent(limit=limit)

    def get_task(self, task_id: str) -> TaskRecord:
        return self.task_store.get_task(task_id)

    def get_trace(self, trace_id: str) -> TaskRecord:
        return self.task_store.get_trace(trace_id)

    def agent_summaries(self) -> list[dict[str, Any]]:
        return self.agent_cards()

    def trace_messages(self, trace_id: str) -> list[AgentMessage]:
        return self.get_trace(trace_id).execution.agent_messages

    def discover_agents(
        self,
        *,
        capability_name: str | None = None,
        query: str | None = None,
        limit: int = 10,
    ) -> list[dict[str, Any]]:
        return [
            card.to_payload()
            for card in self.orchestrator.registry.discover(
                capability_name=capability_name,
                query=query,
                limit=limit,
            )
        ]

    def agent_cards(self) -> list[dict[str, Any]]:
        return [card.to_payload() for card in self.orchestrator.registry.agent_cards()]

    def metrics_payload(self) -> dict[str, Any]:
        return self.observability.metrics.to_payload()

    def health_payload(self) -> dict[str, Any]:
        agent_names = [agent.name for agent in self.orchestrator.registry.list()]
        return self.observability.to_payload(agent_names)

    def tool_catalog_payload(self) -> list[dict[str, Any]]:
        return [tool.to_payload() for tool in self.tool_catalog.list()]

    def plugins_payload(self) -> list[dict[str, Any]]:
        return [plugin.to_payload() for plugin in self.plugin_manager.list_plugins()]

    def load_plugins(self, directory: str | Path) -> list[dict[str, Any]]:
        loaded_plugins, context = self.plugin_manager.load_directory(directory)
        for name, (definition, handler) in context.tools.items():
            self.register_tool(definition, handler)
        for agent in context.agents:
            self.register_agent(agent)
        return [plugin.to_payload() for plugin in loaded_plugins]

    def register_tool(self, definition: ToolDefinition, handler: ToolHandler) -> None:
        self.tool_catalog.register(definition)
        self.tool_handlers[definition.name] = handler
        self.tool_index = ToolVectorIndex.from_catalog(self.tool_catalog)

    def register_agent(self, agent: BaseAgent) -> None:
        self.orchestrator.register_agent(agent)
        self.observability.heartbeat.mark_alive(agent.name)

    def recommend_tools(self, query: str, *, limit: int = 5) -> list[ToolHit]:
        if not self._should_recommend_tools(query):
            return []

        hits = self.tool_index.search(query, top_k=max(limit * 2, limit))
        if is_calculation_query(query):
            filtered_hits = [hit for hit in hits if hit.tool.name != 'weather_query']
            return filtered_hits[:limit]
        if is_weather_query(query):
            filtered_hits = [hit for hit in hits if hit.tool.name != 'calculator_query']
            return filtered_hits[:limit]

        filtered_hits = [
            hit
            for hit in hits
            if hit.tool.name not in {'weather_query', 'calculator_query'}
        ]
        return filtered_hits[:limit]

    def recommend_tools_payload(self, query: str, *, limit: int = 5) -> list[dict[str, Any]]:
        return [hit.to_payload() for hit in self.recommend_tools(query, limit=limit)]

    def call_tool(self, name: str, arguments: dict[str, Any] | None = None) -> dict[str, Any]:
        arguments = arguments or {}
        self.observability.metrics.tool_calls += 1
        if name in self.tool_handlers:
            handler = self.tool_handlers[name]
            result = handler(arguments)
            if inspect.isawaitable(result):
                raise RuntimeError('async plugin tool handlers are not supported yet')
            return {'name': name, 'output': result}
        if name == 'weather_query':
            text = str(arguments.get('text') or arguments.get('query') or arguments.get('location') or '')
            return {'name': name, 'output': query_weather(text)}
        if name == 'calculator_query':
            text = str(arguments.get('text') or arguments.get('expression') or arguments.get('query') or '')
            return {'name': name, 'output': calculate_expression(text)}
        if name == 'agent_discovery':
            return {
                'name': name,
                'output': self.discover_agents(
                    capability_name=arguments.get('capability'),
                    query=arguments.get('query'),
                    limit=int(arguments.get('limit') or 10),
                ),
            }
        if name == 'trace_lookup':
            trace_id = str(arguments.get('trace_id') or '')
            record = self.get_trace(trace_id)
            return {'name': name, 'output': record.to_payload()}
        if name == 'task_history':
            limit = int(arguments.get('limit') or 20)
            return {'name': name, 'output': [record.to_payload() for record in self.recent_tasks(limit=limit)]}
        if name == 'task_stream':
            return {'name': name, 'output': {'stream_endpoint': '/api/tasks/stream'}}
        if name == 'redis_store':
            return {'name': name, 'output': {'store_type': self.task_store.__class__.__name__}}
        raise KeyError(f'unknown tool: {name}')

    def _augment_content_with_tools(self, content: str, selected_tools: list[ToolHit]) -> str:
        if not selected_tools:
            return content

        lines = [content.strip(), '', '参考工具（仅供检索，不是任务本身）：']
        for index, hit in enumerate(selected_tools, start=1):
            tool = hit.tool
            lines.append(f'{index}. {tool.name} - {tool.description}')
            if tool.schema:
                lines.append(f'   schema: {json.dumps(tool.schema, ensure_ascii=False)}')
        lines.append('')
        lines.append('请优先回答上面的当前问题，只有在需要时再参考下方工具。')
        return '\n'.join(lines)

    def _should_recommend_tools(self, query: str) -> bool:
        if is_calculation_query(query) or is_weather_query(query):
            return True

        lowered = query.lower()
        return any(keyword in lowered or keyword in query for keyword in _FRAMEWORK_TOOL_KEYWORDS)

    def _resolve_agent_names(
        self,
        *,
        content: str,
        agents: list[str] | None,
        capability_name: str | None,
    ) -> list[str]:
        if capability_name:
            agent_names = [agent.name for agent in self.orchestrator.registry.find_by_capability(capability_name)]
            if not agent_names:
                agent_names = []
        elif agents:
            agent_names = agents
            if is_calculation_query(content):
                calc_route = self._calculator_route()
                if calc_route:
                    return self._append_reviewer(calc_route)
            if is_weather_query(content):
                weather_route = self._weather_route()
                if weather_route:
                    return self._append_reviewer(weather_route)
        else:
            registry_names = {agent.name for agent in self.orchestrator.registry.list()}
            default_names = [
                name
                for name in ['planner', 'researcher', 'writer', 'reviewer']
                if name in registry_names
            ]
            agent_names = agents or default_names or [agent.name for agent in self.orchestrator.registry.list()]
            if is_calculation_query(content):
                calc_route = self._calculator_route()
                if calc_route:
                    return self._append_reviewer(calc_route)
            if is_weather_query(content):
                weather_route = self._weather_route()
                if weather_route:
                    return self._append_reviewer(weather_route)

        if not agent_names and not capability_name:
            raise ValueError('no agents registered')
        return self._append_reviewer(agent_names)

    def _weather_route(self) -> list[str]:
        weather_agents = [agent.name for agent in self.orchestrator.registry.find_by_capability('weather')]
        if not weather_agents:
            weather_agents = [
                agent.name
                for agent in self.orchestrator.registry.list()
                if getattr(agent, 'name', '') == 'weather'
            ]
        if weather_agents and 'writer' in {agent.name for agent in self.orchestrator.registry.list()}:
            return [weather_agents[0], 'writer']
        if weather_agents:
            return [weather_agents[0]]
        return []

    def _calculator_route(self) -> list[str]:
        calculator_agents = [agent.name for agent in self.orchestrator.registry.find_by_capability('calc')]
        if not calculator_agents:
            calculator_agents = [
                agent.name
                for agent in self.orchestrator.registry.list()
                if getattr(agent, 'name', '') == 'calculator'
            ]
        if calculator_agents:
            return [calculator_agents[0]]
        return []

    def _append_reviewer(self, agent_names: list[str]) -> list[str]:
        registry_names = {agent.name for agent in self.orchestrator.registry.list()}
        if 'reviewer' not in registry_names or 'reviewer' in agent_names:
            return agent_names
        if not agent_names:
            return agent_names
        return [*agent_names, 'reviewer']

    def _record_execution_metrics(self, execution: TaskExecution) -> None:
        self.observability.metrics.agent_messages += len(execution.agent_messages)
        registered_agents = {agent.name for agent in self.orchestrator.registry.list()}
        for message in execution.agent_messages:
            if message.sender in registered_agents:
                self.observability.heartbeat.mark_alive(message.sender)
