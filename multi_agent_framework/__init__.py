"""Compatibility entrypoint for the multi-agent framework."""

from __future__ import annotations

import importlib
import sys


def _alias(old_module: str, new_module: str) -> None:
    module = importlib.import_module(new_module)
    sys.modules.setdefault(old_module, module)
    parent_name, attr_name = old_module.rsplit('.', 1)
    parent_module = sys.modules.get(parent_name)
    if parent_module is not None:
        setattr(parent_module, attr_name, module)


for _old, _new in {
    'multi_agent_framework.agent': 'common.agent',
    'multi_agent_framework.messages': 'common.messages',
    'multi_agent_framework.events': 'common.events',
    'multi_agent_framework.config': 'common.config',
    'multi_agent_framework.observability': 'common.observability',
    'multi_agent_framework.storage': 'common.storage',
    'multi_agent_framework.calculator': 'mcp.calculator',
    'multi_agent_framework.weather': 'mcp.weather',
    'multi_agent_framework.tools': 'mcp.tools',
    'multi_agent_framework.plugins': 'mcp.plugins',
    'multi_agent_framework.bus': 'client.bus',
    'multi_agent_framework.remote_client': 'client.remote_client',
    'multi_agent_framework.registry_client': 'client.registry_client',
    'multi_agent_framework.discovery': 'registry.discovery',
    'multi_agent_framework.registry': 'registry.registry',
    'multi_agent_framework.distributed_registry': 'registry.distributed_registry',
    'multi_agent_framework.registry_api': 'registry.registry_api',
    'multi_agent_framework.router': 'orchestrator.router',
    'multi_agent_framework.orchestrator': 'orchestrator.orchestrator',
    'multi_agent_framework.runtime': 'orchestrator.runtime',
    'multi_agent_framework.default_runtime': 'orchestrator.default_runtime',
    'multi_agent_framework.reviewer': 'orchestrator.reviewer',
    'multi_agent_framework.web': 'server.web',
    'multi_agent_framework.agent_server': 'server.agent_server',
    'multi_agent_framework.request_adapter': 'server.request_adapter',
    'multi_agent_framework.a2a_models': 'a2a.a2a_models',
    'multi_agent_framework.a2a_adapter': 'a2a.a2a_adapter',
    'multi_agent_framework.adapters': 'ai_interface',
    'multi_agent_framework.adapters.pydantic_ai_agent': 'ai_interface.pydantic_ai_agent',
    'multi_agent_framework.examples': 'examples',
    'multi_agent_framework.examples.research_team': 'examples.research_team',
    'multi_agent_framework.examples.plugins': 'examples.plugins',
    'multi_agent_framework.examples.plugins.sample_tools': 'examples.plugins.sample_tools',
}.items():
    _alias(_old, _new)

from common.agent import AgentCapability, BaseAgent, FunctionAgent
from a2a.a2a_models import A2AAgentCard, A2AMessage, A2APart, A2AResponse, A2ATask
from server.agent_server import AgentServerConfig, create_agent_app
from client.bus import AgentTimeoutError, InMemoryMessageBus
from registry.discovery import AgentCard
from common.events import TraceEvent
from common.messages import AgentMessage, MessageRole, new_trace_id
from registry.distributed_registry import AgentDescriptorRecord, DistributedAgentRegistry
from common.observability import CircuitBreaker, FrameworkMetrics, FrameworkObservability, HeartbeatMonitor
from orchestrator.orchestrator import Orchestrator, TaskExecution
from client.remote_client import RemoteAgentClient, RemoteAgentProxy
from orchestrator.runtime import FrameworkRuntime
from mcp.plugins import LoadedPlugin, PluginContext, PluginManager
from orchestrator.router import AgentRouter, RoutingStrategy
from registry.registry import AgentRegistry
from registry.registry_api import AgentRegistrationRequest, HeartbeatRequest, RegistryService, create_registry_app
from client.registry_client import RegistryClient
from common.storage import InMemoryTaskStore, RedisTaskStore, TaskRecord
from mcp.tools import ToolCatalog, ToolDefinition, ToolHit, ToolVectorIndex

__all__ = [
    'AgentCapability',
    'A2AAgentCard',
    'A2AMessage',
    'A2APart',
    'A2AResponse',
    'A2ATask',
    'AgentDescriptorRecord',
    'AgentMessage',
    'AgentRegistry',
    'AgentCard',
    'BaseAgent',
    'CircuitBreaker',
    'FrameworkMetrics',
    'FrameworkObservability',
    'FunctionAgent',
    'FrameworkRuntime',
    'DistributedAgentRegistry',
    'AgentServerConfig',
    'create_agent_app',
    'AgentRouter',
    'AgentTimeoutError',
    'HeartbeatMonitor',
    'InMemoryMessageBus',
    'InMemoryTaskStore',
    'LoadedPlugin',
    'MessageRole',
    'Orchestrator',
    'PluginContext',
    'PluginManager',
    'RemoteAgentClient',
    'RemoteAgentProxy',
    'AgentRegistrationRequest',
    'HeartbeatRequest',
    'RegistryService',
    'RegistryClient',
    'create_registry_app',
    'RedisTaskStore',
    'RoutingStrategy',
    'TaskRecord',
    'TaskExecution',
    'TraceEvent',
    'ToolCatalog',
    'ToolDefinition',
    'ToolHit',
    'ToolVectorIndex',
    'new_trace_id',
]
