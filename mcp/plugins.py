"""Dynamic plugin loading for tools and agents."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
import importlib.util
from pathlib import Path
from types import ModuleType
from typing import Any

from common.agent import BaseAgent
from mcp.tools import ToolDefinition


ToolHandler = Callable[[dict[str, Any]], Any]


@dataclass
class PluginContext:
    tools: dict[str, tuple[ToolDefinition, ToolHandler]] = field(default_factory=dict)
    agents: list[BaseAgent] = field(default_factory=list)

    def register_tool(self, definition: ToolDefinition, handler: ToolHandler) -> None:
        self.tools[definition.name] = (definition, handler)

    def register_agent(self, agent: BaseAgent) -> None:
        self.agents.append(agent)


@dataclass(frozen=True)
class LoadedPlugin:
    name: str
    path: str
    tools: list[str] = field(default_factory=list)
    agents: list[str] = field(default_factory=list)

    def to_payload(self) -> dict[str, Any]:
        return {
            'name': self.name,
            'path': self.path,
            'tools': self.tools,
            'agents': self.agents,
        }


class PluginManager:
    def __init__(self) -> None:
        self._plugins: list[LoadedPlugin] = []

    def list_plugins(self) -> list[LoadedPlugin]:
        return list(self._plugins)

    def load_directory(self, directory: str | Path) -> tuple[list[LoadedPlugin], PluginContext]:
        plugin_dir = Path(directory)
        context = PluginContext()
        loaded: list[LoadedPlugin] = []
        if not plugin_dir.exists():
            return loaded, context

        for path in sorted(plugin_dir.glob('*.py')):
            if path.name.startswith('_'):
                continue
            plugin, plugin_context = self.load_file(path)
            loaded.append(plugin)
            for name, handler_pair in plugin_context.tools.items():
                context.tools[name] = handler_pair
            context.agents.extend(plugin_context.agents)

        return loaded, context

    def load_file(self, path: str | Path) -> tuple[LoadedPlugin, PluginContext]:
        plugin_path = Path(path)
        module = self._load_module(plugin_path)
        context = PluginContext()

        register = getattr(module, 'register', None)
        if not callable(register):
            raise ValueError(f'plugin {plugin_path} must define register(context)')

        register(context)
        plugin_name = str(getattr(module, 'PLUGIN_NAME', plugin_path.stem))
        plugin = LoadedPlugin(
            name=plugin_name,
            path=str(plugin_path),
            tools=sorted(context.tools),
            agents=sorted(agent.name for agent in context.agents),
        )
        self._plugins.append(plugin)
        return plugin, context

    def _load_module(self, path: Path) -> ModuleType:
        module_name = f'multi_agent_plugin_{path.stem}_{abs(hash(path))}'
        spec = importlib.util.spec_from_file_location(module_name, path)
        if spec is None or spec.loader is None:
            raise ValueError(f'cannot load plugin module: {path}')
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
