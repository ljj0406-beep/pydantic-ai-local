"""Tool metadata and vector retrieval for RAG-style tool selection."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
import hashlib
import json
import math
import re
import logging
from typing import Any


TOKEN_PATTERN = re.compile(r'[A-Za-z0-9\u4e00-\u9fff]+')
logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ToolDefinition:
    name: str
    description: str
    schema: dict[str, Any] = field(default_factory=dict)
    source: str = 'builtin'
    tags: list[str] = field(default_factory=list)

    @property
    def parameters_schema(self) -> dict[str, Any]:
        return self.schema

    def to_text(self) -> str:
        schema_text = json.dumps(self.schema, ensure_ascii=False, sort_keys=True) if self.schema else ''
        tags_text = ' '.join(self.tags)
        return ' '.join(part for part in [self.name, self.description, self.source, tags_text, schema_text] if part)

    def to_payload(self) -> dict[str, Any]:
        return {
            'name': self.name,
            'description': self.description,
            'schema': self.schema,
            'parameters_schema': self.schema,
            'source': self.source,
            'tags': self.tags,
        }


@dataclass(frozen=True)
class ToolHit:
    tool: ToolDefinition
    score: float

    def to_payload(self) -> dict[str, Any]:
        return {
            'name': self.tool.name,
            'description': self.tool.description,
            'schema': self.tool.schema,
            'parameters_schema': self.tool.parameters_schema,
            'source': self.tool.source,
            'tags': self.tool.tags,
            'score': self.score,
        }


class ToolCatalog:
    def __init__(self, tools: list[ToolDefinition] | None = None) -> None:
        self._tools: dict[str, ToolDefinition] = {}
        for tool in tools or []:
            self.register(tool)

    def register(self, tool: ToolDefinition) -> ToolDefinition:
        self._tools[tool.name] = tool
        return tool

    def register_many(self, tools: list[ToolDefinition]) -> None:
        for tool in tools:
            self.register(tool)

    def list(self) -> list[ToolDefinition]:
        return list(self._tools.values())

    def get(self, name: str) -> ToolDefinition:
        return self._tools[name]


class HashingTextEmbedder:
    def __init__(self, dimension: int = 256) -> None:
        self.dimension = dimension

    def embed(self, text: str) -> dict[int, float]:
        tokens = self._tokenize(text)
        counts: Counter[int] = Counter()
        for token in tokens:
            counts[self._hash(token)] += 1
        if not counts:
            return {}
        norm = math.sqrt(sum(value * value for value in counts.values()))
        return {index: value / norm for index, value in counts.items()}

    def similarity(self, left: dict[int, float], right: dict[int, float]) -> float:
        if not left or not right:
            return 0.0
        if len(left) > len(right):
            left, right = right, left
        return sum(value * right.get(index, 0.0) for index, value in left.items())

    def _tokenize(self, text: str) -> list[str]:
        raw_tokens = TOKEN_PATTERN.findall(text.lower())
        features: list[str] = []
        for token in raw_tokens:
            features.append(token)
            if len(token) >= 2:
                features.extend(token[i : i + 2] for i in range(len(token) - 1))
        return features

    def _hash(self, token: str) -> int:
        digest = hashlib.blake2b(token.encode('utf-8'), digest_size=8).digest()
        return int.from_bytes(digest, 'big') % self.dimension


class ToolVectorIndex:
    def __init__(self, tools: list[ToolDefinition], *, embedder: HashingTextEmbedder | None = None) -> None:
        self._embedder = embedder or HashingTextEmbedder()
        self._entries: list[tuple[ToolDefinition, dict[int, float]]] = [
            (tool, self._embedder.embed(tool.to_text()))
            for tool in tools
        ]
        self._cache: dict[tuple[str, int, float], list[ToolHit]] = {}

    @classmethod
    def from_catalog(cls, catalog: ToolCatalog) -> 'ToolVectorIndex':
        return cls(catalog.list())

    def search(self, query: str, *, top_k: int = 5, similarity_threshold: float = 0.0) -> list[ToolHit]:
        cache_key = (query, max(0, top_k), float(similarity_threshold))
        if cache_key in self._cache:
            return list(self._cache[cache_key])
        query_vector = self._embedder.embed(query)
        hits: list[ToolHit] = []
        for tool, vector in self._entries:
            score = self._embedder.similarity(query_vector, vector)
            if score < similarity_threshold:
                continue
            hits.append(ToolHit(tool=tool, score=score))
        hits.sort(key=lambda hit: (-hit.score, hit.tool.name))
        selected = hits[: max(0, top_k)]
        self._cache[cache_key] = list(selected)
        logger.debug(
            'tool_recall query=%r top_k=%s threshold=%s selected=%s',
            query,
            top_k,
            similarity_threshold,
            [(hit.tool.name, round(hit.score, 4)) for hit in selected],
        )
        return selected


def build_default_tool_catalog() -> ToolCatalog:
    catalog = ToolCatalog()
    catalog.register_many(
        [
            ToolDefinition(
                name='agent_discovery',
                description='按能力标签和关键词检索最适合的 Agent',
                schema={'capability': 'string', 'query': 'string', 'limit': 'integer'},
                tags=['discovery', 'routing', 'agent'],
            ),
            ToolDefinition(
                name='trace_lookup',
                description='按 trace_id 回溯完整调用链和原始消息',
                schema={'trace_id': 'string'},
                tags=['trace', 'debug', 'history'],
            ),
            ToolDefinition(
                name='task_history',
                description='查看最近提交的任务与执行状态',
                schema={'limit': 'integer'},
                tags=['history', 'task', 'dashboard'],
            ),
            ToolDefinition(
                name='task_stream',
                description='通过 SSE 流式输出 Agent 执行事件',
                schema={'content': 'string', 'agents': 'list[string]'},
                tags=['stream', 'sse', 'trace'],
            ),
            ToolDefinition(
                name='weather_query',
                description='查询指定城市或地区的实时天气与短期预报',
                schema={'location': 'string', 'scope': 'today|forecast'},
                tags=['weather', 'query', 'forecast'],
            ),
            ToolDefinition(
                name='calculator_query',
                description='对简单的加减乘除表达式进行安全计算',
                schema={'expression': 'string'},
                tags=['calculator', 'math', 'formula'],
            ),
            ToolDefinition(
                name='redis_store',
                description='将 task / trace 持久化到 Redis',
                schema={'backend': 'redis', 'namespace': 'string'},
                tags=['storage', 'redis', 'persistence'],
            ),
        ]
    )
    return catalog
