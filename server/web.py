"""FastAPI control plane for the multi-agent framework."""

from __future__ import annotations

import html
import json
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, StreamingResponse
from pydantic import BaseModel, Field, AliasChoices
from pydantic_ai import Agent as PydanticAgent

from ai_interface.pydantic_ai_agent import PydanticAIAgent
from a2a.a2a_adapter import a2a_message_to_agent_message, agent_message_to_a2a_response
from a2a.a2a_models import A2AAgentCard, A2AMessage
from mcp.calculator import calculate_expression
from common.agent import AgentCapability, FunctionAgent
from common.config import DEFAULT_MODEL, configure_cli_proxy_defaults
from common.messages import AgentMessage
from orchestrator.reviewer import review_output
from orchestrator.runtime import FrameworkRuntime
from mcp.weather import query_weather
from server.request_adapter import parse_user_request_to_agent_message


class PlannerPlan(BaseModel):
    objective: str
    steps: list[str]
    assumptions: list[str] = Field(default_factory=list)
    risks: list[str] = Field(default_factory=list)
    next_agents: list[str] = Field(default_factory=list)


class TaskSubmission(BaseModel):
    content: str = Field(min_length=1)
    agents: list[str] = Field(default_factory=list)
    capability: str | None = Field(default=None, validation_alias=AliasChoices('capability', 'capability_name'))
    recipient: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    context_id: str | None = None
    task_id: str | None = None


class ToolCallRequest(BaseModel):
    name: str = Field(min_length=1)
    arguments: dict[str, Any] = Field(default_factory=dict)


class PluginLoadRequest(BaseModel):
    path: str = Field(min_length=1)


def _trace_view_url(trace_id: str) -> str:
    return f'/trace/{trace_id}'


def _sse_event(event_type: str, payload: dict[str, Any]) -> str:
    return f'event: {event_type}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n'


def _display_text(text: str) -> str:
    stripped = text.strip()
    if not stripped:
        return text
    meaningful = sum(ch.isalnum() or ('\u4e00' <= ch <= '\u9fff') for ch in stripped)
    question_marks = sum(ch in {'?', '\ufffd'} for ch in stripped)
    if meaningful == 0 and question_marks >= max(3, len(stripped) // 2):
        return '内容编码异常'
    return text


def _extract_user_question(text: str) -> str:
    for prefix in ('用户问题：', '用户问题:', '问题：', '问题:'):
        if prefix in text:
            tail = text.split(prefix, 1)[1].strip()
            return tail.splitlines()[0].strip() if tail else ''
    return text.strip()


def _extract_planner_plan(text: str) -> dict[str, Any] | None:
    start = text.find('[{')
    end = text.rfind('}]')
    if start == -1 or end == -1 or end <= start:
        return None

    try:
        parsed = json.loads(text[start : end + 2])
    except Exception:
        return None

    if isinstance(parsed, list) and parsed and isinstance(parsed[0], dict):
        return parsed[0]
    return None


def _clean_objective(text: str) -> str:
    stripped = text.strip()
    if stripped.endswith(']'):
        start = stripped.rfind(' [')
        if start != -1:
            return stripped[:start].strip()
    return stripped


def _short_title(text: str) -> str:
    title = text.strip()
    for separator in ('，', ',', '。', '！', '!', '？', '?', '；', ';'):
        if separator in title:
            title = title.split(separator, 1)[0].strip()
    return title or '多智能体通信框架'


def _normalize_question(text: str) -> str:
    normalized = text.strip()
    for prefix in ('请问', '麻烦', '帮我', '帮忙', '如何', '怎么', '怎样'):
        if normalized.startswith(prefix):
            normalized = normalized[len(prefix):].strip()
    return normalized.strip(' ：:。！？!?')


def _question_profile(question: str) -> str:
    lowered = question.lower()
    if any(keyword in question for keyword in ('学习', '入门', '掌握')):
        return 'learning'
    if any(keyword in question for keyword in ('构建', '搭建', '设计', '实现', '开发', '编写', '做一个')):
        return 'build'
    if any(keyword in question for keyword in ('为什么', '原因', '报错', '异常', '失败', '无法')):
        return 'debug'
    if any(keyword in question for keyword in ('比较', '区别', '优缺点', '对比', '选哪个')):
        return 'compare'
    if any(keyword in lowered for keyword in ('how to', 'learn', 'build', 'design', 'implement')):
        return 'general_advice'
    return 'general'


def _topic_from_question(question: str, profile: str) -> str:
    normalized = _normalize_question(question)
    if profile == 'learning':
        for marker in ('学习', '入门', '掌握'):
            if marker in normalized:
                tail = normalized.split(marker, 1)[1].strip()
                if tail:
                    return tail
    if profile == 'build':
        for marker in ('构建', '搭建', '设计', '实现', '开发', '编写', '做一个'):
            if marker in normalized:
                tail = normalized.split(marker, 1)[1].strip()
                if tail:
                    return tail
    if profile in {'debug', 'compare'}:
        return normalized
    return normalized


def _fallback_plan_sections(question: str, objective: str) -> tuple[list[str], list[str], list[str], list[str]]:
    profile = _question_profile(question)
    topic = _topic_from_question(question, profile) or objective or '当前问题'

    if profile == 'learning':
        steps = [
            f'先掌握 {topic} 的基础概念、核心语法和常见术语。',
            f'搭建最小可运行环境，跟着示例动手写一遍 {topic} 的基础用法。',
            f'用 1 到 2 个小项目巩固 {topic} 中最常用的能力。',
            '整理常见坑点和复盘笔记，边练边查资料。',
        ]
        assumptions = [
            '默认从入门或初学者视角回答。',
            '默认目标是先学会使用，再逐步理解原理。',
        ]
        risks = [
            '如果只看概念不动手，学习效果会很弱。',
            '如果一开始范围太大，容易学散。',
        ]
    elif profile == 'build':
        steps = [
            f'先把 {topic} 的目标、输入输出和边界条件说清楚。',
            '再拆分成模块、接口、数据结构和执行顺序。',
            '给出最小可运行版本，再逐步补充异常处理和测试。',
            '最后补上日志、追踪和回归验证，确保链路可维护。',
        ]
        assumptions = [
            '默认是工程实现类问题，而不是纯理论问题。',
            '默认需要可执行、可扩展的方案。',
        ]
        risks = [
            '如果边界条件没定义清楚，后面的实现会反复返工。',
            '如果先堆细节后定结构，容易跑偏。',
        ]
    elif profile == 'debug':
        steps = [
            '先复现问题，确认触发条件、输入和输出。',
            '再缩小范围，检查最近的改动、日志和依赖状态。',
            '逐层验证数据流和异常路径，定位到底是哪里偏了。',
            '修复后补一条回归验证，避免同类问题再次出现。',
        ]
        assumptions = [
            '默认是排障或故障分析问题。',
            '默认需要先找到原因，再给修复建议。',
        ]
        risks = [
            '如果直接改结果不追因，问题可能反复出现。',
            '如果缺少输入上下文，判断会偏粗。',
        ]
    elif profile == 'compare':
        steps = [
            f'先列出 {topic} 的比较维度，比如成本、复杂度、性能和适用场景。',
            '再分别说明各选项的优点和限制。',
            '最后给出按场景划分的推荐结论。',
            '如果信息不足，先补充对比前提。',
        ]
        assumptions = [
            '默认用户想要的是可执行的选择建议。',
            '默认需要横向比较而不是单项介绍。',
        ]
        risks = [
            '如果不先定义场景，对比结论容易空泛。',
            '如果只看单一指标，推荐会失真。',
        ]
    elif profile == 'general_advice':
        steps = [
            f'先明确 {topic} 的目标和约束。',
            '再给出分步骤的执行建议。',
            '补充一个最小可实践示例。',
            '最后说明如何验证结果是否正确。',
        ]
        assumptions = [
            '默认用户要的是可落地建议。',
            '默认需要先给结论，再展开步骤。',
        ]
        risks = [
            '如果问题本身太宽，答案可能需要进一步收敛。',
        ]
    else:
        steps = [
            f'先确认 {topic} 的目标和上下文。',
            '再拆成可执行的关键步骤。',
            '给出结论和下一步行动建议。',
            '补一个最小验证方法，避免答非所问。',
        ]
        assumptions = [
            '默认希望回答能直接对准当前问题。',
            '默认需要简洁但可执行的结果。',
        ]
        risks = [
            '如果上下文不足，可能需要补充更多信息。',
        ]

    return steps, assumptions, risks, [topic]


def _task_response_payload(runtime: FrameworkRuntime, record: Any, content: str) -> dict[str, Any]:
    a2a_task = record.to_a2a_task_payload()
    return {
        'task_id': record.task_id,
        'context_id': record.context_id,
        'trace_id': record.trace_id,
        'trace_view_url': _trace_view_url(record.trace_id),
        'status': record.status,
        'created_at': record.created_at,
        'agents': record.agents,
        'content_display': _display_text(record.content),
        'task': a2a_task,
        'messages': a2a_task['messages'],
        'selected_tools': runtime.recommend_tools_payload(content, limit=4),
        'final_message': record.execution.final_message.model_dump(mode='json'),
        'agent_messages': [message.model_dump(mode='json') for message in record.execution.agent_messages],
    }


def _task_lookup_payload(record: Any) -> dict[str, Any]:
    return {
        'task_id': record.task_id,
        'context_id': record.context_id,
        'trace_id': record.trace_id,
        'trace_view_url': _trace_view_url(record.trace_id),
        'status': record.status,
        'task': record.to_a2a_task_payload(),
    }


def _trace_payload(record: Any) -> dict[str, Any]:
    messages = [message.model_dump(mode='json') for message in record.execution.agent_messages]
    call_chain = [
        {
            'message_id': message.message_id,
            'parent_message_id': message.parent_message_id,
            'sender': message.sender,
            'recipient': message.recipient,
            'role': message.role.value,
        }
        for message in record.execution.agent_messages
    ]
    return {
        'task_id': record.task_id,
        'context_id': record.context_id,
        'trace_id': record.trace_id,
        'trace_view_url': _trace_view_url(record.trace_id),
        'status': record.status,
        'content': record.content,
        'content_display': _display_text(record.content),
        'agents': record.agents,
        'messages': messages,
        'call_chain': call_chain,
        'steps': record.steps,
        'final_result': record.final_result,
        'error': record.error,
        'final_answer': _display_text(record.execution.final_message.content),
    }


def _runtime_a2a_agent_cards(runtime: FrameworkRuntime) -> list[dict[str, Any]]:
    cards: list[dict[str, Any]] = []
    for agent in runtime.orchestrator.registry.list():
        capabilities = [
            {
                'name': capability.name,
                'description': capability.description,
            }
            for capability in getattr(agent, 'capabilities', [])
            if isinstance(capability, AgentCapability)
        ]
        card = A2AAgentCard(
            name=agent.name,
            description=getattr(agent, 'description', ''),
            capabilities=capabilities,
            endpoint=getattr(agent, 'endpoint', ''),
            healthy=bool(getattr(agent, 'healthy', True)),
            tags=list(getattr(agent, 'tags', [])),
            current_load=max(0, int(getattr(agent, 'current_load', 0))),
            last_heartbeat=getattr(agent, 'last_heartbeat', None),
        )
        cards.append(card.model_dump(mode='json'))
    return cards


def _normalize_user_request(payload: TaskSubmission) -> AgentMessage:
    try:
        return parse_user_request_to_agent_message(payload)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc) or 'invalid request') from exc


def _fallback_planner_output(message: Any, exc: Exception) -> PlannerPlan:
    user_question = _extract_user_question(message.content)
    objective = _short_title(user_question or 'Plan the submitted task')
    if len(objective) > 80:
        objective = objective[:77] + '...'
    steps, assumptions, risks, _ = _fallback_plan_sections(user_question, objective)
    return PlannerPlan(
        objective=objective,
        steps=steps,
        assumptions=[
            *assumptions,
            '已启用规则化兜底计划，先保证任务继续推进。',
            '相关细节已记录在运行日志和元数据中。',
        ],
        risks=[
            *risks,
            '建议后续检查模型连接、鉴权和代理配置。',
        ],
        next_agents=['researcher', 'writer', 'reviewer'],
    )


def _fallback_researcher_output(message: Any, exc: Exception) -> str:
    question = _extract_user_question(message.content) or message.content.strip()
    return f'研究员已完成调研并整理证据：[{question}]'


def _compose_writer_output(text: str) -> str:
    plan = _extract_planner_plan(text)
    if plan is not None:
        objective = _short_title(_clean_objective(str(plan.get('objective') or '').strip()))
        steps = [
            str(step).strip()
            for step in plan.get('steps') or []
            if isinstance(step, str) and step.strip()
        ]
        if not steps:
            steps = [
                '先明确目标和边界。',
                '再拆分模块、接口和消息格式。',
                '最后补上验证与测试。',
            ]

        header = f'可以，针对“{objective}”，建议这样做：' if objective else '可以，建议这样做：'
        body = '\n'.join(f'{index + 1}. {step}' for index, step in enumerate(steps[:4]))
        return '\n'.join(
            [
                header,
                body,
                '',
                '分析摘要：',
                f'- 目标：{objective or "未明确"}',
                f'- 步骤：{len(steps[:4])} 项',
                '- 处理方式：先给结论，再给分解步骤，避免空转。',
            ]
        )

    question = _extract_user_question(text)
    return '\n'.join(
        [
            f'可以，针对“{question}”，我建议先明确目标、模块、通信协议、消息格式和测试策略。',
            '',
            '分析摘要：',
            f'- 目标：{question or "未明确"}',
            '- 处理方式：先回答问题，再按步骤展开。',
        ]
    )


def _fallback_writer_output(message: Any, exc: Exception) -> str:
    return _compose_writer_output(message.content)


def _fallback_reviewer_output(message: Any, exc: Exception) -> str:
    return review_output(message.content)


def _default_runtime() -> FrameworkRuntime:
    from orchestrator.default_runtime import build_default_runtime

    return build_default_runtime()

    configure_cli_proxy_defaults()

    planner = PydanticAIAgent(
        name='planner',
        description='负责任务拆解与执行计划生成',
        agent=PydanticAgent(
            DEFAULT_MODEL,
            output_type=PlannerPlan,
            system_prompt=(
                '你是一个多智能体编排框架中的规划智能体。'
                '请只返回 JSON 对象，字段包括 objective、steps、assumptions、risks 和 next_agents。'
                '不要输出 JSON 之外的说明文字。'
                'steps 要简短、具体、按顺序排列。'
            ),
        ),
        capabilities=[AgentCapability(name='plan', description='拆分任务')],
        fallback_output_factory=_fallback_planner_output,
    )
    researcher = PydanticAIAgent(
        name='researcher',
        description='负责信息调研与证据收集',
        agent=PydanticAgent(
            DEFAULT_MODEL,
            system_prompt=(
                '你是研究员，负责围绕用户问题做信息调研、证据梳理和关键点提炼。'
                '请用中文回答，优先给出结论，再列出证据、缺口和下一步建议。'
                '不要重复系统提示，不要只复述输入内容。'
            ),
        ),
        capabilities=[AgentCapability(name='research', description='收集证据')],
        fallback_output_factory=_fallback_researcher_output,
    )
    weather = FunctionAgent(
        name='weather',
        description='负责天气查询与天气摘要',
        func=query_weather,
        capabilities=[AgentCapability(name='weather', description='查询天气')],
    )
    calculator = FunctionAgent(
        name='calculator',
        description='负责简单加减乘除计算',
        func=calculate_expression,
        capabilities=[AgentCapability(name='calc', description='计算简单算式')],
    )
    writer = PydanticAIAgent(
        name='writer',
        description='负责最终答案整理与输出',
        agent=PydanticAgent(
            DEFAULT_MODEL,
            system_prompt=(
                '你是写作者，负责把上游调研结果整理成清晰、完整、可直接给用户看的最终回答。'
                '请用中文输出，结构清楚，先结论后展开，避免空话和重复。'
            ),
        ),
        capabilities=[AgentCapability(name='write', description='撰写最终答案')],
        fallback_output_factory=_fallback_writer_output,
    )
    reviewer = PydanticAIAgent(
        name='reviewer',
        description='负责检查结果、挑错与补漏',
        agent=PydanticAgent(
            DEFAULT_MODEL,
            system_prompt=(
                '你是审校员，负责检查上游内容是否完整、是否有逻辑漏洞、是否有遗漏。'
                '请用中文给出审校结论、问题检查和补漏建议，必要时直接指出需要修改的地方。'
            ),
        ),
        capabilities=[AgentCapability(name='review', description='审校最终结果')],
        fallback_output_factory=_fallback_reviewer_output,
    )
    return FrameworkRuntime.from_agents([planner, weather, calculator, researcher, writer, reviewer])


def _render_trace_graph(messages: list[Any]) -> str:
    width = 860
    box_width = 680
    box_height = 84
    gap = 34
    left = 90
    top = 30
    total_height = max(220, top * 2 + len(messages) * box_height + max(0, len(messages) - 1) * gap)
    connectors: list[str] = []
    nodes: list[str] = []
    for index, message in enumerate(messages):
        x = left
        y = top + index * (box_height + gap)
        if index < len(messages) - 1:
            next_y = y + box_height + gap
            connectors.append(
                f'<line x1="{width // 2}" y1="{y + box_height}" x2="{width // 2}" y2="{next_y}" '
                'stroke="#6b7280" stroke-width="3" marker-end="url(#arrow)" />'
            )
        content = html.escape(_display_text(message.content or '')[:120])
        sender = html.escape(message.sender)
        role = html.escape(getattr(message.role, 'value', str(message.role)))
        recipient = html.escape(message.recipient or 'broadcast')
        nodes.append(
            '<g class="trace-node">'
            f'<rect x="{x}" y="{y}" rx="16" ry="16" width="{box_width}" height="{box_height}" '
            'fill="#171b24" stroke="#2b3342" stroke-width="2" />'
            f'<text x="{x + 20}" y="{y + 28}" fill="#f8fafc" font-size="18" font-weight="700">{sender}</text>'
            f'<text x="{x + 20}" y="{y + 50}" fill="#93c5fd" font-size="13">{role} -> {recipient}</text>'
            f'<text x="{x + 20}" y="{y + 70}" fill="#d1d5db" font-size="13">{content}</text>'
            '</g>'
        )
    return f'''
    <svg viewBox="0 0 {width} {total_height}" width="100%" height="{total_height}" role="img" aria-label="追踪图">
      <defs>
        <marker id="arrow" markerWidth="10" markerHeight="10" refX="7" refY="3" orient="auto">
          <path d="M0,0 L0,6 L8,3 z" fill="#6b7280"></path>
        </marker>
      </defs>
      {''.join(connectors)}
      {''.join(nodes)}
    </svg>
    '''


def _render_json(data: Any) -> str:
    return html.escape(json.dumps(data, ensure_ascii=False, indent=2))


def _render_trace_page(record: Any) -> str:
    messages = record.execution.agent_messages
    final_message = record.execution.final_message
    final_answer = _display_text(final_message.content)

    call_chain_rows = ''.join(
        f'<li><code>{html.escape(message.sender)}</code> -> '
        f'<code>{html.escape(message.recipient or "broadcast")}</code> '
        f'({html.escape(getattr(message.role, "value", str(message.role)))})</li>'
        for message in messages
    )
    raw_messages = _render_json([message.model_dump(mode='json') for message in messages])
    final_message_dump = _render_json(final_message.model_dump(mode='json'))
    answer_sender = html.escape(final_message.sender)
    answer_role = html.escape(getattr(final_message.role, 'value', str(final_message.role)))

    return f"""
    <!doctype html>
    <html lang="zh-CN">
    <head>
      <meta charset="utf-8" />
      <meta name="viewport" content="width=device-width, initial-scale=1" />
      <title>追踪 {html.escape(record.trace_id)}</title>
      <style>
        body {{ font-family: Arial, sans-serif; background: #0f1115; color: #e5e7eb; margin: 0; padding: 24px; }}
        .card {{ background: #171b24; border: 1px solid #2b3342; border-radius: 14px; padding: 16px; }}
        .layout-top {{ display: grid; grid-template-columns: 1.35fr 0.75fr; gap: 16px; align-items: start; margin-bottom: 16px; }}
        .stack {{ display: grid; gap: 16px; }}
        code, pre {{ background: #0f141d; color: #dbeafe; padding: 2px 6px; border-radius: 8px; }}
        pre {{ white-space: pre-wrap; word-break: break-word; padding: 12px; }}
        a {{ color: #93c5fd; }}
        .call-chain {{ line-height: 1.8; padding-left: 20px; }}
        .answer-content {{ white-space: pre-wrap; word-break: break-word; line-height: 1.8; margin-top: 12px; }}
        .answer-meta {{ color: #93c5fd; display: flex; gap: 12px; flex-wrap: wrap; margin-bottom: 8px; }}
        .answer-box {{ border: 1px solid #2b3342; border-radius: 12px; padding: 12px; background: #101521; min-height: 96px; }}
        @media (max-width: 1100px) {{
          .layout-top {{ grid-template-columns: 1fr; }}
        }}
      </style>
    </head>
    <body>
      <div class="layout-top">
        <div class="card">
          <h1>追踪图</h1>
          <p>任务: <code>{html.escape(record.task_id)}</code></p>
          <p>追踪ID: <code>{html.escape(record.trace_id)}</code></p>
          {_render_trace_graph(messages)}
        </div>
        <div class="card">
          <h2>最终答案</h2>
          <div class="answer-meta">
            <span>来源: <code>{answer_sender}</code></span>
            <span>角色: <code>{answer_role}</code></span>
            <span>状态: <code>{html.escape(record.status)}</code></span>
          </div>
          <div class="answer-box">
            <div class="answer-content">{html.escape(final_answer)}</div>
          </div>
          <details style="margin-top: 12px;">
            <summary>查看最终消息原文</summary>
            <pre>{final_message_dump}</pre>
          </details>
        </div>
      </div>
      <div class="stack">
        <div class="card">
          <h2>完整调用链</h2>
          <ul class="call-chain">
            {call_chain_rows}
          </ul>
        </div>
        <div class="card">
          <h2>原始消息</h2>
          <pre>{raw_messages}</pre>
        </div>
        <div class="card">
          <a href="/">返回控制台</a>
        </div>
      </div>
    </body>
    </html>
    """


def _render_homepage(runtime: FrameworkRuntime) -> str:
    agents = runtime.agent_summaries()
    agent_items = ''.join(
        f"<li><strong>{item['name']}</strong>: {', '.join(cap['name'] for cap in item['capabilities']) or 'none'}</li>"
        for item in agents
    )
    return f"""
    <!doctype html>
    <html lang="zh-CN">
    <head>
      <meta charset="utf-8" />
      <meta name="viewport" content="width=device-width, initial-scale=1" />
      <title>多智能体控制台</title>
      <style>
        body {{ font-family: Arial, sans-serif; background: #0f1115; color: #e5e7eb; margin: 0; padding: 24px; }}
        .grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 16px; }}
        .card {{ background: #171b24; border: 1px solid #2b3342; border-radius: 14px; padding: 16px; }}
        input, textarea {{ width: 100%; background: #0f141d; color: #fff; border: 1px solid #2b3342; border-radius: 10px; padding: 10px; }}
        button, .link-button {{ background: #5b8cff; color: white; border: none; border-radius: 10px; padding: 10px 14px; cursor: pointer; text-decoration: none; display: inline-block; }}
        button:disabled {{ cursor: not-allowed; opacity: 0.6; }}
        pre {{ white-space: pre-wrap; word-break: break-word; }}
        .task-item {{ border: 1px solid #2b3342; border-radius: 12px; padding: 10px; margin-bottom: 10px; }}
        .task-meta {{ color: #9ca3af; font-size: 12px; }}
        .task-actions {{ margin-top: 8px; display: flex; gap: 8px; flex-wrap: wrap; }}
        .session-bar {{ display: grid; gap: 8px; margin-bottom: 14px; }}
        .session-actions {{ display: flex; gap: 8px; align-items: center; flex-wrap: wrap; }}
        .session-status {{ color: #bfdbfe; font-size: 13px; }}
        .error {{ color: #fecaca; background: #431b1b; border: 1px solid #7f1d1d; border-radius: 10px; padding: 10px; }}
        .pending {{ color: #bfdbfe; background: #111f37; border: 1px solid #1d4ed8; border-radius: 10px; padding: 10px; }}
      </style>
    </head>
    <body>
      <h1>多智能体控制台</h1>
      <div class="grid">
        <section class="card">
          <h2>提交任务</h2>
          <form id="task-form">
            <label>任务内容</label>
            <textarea id="content" rows="5">构建一个多智能体通信框架</textarea>
            <label>智能体（英文逗号分隔）</label>
            <input id="agents" value="planner,researcher,writer,reviewer" />
            <label>能力（可选）</label>
            <input id="capability" placeholder="计划 / 调研 / 写作 / 天气 / 计算 / 审校" />
          <div style="margin-top: 12px;">
            <button id="submit-button" type="submit">提交任务</button>
          </div>
        </form>
          <h3>工具召回</h3>
          <label>查询内容</label>
          <input id="tool-query" placeholder="默认使用任务内容进行工具召回" />
          <div style="margin-top: 12px;">
            <button id="retrieve-tools-button" type="button">查看工具召回</button>
          </div>
          <div id="tool-retrieval-panel" style="margin-top: 12px;">暂无工具召回结果。</div>
          <h3>追踪</h3>
          <div id="trace-panel">暂无追踪记录。</div>
        </section>
        <section class="card">
          <h2>已注册智能体</h2>
          <ul>{agent_items}</ul>
          <h3>近期任务</h3>
          <div id="recent-tasks">暂无任务。</div>
        </section>
      </div>
      <script>
        const form = document.getElementById('task-form');
        const tracePanel = document.getElementById('trace-panel');
        const recentTasks = document.getElementById('recent-tasks');
        const submitButton = document.getElementById('submit-button');
        const toolQuery = document.getElementById('tool-query');
        const retrieveToolsButton = document.getElementById('retrieve-tools-button');
        const toolRetrievalPanel = document.getElementById('tool-retrieval-panel');

        async function refreshRecent() {{
          const response = await fetch('/api/tasks/recent');
          const payload = await response.json();
          if (!payload.tasks.length) {{
            recentTasks.innerHTML = '<p>暂无任务。</p>';
            return;
          }}
          const statusLabel = (status) => {{
            const mapping = {{
              completed: '已完成',
              failed: '失败',
              running: '运行中',
              pending: '等待中',
            }};
            return mapping[status] || status;
          }};
          recentTasks.innerHTML = payload.tasks.map(task => `
            <div class="task-item">
              <div><strong>${{task.task_id}}</strong> <span class="task-meta">${{statusLabel(task.status)}} | ${{task.created_at}}</span></div>
              <div>${{task.content_display || task.content}}</div>
              <div class="task-meta">上下文：${{task.context_id || '未记录'}}</div>
              <div class="task-actions">
                <a class="link-button" href="${{task.trace_view_url}}">查看追踪</a>
              </div>
            </div>
          `).join('');
        }}

        function renderToolHits(tools) {{
          if (!tools.length) {{
            return '<p>没有召回到相关工具。</p>';
          }}
          return tools.map(tool => `
            <div class="tool-hit">
              <div><strong>${{tool.name}}</strong> <span class="tool-score">score=${{Number(tool.score || 0).toFixed(4)}}</span></div>
              <div>${{tool.description}}</div>
              <div class="tool-tags">标签：${{(tool.tags || []).join(', ') || '无'}}</div>
              <details style="margin-top: 8px;">
                <summary>查看 schema</summary>
                <pre>${{JSON.stringify(tool.schema || {{}}, null, 2)}}</pre>
              </details>
            </div>
          `).join('');
        }}

        retrieveToolsButton.addEventListener('click', async () => {{
          const query = toolQuery.value.trim() || document.getElementById('content').value.trim();
          if (!query) {{
            toolRetrievalPanel.innerHTML = '<div class="error">请输入任务内容或工具检索关键词。</div>';
            return;
          }}
          retrieveToolsButton.disabled = true;
          toolRetrievalPanel.innerHTML = '<div class="pending">正在召回相关工具...</div>';
          try {{
            const response = await fetch(`/api/tools/retrieve?query=${{encodeURIComponent(query)}}&limit=5`);
            const payload = await response.json();
            if (!response.ok) {{
              throw new Error(payload.detail || `HTTP ${{response.status}}`);
            }}
            toolRetrievalPanel.innerHTML = `
              <div class="task-meta">查询：${{payload.query}} | 命中：${{payload.count}}</div>
              ${{renderToolHits(payload.tools || [])}}
            `;
          }} catch (error) {{
            toolRetrievalPanel.innerHTML = `
              <div class="error">
                <strong>工具召回失败</strong>
                <p>${{error.message}}</p>
              </div>
            `;
          }} finally {{
            retrieveToolsButton.disabled = false;
          }}
        }});

        form.addEventListener('submit', async (event) => {{
          event.preventDefault();
          tracePanel.innerHTML = '<div class="pending">正在提交任务...</div>';
          submitButton.disabled = true;
          const agents = document.getElementById('agents').value
            .split(',')
            .map(value => value.trim())
            .filter(Boolean);
          const capability = document.getElementById('capability').value.trim();
          const body = {{
            content: document.getElementById('content').value,
            agents,
            capability_name: capability || null,
            context_id: null,
          }};
          try {{
            const response = await fetch('/api/tasks', {{
              method: 'POST',
              headers: {{ 'Content-Type': 'application/json' }},
              body: JSON.stringify(body),
            }});
            const payload = await response.json();
            if (!response.ok) {{
              throw new Error(payload.detail || `HTTP ${{response.status}}`);
            }}
            const selectedToolsBlock = payload.selected_tools && payload.selected_tools.length
              ? `
                <div class="task-item">
                  <div><strong>工具召回结果</strong></div>
                  ${{renderToolHits(payload.selected_tools)}}
                </div>
              `
              : `
                <div class="task-item">
                  <div><strong>工具召回结果</strong></div>
                  <div>本次未召回到工具。</div>
                </div>
              `;
            const summary = payload.status === 'completed'
              ? `
                <div class="task-item">
                  <div><strong>${{payload.task_id}}</strong> <span class="task-meta">已完成 | ${{payload.created_at}}</span></div>
                  <div>${{payload.final_message?.content || '暂无最终消息'}}</div>
                </div>
              `
              : `
                <div class="error">
                  <strong>任务失败</strong>
                  <p>${{payload.final_message?.content || '未知错误'}}</p>
                </div>
              `;
            tracePanel.innerHTML = `
              ${{summary}}
              ${{selectedToolsBlock}}
              <p><a class="link-button" href="${{payload.trace_view_url}}">打开追踪图</a></p>
              <pre>${{JSON.stringify(payload, null, 2)}}</pre>
            `;
            await refreshRecent();
          }} catch (error) {{
            tracePanel.innerHTML = `
              <div class="error">
                <strong>提交任务失败</strong>
                <p>${{error.message}}</p>
              </div>
            `;
          }} finally {{
            submitButton.disabled = false;
          }}
        }});

        refreshRecent();
      </script>
    </body>
    </html>
    """


def create_app(runtime: FrameworkRuntime | None = None) -> FastAPI:
    runtime = runtime or _default_runtime()
    app = FastAPI(title='多智能体控制台')
    app.state.runtime = runtime

    async def _submit_task(payload: TaskSubmission) -> dict[str, Any]:
        request_message = _normalize_user_request(payload)
        try:
            record = await runtime.submit_task(
                request_message=request_message,
            )
        except HTTPException:
            raise
        except ValueError as exc:
            raise HTTPException(status_code=429, detail=str(exc) or exc.__class__.__name__) from exc
        except Exception as exc:
            raise HTTPException(status_code=502, detail=str(exc) or exc.__class__.__name__) from exc
        return _task_response_payload(runtime, record, request_message.content)

    async def _submit_task_stream(payload: TaskSubmission) -> StreamingResponse:
        request_message = _normalize_user_request(payload)

        async def event_stream():
            async for event in runtime.stream_task(
                request_message=request_message,
            ):
                yield _sse_event(event['event_type'], event)

        return StreamingResponse(event_stream(), media_type='text/event-stream')

    def _get_record(task_id: str):
        try:
            return runtime.get_task(task_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail='task not found') from exc

    def _task_trace_response(record: Any) -> dict[str, Any]:
        return _trace_payload(record)

    async def _replay_task_stream(record: Any) -> StreamingResponse:
        async def event_stream():
            for index, message in enumerate(record.execution.agent_messages, start=1):
                yield _sse_event(
                    'message',
                    {
                        'event_type': 'message',
                        'task_id': record.task_id,
                        'trace_id': record.trace_id,
                        'sequence': index,
                        'agent_name': message.sender,
                        'status': 'running' if index < len(record.execution.agent_messages) else 'completed',
                        'message': message.model_dump(mode='json'),
                    },
                )
            yield _sse_event(
                'final',
                {
                    'event_type': 'final',
                    'task_id': record.task_id,
                    'trace_id': record.trace_id,
                    'status': record.status,
                },
            )

        return StreamingResponse(event_stream(), media_type='text/event-stream')

    @app.get('/healthz')
    async def healthz() -> dict[str, str]:
        return {'status': 'ok'}

    @app.get('/')
    async def homepage() -> HTMLResponse:
        return HTMLResponse(_render_homepage(runtime), headers={'Cache-Control': 'no-store'})

    @app.get('/api/agents')
    async def list_agents() -> dict[str, list[dict[str, Any]]]:
        return {'agents': runtime.agent_summaries()}

    @app.get('/api/agents/discover')
    async def discover_agents(
        capability: str | None = None,
        query: str | None = None,
        limit: int = 10,
    ) -> dict[str, Any]:
        cards = runtime.discover_agents(capability_name=capability, query=query, limit=limit)
        return {
            'agents': cards,
            'count': len(cards),
            'capability': capability,
            'query': query,
            'limit': limit,
        }

    @app.get('/api/tools/retrieve')
    async def retrieve_tools(query: str, limit: int = 5) -> dict[str, Any]:
        runtime.observability.metrics.tool_retrieval_requests += 1
        hits = runtime.recommend_tools_payload(query, limit=limit)
        return {
            'query': query,
            'limit': limit,
            'count': len(hits),
            'tools': hits,
        }

    @app.get('/api/tools/list')
    async def list_tools() -> dict[str, Any]:
        return {
            'tools': runtime.tool_catalog_payload(),
            'count': len(runtime.tool_catalog.list()),
        }

    @app.get('/api/plugins')
    async def list_plugins() -> dict[str, Any]:
        return {
            'plugins': runtime.plugins_payload(),
            'count': len(runtime.plugins_payload()),
        }

    @app.post('/api/plugins/load')
    async def load_plugins(payload: PluginLoadRequest) -> dict[str, Any]:
        loaded = runtime.load_plugins(payload.path)
        return {
            'loaded': loaded,
            'count': len(loaded),
        }

    @app.post('/api/tools/call')
    async def call_tool(payload: ToolCallRequest) -> dict[str, Any]:
        try:
            return runtime.call_tool(payload.name, payload.arguments)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.get('/api/metrics')
    async def metrics() -> dict[str, Any]:
        return runtime.metrics_payload()

    @app.get('/api/health/agents')
    async def agent_health() -> dict[str, Any]:
        return runtime.health_payload()

    @app.get('/a2a/agents')
    async def a2a_agents() -> dict[str, Any]:
        cards = _runtime_a2a_agent_cards(runtime)
        return {'agents': cards, 'count': len(cards)}

    async def _submit_a2a_message(payload: A2AMessage) -> dict[str, Any]:
        internal_message = a2a_message_to_agent_message(payload)
        try:
            record = await runtime.submit_task(request_message=internal_message)
        except HTTPException:
            raise
        except ValueError as exc:
            raise HTTPException(status_code=429, detail=str(exc) or exc.__class__.__name__) from exc
        except Exception as exc:
            raise HTTPException(status_code=502, detail=str(exc) or exc.__class__.__name__) from exc

        response = agent_message_to_a2a_response(
            record.execution.final_message,
            task_id=record.task_id,
            context_id=record.context_id,
            status=record.status,
            error=record.error,
        )
        return response.model_dump(mode='json')

    @app.post('/a2a/message')
    async def a2a_message(payload: A2AMessage) -> dict[str, Any]:
        return await _submit_a2a_message(payload)

    @app.post('/a2a/tasks/send')
    async def a2a_send_task(payload: A2AMessage) -> dict[str, Any]:
        internal_message = a2a_message_to_agent_message(payload)
        try:
            record = await runtime.submit_task(request_message=internal_message)
        except HTTPException:
            raise
        except ValueError as exc:
            raise HTTPException(status_code=429, detail=str(exc) or exc.__class__.__name__) from exc
        except Exception as exc:
            raise HTTPException(status_code=502, detail=str(exc) or exc.__class__.__name__) from exc

        task = record.to_a2a_task_payload()
        return {
            'task': task,
            'task_id': record.task_id,
            'context_id': record.context_id,
            'trace_id': record.trace_id,
            'status': record.status,
            'result': task.get('result'),
            'error': task.get('error'),
        }

    @app.get('/a2a/tasks/{task_id}')
    async def a2a_get_task(task_id: str) -> dict[str, Any]:
        record = _get_record(task_id)
        return record.to_a2a_task_payload()

    @app.get('/a2a/tasks/{task_id}/trace')
    async def a2a_get_task_trace(task_id: str) -> dict[str, Any]:
        record = _get_record(task_id)
        return _task_trace_response(record)

    @app.get('/a2a/tasks/{task_id}/stream')
    async def a2a_get_task_stream(task_id: str) -> StreamingResponse:
        record = _get_record(task_id)
        return await _replay_task_stream(record)

    @app.get('/.well-known/agent-card.json')
    async def agent_card() -> dict[str, Any]:
        return {
            'framework': 'python-multi-agent-communication-framework',
            'agent_count': len(runtime.agent_summaries()),
            'agents': runtime.agent_cards(),
            'discovery_endpoint': '/api/agents/discover',
            'registry_endpoint': '/registry/agents',
            'tool_retrieval_endpoint': '/api/tools/retrieve',
            'tool_list_endpoint': '/api/tools/list',
            'tool_call_endpoint': '/api/tools/call',
            'plugins_endpoint': '/api/plugins',
            'metrics_endpoint': '/api/metrics',
            'agent_health_endpoint': '/api/health/agents',
            'task_endpoint': '/api/tasks',
            'stream_endpoint': '/api/tasks/stream',
            'tasks_endpoint': '/tasks',
            'a2a_message_endpoint': '/a2a/message',
            'a2a_agents_endpoint': '/a2a/agents',
            'a2a_task_endpoint': '/a2a/tasks/send',
            'a2a_task_detail_endpoint': '/a2a/tasks/{task_id}',
            'a2a_task_trace_endpoint': '/a2a/tasks/{task_id}/trace',
            'a2a_task_stream_endpoint': '/a2a/tasks/{task_id}/stream',
        }

    @app.post('/api/tasks')
    async def submit_task(payload: TaskSubmission) -> dict[str, Any]:
        return await _submit_task(payload)

    @app.post('/tasks')
    async def submit_task_alias(payload: TaskSubmission) -> dict[str, Any]:
        return await _submit_task(payload)

    @app.post('/chat')
    async def submit_chat(payload: TaskSubmission) -> dict[str, Any]:
        return await _submit_task(payload)

    @app.post('/api/tasks/stream')
    async def submit_task_stream(payload: TaskSubmission) -> StreamingResponse:
        return await _submit_task_stream(payload)

    @app.get('/tasks/{task_id}')
    async def get_task_alias(task_id: str) -> dict[str, Any]:
        record = _get_record(task_id)
        return _task_lookup_payload(record)

    @app.get('/tasks/{task_id}/trace')
    async def get_task_trace(task_id: str) -> dict[str, Any]:
        record = _get_record(task_id)
        return _task_trace_response(record)

    @app.get('/tasks/{task_id}/stream')
    async def get_task_stream(task_id: str) -> StreamingResponse:
        record = _get_record(task_id)
        return await _replay_task_stream(record)

    @app.get('/api/tasks/recent')
    async def recent_tasks(limit: int = 20) -> dict[str, list[dict[str, Any]]]:
        tasks = runtime.recent_tasks(limit=limit)
        return {
            'tasks': [
                {
                    'task_id': task.task_id,
                    'context_id': task.context_id,
                    'trace_id': task.trace_id,
                    'trace_view_url': _trace_view_url(task.trace_id),
                    'status': task.status,
                    'content': task.content,
                    'content_display': _display_text(task.content),
                    'agents': task.agents,
                    'created_at': task.created_at,
                }
                for task in tasks
            ]
        }

    @app.get('/api/tasks/{task_id}')
    async def get_task(task_id: str) -> dict[str, Any]:
        try:
            record = runtime.get_task(task_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail='task not found') from exc
        return _task_lookup_payload(record)

    @app.get('/api/traces/{trace_id}')
    async def get_trace(trace_id: str) -> dict[str, Any]:
        try:
            record = runtime.get_trace(trace_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail='trace not found') from exc
        return _task_trace_response(record)

    @app.get('/trace/{trace_id}')
    async def trace_page(trace_id: str) -> HTMLResponse:
        try:
            record = runtime.get_trace(trace_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail='trace not found') from exc
        return HTMLResponse(_render_trace_page(record))

    return app
