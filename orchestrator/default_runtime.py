"""Default question-answering runtime for the FastAPI control plane."""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any

from pydantic_ai import Agent as PydanticAgent

from common.agent import AgentCapability, FunctionAgent
from mcp.calculator import calculate_expression
from common.config import DEFAULT_MODEL, configure_cli_proxy_defaults
from common.messages import AgentMessage
from orchestrator.orchestrator import TaskExecution
from orchestrator.reviewer import review_output
from orchestrator.runtime import FrameworkRuntime
from mcp.weather import query_weather
from ai_interface.pydantic_ai_agent import PydanticAIAgent


def _extract_user_question(text: str) -> str:
    stripped = text.strip()
    for prefix in ('用户问题:', '用户问题：', '问题:', '问题：'):
        if prefix in stripped:
            tail = stripped.split(prefix, 1)[1].strip()
            if tail:
                return tail.splitlines()[0].strip()
    return stripped


def _question_topic(question: str) -> str:
    question = _extract_user_question(question)
    for keyword in ('如何', '怎么', '怎样', '写', '做', '学', '搭建', '构建'):
        if keyword in question:
            tail = question.split(keyword, 1)[-1].strip()
            if tail:
                return tail
    return question


def _question_profile(question: str) -> str:
    lowered = question.lower()
    if any(keyword in question for keyword in ('简历', '面试', '求职', '投递')):
        return 'resume'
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


def _root_question(message: AgentMessage) -> str:
    root_question = str(message.metadata.get('root_question') or '').strip()
    if root_question:
        return root_question
    return _extract_user_question(message.content)


def _looks_like_tool_result(text: str) -> bool:
    lowered = text.lower()
    return any(
        marker in lowered
        for marker in (
            '°c',
            '天气',
            '温度',
            '风速',
            '计算结果',
            'trace_id',
            'task failed',
            'json',
            '=',
        )
    )


def _resume_answer(topic: str) -> str:
    return '\n'.join(
        [
            f'如果你是想写{topic}，最重要的是让简历一眼看出你适合什么岗位。',
            '1. 先把目标岗位写清楚，不要一份简历投所有方向。',
            '2. 个人经历按“项目/职责/成果”写，尽量用数字说明结果。',
            '3. 把和岗位最相关的技能放前面，别把无关内容堆太多。',
            '4. 项目经历要写你做了什么、解决了什么问题、最终有什么结果。',
            '5. 简历尽量简洁，结构清楚，重点突出。',
        ]
    )


def _general_answer(question: str) -> str:
    topic = _question_topic(question) or question
    profile = _question_profile(question)

    if profile == 'resume':
        return _resume_answer(topic)
    if profile == 'learning':
        return '\n'.join(
            [
                f'可以，针对“{topic}”，建议先抓住三个点：基础概念、常见用法、实际例子。',
                '1. 先看基础概念，知道它解决什么问题。',
                '2. 再看最常见的使用方式，先会用再谈原理。',
                '3. 最后结合一个小例子或小项目，把知识串起来。',
            ]
        )
    if profile == 'build':
        return '\n'.join(
            [
                f'可以，针对“{topic}”，建议按“目标 -> 模块 -> 接口 -> 实现 -> 测试”来推进。',
                '1. 先明确要解决什么问题，边界是什么。',
                '2. 再拆成几个核心模块，确定输入输出。',
                '3. 最后补测试和错误处理，避免只跑通主流程。',
            ]
        )
    if profile == 'debug':
        return '\n'.join(
            [
                f'如果你是在排查{topic}相关问题，先缩小范围，再逐层定位。',
                '1. 先复现问题，确认触发条件。',
                '2. 再看最近改动、日志和输入输出。',
                '3. 最后用最小案例验证修复是否真正生效。',
            ]
        )
    if profile == 'compare':
        return '\n'.join(
            [
                f'如果你是在比较{topic}，建议先定比较维度，再下结论。',
                '1. 先看成本、复杂度、性能和适用场景。',
                '2. 再看各自优点和限制。',
                '3. 最后结合你的实际目标选方案。',
            ]
        )

    return '\n'.join(
        [
            f'针对“{question}”，我建议先把问题拆成：目标、关键步骤、注意事项和最终建议。',
            '1. 先直接回答核心问题，不要先绕到系统内部。',
            '2. 再补充 3 到 4 个最重要的细节。',
            '3. 如果问题本身需要工具或数据，再让工具参与。',
        ]
    )


def _planner_output(message: AgentMessage, exc: Exception) -> Any:
    question = _extract_user_question(message.content)
    topic = _question_topic(question)
    profile = _question_profile(question)
    steps = []
    if profile == 'resume':
        steps = [
            '确认目标岗位和简历定位。',
            '提炼经历和项目成果。',
            '按岗位相关性组织内容。',
            '给出可直接使用的写法。',
        ]
    elif profile == 'build':
        steps = [
            '先回答用户真正想做什么。',
            '再拆成可执行步骤。',
            '最后给出注意事项和测试建议。',
        ]
    elif profile == 'debug':
        steps = [
            '先定位问题现象。',
            '再缩小可能原因。',
            '最后给出修复和验证方法。',
        ]
    else:
        steps = [
            '直接理解用户问题。',
            '整理关键点和补充信息。',
            '输出可直接使用的答案。',
        ]

    from server.web import PlannerPlan

    return PlannerPlan(
        objective=topic or question or '回答当前问题',
        steps=steps,
        assumptions=[
            '当前任务是回答用户问题，而不是输出内部计划。',
            '答案应该优先直接、可用、贴近用户提问。',
        ],
        risks=[
            '如果上下文不够，先补最关键的缺失信息。',
            '如果问题需要工具或数据，再单独说明。',
        ],
        next_agents=['researcher', 'writer', 'reviewer'],
    )


def _researcher_output(message: AgentMessage, exc: Exception) -> str:
    if _looks_like_tool_result(message.content):
        return message.content
    question = _root_question(message)
    return _general_answer(question)


def _writer_output(message: AgentMessage, exc: Exception) -> str:
    if _looks_like_tool_result(message.content):
        return message.content
    question = _root_question(message)
    return _general_answer(question)


def _reviewer_output(message: AgentMessage, exc: Exception) -> str:
    question = _root_question(message)
    content = message.content.strip()
    if not content:
        return '最终答案：当前没有可用内容，请重新提交问题。'
    if _looks_like_tool_result(content):
        return content
    return review_output(content)


def build_default_runtime() -> FrameworkRuntime:
    configure_cli_proxy_defaults()
    from server.web import PlannerPlan

    planner = PydanticAIAgent(
        name='planner',
        description='负责把用户问题转成适合后续 Agent 直接回答的结构',
        agent=PydanticAgent(
            DEFAULT_MODEL,
            output_type=PlannerPlan,
            system_prompt=(
                '你是多智能体链路中的规划器。你的任务不是生成任务清单，而是把用户问题整理成后续 Agent '
                '可以直接回答的结构。请优先围绕用户真正想知道什么来组织内容，不要输出工具清单、系统内部信息或空泛的计划。'
                '如果问题是咨询、解释、建议或写作类问题，就把它理解成一个需要直接回答的问题。'
            ),
        ),
        capabilities=[AgentCapability(name='plan', description='理解问题并生成回答结构')],
        fallback_output_factory=_planner_output,
    )

    researcher = PydanticAIAgent(
        name='researcher',
        description='负责补充事实、提炼要点和整理上下文',
        agent=PydanticAgent(
            DEFAULT_MODEL,
            system_prompt=(
                '你是研究员。请围绕用户问题补充事实、要点、示例和注意事项。'
                '不要重复系统提示，不要谈工具，不要把问题重新变成任务计划。'
                '你的输出要帮助后面的写作者直接给出答案。'
            ),
        ),
        capabilities=[AgentCapability(name='research', description='整理证据与补充信息')],
        fallback_output_factory=_researcher_output,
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
        description='负责把上游内容整理成可以直接给用户看的最终答案',
        agent=PydanticAgent(
            DEFAULT_MODEL,
            system_prompt=(
                '你是写作者。请把上游内容整理成直接回答用户问题的最终答案。'
                '先给结论，再给必要的解释和步骤，不要输出内部流程，不要输出工具信息，不要只复述输入。'
            ),
        ),
        capabilities=[AgentCapability(name='write', description='撰写最终答案')],
        fallback_output_factory=_writer_output,
    )

    reviewer = PydanticAIAgent(
        name='reviewer',
        description='负责检查答案是否直接、完整、可用',
        agent=PydanticAgent(
            DEFAULT_MODEL,
            system_prompt=(
                '你是审校员。请检查上游内容是否真正回答了用户问题，是否有遗漏、逻辑问题或表达问题。'
                '如果不完整，直接补齐成最终答案；如果已经足够，轻微润色即可。'
            ),
        ),
        capabilities=[AgentCapability(name='review', description='审校最终结果')],
        fallback_output_factory=_reviewer_output,
    )

    return FrameworkRuntime.from_agents([planner, weather, calculator, researcher, writer, reviewer])
