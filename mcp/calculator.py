"""Simple arithmetic calculator helper for the multi-agent framework."""

from __future__ import annotations

import ast
import operator
import re
from typing import Any


_BINARY_OPERATORS: dict[type[ast.AST], Any] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}

_UNARY_OPERATORS: dict[type[ast.AST], Any] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}

_CALC_KEYWORDS = (
    '计算',
    '算一下',
    '算出',
    '加减乘除',
    '求值',
    '多少',
    '等于',
    '是多少',
    '加',
    '减',
    '乘',
    '除',
)


def is_calculation_query(text: str) -> bool:
    lowered = text.strip().lower()
    return any(keyword in lowered for keyword in _CALC_KEYWORDS) or bool(_find_expression(text))


def extract_expression(text: str) -> str | None:
    normalized = _normalize_text(_current_question_text(text))
    candidates = re.findall(r'[-+*/().\d\s]+', normalized)
    expressions = [
        _compact_expression(candidate)
        for candidate in candidates
        if any(ch.isdigit() for ch in candidate) and any(ch in '+-*/' for ch in candidate)
    ]
    expressions = [expression for expression in expressions if expression]
    if expressions:
        return max(expressions, key=len)

    if re.fullmatch(r'[-+*/().\d\s]+', normalized) and any(ch.isdigit() for ch in normalized):
        expression = _compact_expression(normalized)
        return expression or None
    return None


def calculate_expression(text: str) -> str:
    expression = extract_expression(text)
    if not expression:
        return '请提供一个可计算的算式，例如“12 + 3 * 4”或“(8-2)/3”。'

    try:
        value = _safe_eval(expression)
    except Exception as exc:
        return f'算式无法计算：{expression}。原因：{exc}'

    display_value = int(value) if isinstance(value, float) and value.is_integer() else value
    return f'计算结果：{expression} = {display_value}'


def _normalize_text(text: str) -> str:
    replacements = {
        '＋': '+',
        '－': '-',
        '—': '-',
        '×': '*',
        '＊': '*',
        '÷': '/',
        '／': '/',
        '（': '(',
        '）': ')',
    }
    normalized = text
    for source, target in replacements.items():
        normalized = normalized.replace(source, target)
    normalized = normalized.lower()
    normalized = normalized.replace('加上', '+').replace('加', '+')
    normalized = normalized.replace('减去', '-').replace('减', '-')
    normalized = normalized.replace('乘以', '*').replace('乘', '*')
    normalized = normalized.replace('除以', '/').replace('除', '/')
    normalized = normalized.replace('等于', '')
    normalized = normalized.replace('是多少', '')
    normalized = normalized.replace('多少', '')
    normalized = normalized.replace('请帮我', '')
    normalized = normalized.replace('帮我', '')
    normalized = normalized.replace('计算', '')
    normalized = normalized.replace('算一下', '')
    normalized = normalized.replace('算出', '')
    normalized = normalized.replace('求值', '')
    return normalized


def _current_question_text(text: str) -> str:
    for prefix in ('用户问题：', '用户问题:', '当前问题：', '当前问题:'):
        if prefix not in text:
            continue
        tail = text.split(prefix, 1)[1].strip()
        if tail:
            return tail.splitlines()[0].strip()
    return text


def _compact_expression(text: str) -> str:
    compact = re.sub(r'\s+', '', text)
    compact = compact.strip('+-*/')
    return compact


def _find_expression(text: str) -> str | None:
    return extract_expression(text)


def _safe_eval(expression: str) -> float:
    node = ast.parse(expression, mode='eval')
    return float(_eval_node(node.body))


def _eval_node(node: ast.AST) -> float | int:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPERATORS:
        return _UNARY_OPERATORS[type(node.op)](_eval_node(node.operand))
    if isinstance(node, ast.BinOp) and type(node.op) in _BINARY_OPERATORS:
        left = _eval_node(node.left)
        right = _eval_node(node.right)
        return _BINARY_OPERATORS[type(node.op)](left, right)
    if isinstance(node, ast.Expression):  # pragma: no cover - defensive
        return _eval_node(node.body)
    raise ValueError('仅支持加减乘除和括号运算')
