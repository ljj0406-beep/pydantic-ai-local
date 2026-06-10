"""Post-processing reviewer for framework outputs."""

from __future__ import annotations


def review_output(text: str) -> str:
    content = text.strip()
    if not content:
        return '审校结论：上游输出为空。\n问题检查：未获得可审校内容。\n补漏建议：请重新提交任务。'

    if any(marker in content for marker in ('错误', '失败', '无法', '异常')):
        return '\n'.join(
            [
                '审校结论：需要修正',
                '问题检查：上游结果中包含错误或失败表述',
                '补漏建议：避免空转，建议回看上游节点的错误信息和输入上下文',
                '分析摘要：',
                '最终答复：',
                content,
            ]
        )

    return content
