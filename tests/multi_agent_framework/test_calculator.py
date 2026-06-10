from multi_agent_framework.calculator import calculate_expression


def test_calculator_handles_basic_expression():
    result = calculate_expression('3*9')

    assert result == '计算结果：3*9 = 27'


def test_calculator_handles_chinese_prompt_expression():
    result = calculate_expression('帮我算一下 18 / 3 + 5')

    assert result == '计算结果：18/3+5 = 11'


def test_calculator_ignores_prompt_noise():
    prompt = '\n'.join(
        [
            '用户问题：81-2',
            '',
            '一些无关说明：请优先关注当前题目，不要被前文带偏。',
            '更多无关信息：这只是测试输入的一部分。',
        ]
    )

    result = calculate_expression(prompt)

    assert result == '计算结果：81-2 = 79'
