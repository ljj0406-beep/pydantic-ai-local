from multi_agent_framework import AgentMessage, MessageRole, TaskExecution
from a2a.a2a_adapter import (
    a2a_message_to_agent_message,
    a2a_response_to_agent_message,
    agent_message_to_a2a_message,
    agent_message_to_a2a_response,
    task_execution_to_a2a_task,
)


def test_a2a_message_round_trips_with_task_context_and_trace_ids():
    original = AgentMessage(
        sender='user',
        recipient='math',
        role=MessageRole.user,
        content='1+7',
        trace_id='trace-1',
        parent_message_id='parent-1',
        metadata={'trace_id': 'trace-1'},
    )

    a2a_message = agent_message_to_a2a_message(original, task_id='task-1', context_id='ctx-1')
    converted = a2a_message_to_agent_message(a2a_message)

    assert a2a_message.task_id == 'task-1'
    assert a2a_message.context_id == 'ctx-1'
    assert a2a_message.trace_id == 'trace-1'
    assert a2a_message.parent_message_id == 'parent-1'
    assert a2a_message.parts[0].content == '1+7'
    assert converted.content == '1+7'
    assert converted.sender == 'user'
    assert converted.recipient == 'math'
    assert converted.trace_id == 'trace-1'
    assert converted.parent_message_id == 'parent-1'


def test_a2a_response_round_trips_to_agent_message():
    message = AgentMessage(
        sender='math',
        recipient='user',
        role=MessageRole.agent,
        content='1+7 = 8',
        trace_id='trace-2',
    )

    response = agent_message_to_a2a_response(
        message,
        task_id='task-2',
        context_id='ctx-2',
        status='completed',
    )
    converted = a2a_response_to_agent_message(response)

    assert response.message.task_id == 'task-2'
    assert response.message.context_id == 'ctx-2'
    assert response.trace_id == 'trace-2'
    assert converted.content == '1+7 = 8'
    assert converted.trace_id == 'trace-2'
    assert converted.metadata['response_status'] == 'completed'


def test_task_execution_is_serialized_to_a2a_task():
    input_message = AgentMessage.user(content='1+7', recipient='math')
    math_message = input_message.child(sender='math', content='计算结果：1+7 = 8')
    execution = TaskExecution(
        trace_id=input_message.trace_id,
        status='completed',
        final_message=math_message,
        agent_messages=[math_message],
    )

    task = task_execution_to_a2a_task(
        'task-42',
        execution,
        context_id='ctx-42',
        input_message=input_message,
        created_at='2026-05-08T00:00:00+00:00',
        updated_at='2026-05-08T00:00:01+00:00',
    )

    assert task.task_id == 'task-42'
    assert task.context_id == 'ctx-42'
    assert task.status == 'completed'
    assert task.result is not None
    assert task.result.content == '计算结果：1+7 = 8'
    assert len(task.messages) == 2
