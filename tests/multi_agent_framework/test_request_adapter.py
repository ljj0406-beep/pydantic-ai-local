from server.request_adapter import parse_user_request_to_agent_message


def test_normal_http_request_is_converted_to_agent_message():
    message = parse_user_request_to_agent_message(
        {
            'content': 'how to write a resume',
            'context_id': 'ctx-internal-1',
            'capability': 'write',
            'recipient': 'writer',
            'metadata': {'priority': 'high'},
        }
    )

    assert message.content == 'how to write a resume'
    assert message.trace_id == 'ctx-internal-1'
    assert message.recipient == 'writer'
    assert message.metadata['context_id'] == 'ctx-internal-1'
    assert message.metadata['capability'] == 'write'
    assert message.metadata['priority'] == 'high'
