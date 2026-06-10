from multi_agent_framework import weather


def test_query_weather_returns_fallback_message_when_lookup_fails(monkeypatch):
    def fake_fetch_weather_payload(location: str):
        raise weather.WeatherLookupError('service unavailable')

    monkeypatch.setattr(weather, 'fetch_weather_payload', fake_fetch_weather_payload)

    result = weather.query_weather('武汉今天天气怎么样')

    assert result == '天气服务暂时不可用，当前查询地点：武汉。请稍后重试。'
