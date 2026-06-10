"""Weather query helpers for the multi-agent framework."""

from __future__ import annotations

from dataclasses import dataclass
import json
import re
from typing import Any
from urllib.parse import quote
from urllib.request import Request, urlopen


WEATHER_KEYWORDS = (
    '天气',
    '气温',
    '温度',
    '降水',
    '风力',
    'forecast',
    'weather',
)


class WeatherLookupError(RuntimeError):
    """Raised when weather lookup fails."""


def is_weather_query(text: str) -> bool:
    lowered = text.lower()
    return any(keyword in lowered for keyword in WEATHER_KEYWORDS)


def extract_location(text: str) -> str | None:
    stripped = text.strip()
    if not stripped:
        return None

    patterns = [
        r'(?P<location>[\u4e00-\u9fffA-Za-z0-9]{2,20})(?:今天天气|明天天气|后天天气|天气预报|天气情况|天气怎么样|天气)',
        r'(?:查询|查看|了解|告诉我|请问|帮我看一下)?(?:一下)?(?P<location>[\u4e00-\u9fffA-Za-z0-9]{2,20})(?:的)?(?:天气|天气预报|天气情况|气温|温度)',
        r'(?P<location>[A-Za-z\u4e00-\u9fff0-9\s-]{2,30})\s+(?:weather|forecast)',
    ]
    for pattern in patterns:
        match = re.search(pattern, stripped, flags=re.IGNORECASE)
        if match:
            location = match.group('location').strip()
            location = re.sub(r'^(?:请问|查询|查看|了解|告诉我|帮我看一下)', '', location).strip()
            location = re.sub(r'的$', '', location).strip()
            location = re.sub(r'(?:今天|明天|后天|今日|明日)$', '', location).strip()
            if location:
                return location
    return None


def fetch_weather_payload(location: str) -> dict[str, Any]:
    if not location:
        raise WeatherLookupError('未提供天气查询地点')

    url = f'https://wttr.in/{quote(location)}?format=j1&lang=zh'
    request = Request(url, headers={'User-Agent': 'Mozilla/5.0'})
    try:
        with urlopen(request, timeout=12) as response:
            payload = json.loads(response.read().decode('utf-8'))
    except Exception as exc:  # pragma: no cover - network failure path
        raise WeatherLookupError(f'天气服务请求失败: {exc}') from exc
    if not isinstance(payload, dict):
        raise WeatherLookupError('天气服务返回格式异常')
    return payload


def format_weather_report(location: str, payload: dict[str, Any]) -> str:
    current_list = payload.get('current_condition') or []
    weather_list = payload.get('weather') or []
    area_list = payload.get('nearest_area') or []

    current = current_list[0] if current_list else {}
    today = weather_list[0] if weather_list else {}
    area = area_list[0] if area_list else {}

    area_name = location
    if isinstance(area, dict):
        area_names = area.get('areaName') or []
        if area_names:
            area_name = area_names[0].get('value') or area_name

    description_list = current.get('lang_zh') or current.get('weatherDesc') or []
    description = description_list[0].get('value') if description_list else '暂无描述'

    temp_c = current.get('temp_C', '未知')
    feels_like = current.get('FeelsLikeC', '未知')
    humidity = current.get('humidity', '未知')
    wind_kmph = current.get('windspeedKmph', '未知')
    uv_index = current.get('uvIndex', '未知')
    max_temp = today.get('maxtempC', '未知')
    min_temp = today.get('mintempC', '未知')
    chance_of_rain = today.get('chanceofrain', '未知')

    lines = [
        f'{area_name}天气：{description}',
        f'当前气温 {temp_c}°C，体感 {feels_like}°C，湿度 {humidity}%，风速 {wind_kmph} km/h，紫外线指数 {uv_index}',
        f'今日最高 {max_temp}°C，最低 {min_temp}°C，降水概率 {chance_of_rain}%',
    ]
    return '\n'.join(lines)


def query_weather(text: str) -> str:
    location = extract_location(text)
    if not location:
        return '请补充城市或地区名称，例如“武汉今天天气”或“北京天气”。'

    try:
        payload = fetch_weather_payload(location)
    except Exception:
        return f'天气服务暂时不可用，当前查询地点：{location}。请稍后重试。'

    return format_weather_report(location, payload)
