"""Configuration helpers for the multi-agent framework."""

from __future__ import annotations

import os
import re
from pathlib import Path


DEFAULT_MODEL = (
    os.getenv('MULTI_AGENT_MODEL')
    or os.getenv('PYDANTIC_AI_MODEL')
    or 'openai:gpt-5.5'
)
DEFAULT_OPENAI_BASE_URL = 'http://127.0.0.1:8317/v1'
DEFAULT_CLI_PROXY_CONFIG = Path(os.getenv('CLI_PROXY_API_CONFIG', r'E:\CLIProxyAPI\config.yaml'))


def configure_cli_proxy_defaults() -> None:
    os.environ.setdefault(
        'OPENAI_BASE_URL',
        os.getenv('CLI_PROXY_API_BASE_URL', DEFAULT_OPENAI_BASE_URL),
    )
    if os.getenv('OPENAI_API_KEY'):
        return
    if not DEFAULT_CLI_PROXY_CONFIG.exists():
        return

    config_text = DEFAULT_CLI_PROXY_CONFIG.read_text(encoding='utf-8')
    match = re.search(
        r'(?m)^api-keys:\s*\r?\n\s*-\s*["\']?([^"\'\r\n]+)["\']?',
        config_text,
    )
    if match:
        os.environ['OPENAI_API_KEY'] = match.group(1).strip()
