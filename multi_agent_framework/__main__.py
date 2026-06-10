"""Run the multi-agent control plane."""

from __future__ import annotations

import uvicorn

from server.web import create_app


def main() -> None:
    uvicorn.run(create_app(), host='127.0.0.1', port=8001)


if __name__ == '__main__':
    main()
