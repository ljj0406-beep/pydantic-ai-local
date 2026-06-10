from __future__ import annotations

import uvicorn

from registry.registry_api import create_registry_app


def main() -> None:
    uvicorn.run(create_registry_app(), host='127.0.0.1', port=8500)


if __name__ == '__main__':
    main()
