#!/usr/bin/env bash
set -euo pipefail

python scripts/start_registry.py &
python scripts/start_orchestrator.py &
python scripts/start_math_agent.py &
python scripts/start_writer_agent.py &

wait
