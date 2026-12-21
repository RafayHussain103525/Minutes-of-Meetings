#!/usr/bin/env bash
# One container, four roles: Redis broker, Celery worker, FastAPI backend and
# the static dashboard. SQLite in /data is the database. If any process dies,
# tear the rest down so Docker restarts the whole container.
set -uo pipefail

# Redis is used only as the Celery broker/result transport. Persistence is off:
# the durable job state is SQLite on /data.
redis-server --bind 127.0.0.1 --port 6379 --save "" --appendonly no --dir /tmp --daemonize no &
redis_pid=$!

for _ in $(seq 1 50); do
    if redis-cli -h 127.0.0.1 -p 6379 ping >/dev/null 2>&1; then
        break
    fi
    sleep 0.2
done

# Create the data directories and SQLite schema before the worker or API starts.
python -c "from config.settings import get_settings; from src.db import init_db; s = get_settings(); s.ensure_directories(); init_db(s)"

python -m celery -A src.workers.celery_app.celery_app worker \
    --loglevel=INFO --queues=gpu --concurrency=1 --max-tasks-per-child=1 &
celery_pid=$!

uvicorn src.api.main:app --host 0.0.0.0 --port 8000 &
api_pid=$!

stop_all() {
    kill -TERM "$api_pid" "$celery_pid" "$redis_pid" 2>/dev/null || true
    wait 2>/dev/null || true
}
trap 'stop_all; exit 0' TERM INT

wait -n "$api_pid" "$celery_pid" "$redis_pid"
status=$?
stop_all
exit "$status"
