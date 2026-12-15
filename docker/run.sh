#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

if docker compose version >/dev/null 2>&1; then
  compose() { docker compose "$@"; }
elif command -v docker-compose >/dev/null 2>&1; then
  compose() { docker-compose "$@"; }
else
  echo "error: docker compose is not available (compose plugin or docker-compose binary)" >&2
  exit 1
fi

cmd="${1:-up}"
shift || true

case "$cmd" in
  build|up|shell)
    export DOCKER_GID=$(stat -c '%g' /var/run/docker.sock 2>/dev/null || echo 998)
    ;;&
  up)
    compose up -d --remove-orphans "$@"
    ;;
  logs)
    compose logs -f "${1:-slopfile}"
    ;;
  down)
    compose down
    ;;
  build)
    compose build "$@"
    ;;
  shell)
    compose exec slopfile "${@:-bash}"
    ;;
  send|abort|stop|status|list|init|create|kill|resume|question|tokens|llm-status|api-status)
    compose exec slopfile /usr/local/bin/sf "$cmd" "$@"
    ;;
  deploy)
    export SLOPFILE_DOCKERFILE=docker/Dockerfile.slopfile.prebuilt
    # `rebuild` means "fresh build" -- no stale `COPY target/debug/...` layer.
    if [ "${1:-}" = "rebuild" ]; then
      shift
      compose build --no-cache "$@"
    else
      compose build "$@"
    fi
    compose up -d --remove-orphans --no-build
    ;;
  *)
    echo "usage: $0 {build|up|down|logs|shell|send|stop|abort|kill|resume|status|list|init|create|question|tokens|llm-status|api-status|deploy [rebuild]}"
    exit 1
    ;;
esac
