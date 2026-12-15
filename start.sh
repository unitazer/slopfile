#!/usr/bin/env bash
set -euo pipefail

REPO="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export SLOPFILE_ADDR="${SLOPFILE_ADDR:-127.0.0.1:8787}"
export SLOPFILE_TRANSCRIPTS="${SLOPFILE_TRANSCRIPTS:-$REPO/shared/transcripts}"

# Readiness probe respects SLOPFILE_ADDR (host:port or [ipv6]:port).
_slopfile_host="${SLOPFILE_ADDR%:*}"
_slopfile_port="${SLOPFILE_ADDR##*:}"
_slopfile_host="${_slopfile_host#[}"
_slopfile_host="${_slopfile_host%]}"
_slopfile_host="${_slopfile_host:-127.0.0.1}"
_slopfile_port="${_slopfile_port:-8787}"

mkdir -p "$SLOPFILE_TRANSCRIPTS"

"$REPO/docker/run.sh" up

for _ in $(seq 1 100); do
  if (echo >/dev/tcp/"$_slopfile_host"/"$_slopfile_port") 2>/dev/null; then
    break
  fi
  sleep 0.1
done

if ! (echo >/dev/tcp/"$_slopfile_host"/"$_slopfile_port") 2>/dev/null; then
  echo "error: slopfile control port not ready at ${SLOPFILE_ADDR}" >&2
  echo "check: $REPO/docker/run.sh logs slopfile" >&2
  exit 1
fi

"$REPO/docker/run.sh" init 1 >/dev/null 2>&1 || true

if [ "${SLOPFILE_OPEN_EDITOR:-0}" = "1" ]; then
  nvim "$SLOPFILE_TRANSCRIPTS/1.md" -c Slopfile
else
  echo "slopfile running in docker (SLOPFILE_ADDR=$SLOPFILE_ADDR). Open your transcript and run your editor integration if desired."
fi
