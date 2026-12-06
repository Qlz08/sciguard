#!/usr/bin/env bash
set -euo pipefail

echo "[SciGuard] Checking Docker daemon..."
docker info --format '{{.ServerVersion}}' >/dev/null

echo "[SciGuard] Cleaning lingering sciguard-sbx-* containers..."
containers=$(docker ps -aq --filter "name=sciguard-sbx-")
if [[ -n "${containers}" ]]; then
  docker rm -f ${containers} >/dev/null || true
fi

echo "[SciGuard] Verifying image sciguard-sandbox:v1..."
docker image inspect sciguard-sandbox:v1 --format '{{.Id}}' >/dev/null
echo "[SciGuard] Sandbox reset complete."
