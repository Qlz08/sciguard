$ErrorActionPreference = "Stop"

Write-Host "[SciGuard] Checking Docker daemon..."
docker info --format '{{.ServerVersion}}' | Out-Null
if ($LASTEXITCODE -ne 0) {
    throw "Docker daemon is not running or inaccessible."
}

Write-Host "[SciGuard] Cleaning lingering sciguard-sbx-* containers..."
$containers = docker ps -aq --filter "name=sciguard-sbx-"
if ($containers) {
    $containers | ForEach-Object { docker rm -f $_ | Out-Null }
}

Write-Host "[SciGuard] Verifying image sciguard-sandbox:v1..."
docker image inspect sciguard-sandbox:v1 --format '{{.Id}}' | Out-Null
if ($LASTEXITCODE -ne 0) {
    throw "Image sciguard-sandbox:v1 not found. Build it with: docker build -t sciguard-sandbox:v1 -f docker/Dockerfile.sandbox ."
}

Write-Host "[SciGuard] Sandbox reset complete."
