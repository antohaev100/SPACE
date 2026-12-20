# Trigger remote GPU tests on Google Colab via GitHub Issues & Releases and download
# report.json + PNG artifacts into .\colab_artifacts\
# Requires GITHUB_TOKEN env var (or gitignored .github_token / .env file).
#
# Usage:
#   .\colab_github_run.ps1 --health
#   .\colab_github_run.ps1 --scenarios all --mode full --cleanup
#   .\colab_github_run.ps1 --no-pull --no-build --scenarios 03,09 --mode full

$ErrorActionPreference = "Stop"

python tools\colab_github_client.py @args
if ($LASTEXITCODE -ne 0) {
    exit $LASTEXITCODE
}
