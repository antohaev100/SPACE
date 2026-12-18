# Trigger remote GPU tests on Google Colab and download report.json + PNG artifacts into .\colab_artifacts\
# Requires .colab.env.json (gitignored) or COLAB_URL / COLAB_TOKEN env vars.
#
# Usage:
#   .\colab_run.ps1 --health
#   .\colab_run.ps1 -- --scenarios all --mode full
#   .\colab_run.ps1 -- --scenarios 03_planet_look_surface --mode debug

$ErrorActionPreference = "Stop"

python tools\colab_client.py @args
if ($LASTEXITCODE -ne 0) {
    exit $LASTEXITCODE
}
