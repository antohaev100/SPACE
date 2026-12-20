# Trigger remote GPU tests on Google Colab via Google Drive (colab_tunnel) and download
# report.json + PNG artifacts into .\colab_artifacts\
# Requires .gdrive_credentials.json (gitignored) or optional .colab.env.json HTTP fallback.
#
# Usage:
#   .\colab_drive_run.ps1 --transport drive --health
#   .\colab_drive_run.ps1 --transport drive --scenarios all --mode full
#   .\colab_drive_run.ps1 --transport drive --scenarios 03_planet_look_surface --mode debug

$ErrorActionPreference = "Stop"

python tools\colab_drive_client.py @args
if ($LASTEXITCODE -ne 0) {
    exit $LASTEXITCODE
}
