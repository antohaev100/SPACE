# Run the headless native GPU performance benchmark (6 scenarios)
# Usage:
#   .\bench.ps1
#   .\bench.ps1 --tag baseline
#   .\bench.ps1 --scenario 01
#   .\bench.ps1 --compare perf_results/baseline.json

$ErrorActionPreference = "Stop"

cargo run --profile bench-native --bin perf_bench --features native_bench -- @args
if ($LASTEXITCODE -ne 0) {
    exit $LASTEXITCODE
}
