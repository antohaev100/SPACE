param(
    [switch]$DebugVis
)

$ErrorActionPreference = "Stop"

$cargoArgs = @("build", "--target", "wasm32-unknown-unknown", "--release")
if ($DebugVis) {
    Write-Host "Building Rust crate for wasm32-unknown-unknown (WebGPU + debug_vis)..."
    $cargoArgs += @("--features", "debug_vis")
} else {
    Write-Host "Building Rust crate for wasm32-unknown-unknown (Production stripped, WebGPU only)..."
}

& cargo @cargoArgs
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

if (Test-Path "dist") {
    Remove-Item -Recurse -Force "dist"
}
New-Item -ItemType Directory -Force -Path "dist\pkg" | Out-Null

Write-Host "Generating static JS/WASM bindings with wasm-bindgen..."
wasm-bindgen --target web --no-typescript --out-dir dist\pkg target\wasm32-unknown-unknown\release\solar_sdf_engine.wasm
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Copy-Item "web\index.html" "dist\index.html"
Copy-Item "web\style.css" "dist\style.css"

if ($DebugVis) {
    Write-Host "Static DEBUG build complete in .\dist\"
} else {
    Write-Host "Static PRODUCTION (debug-stripped) build complete in .\dist\"
}
Get-ChildItem -Recurse "dist" | Select-Object FullName, Length
