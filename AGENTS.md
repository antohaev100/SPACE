# AI Agent Instructions — SPACE

## Running GPU Benchmarks & Visual Tests (Colab L4 via Google Drive)
The primary remote GPU transport is **Google Drive (`colab_tunnel`)** — you do **not** need a `trycloudflare.com` URL or token when `.gdrive_credentials.json` and `.gdrive_token.json` exist locally.

1. **Check Colab health first:**
   ```powershell
   .\colab_run.ps1 --transport drive --health
   ```
   Expect `"ready": true` and `"transport": "gdrive"`.

2. **Push code changes before remote runs** (unless passing `--no-pull`):
   - Colab pulls from `origin/main` when running `colab_run.ps1` without `--no-pull`.
   - Use `--no-pull --no-build` only when re-running the exact commit already built on Colab.

3. **Run full or selective benchmark + visual/debug suite:**
   ```powershell
   # Full 9-scenario suite (~60s end-to-end on L4 via Drive)
   .\colab_run.ps1 --transport drive --scenarios all --mode full --debug-views auto --debug-moments 3 --resolution 1280x720 --scale 0.50

   # Selective scenarios (quote comma lists in PowerShell)
   .\colab_run.ps1 --transport drive --scenarios '03,09' --mode full --debug-views auto --debug-moments 3
   ```

4. **Inspect results & images:**
   - All downloaded outputs land in `colab_artifacts/`:
     - `colab_artifacts/report.json` (metrics, pass/fail gates, diff stats)
     - `colab_artifacts/<scenario>/contact_sheet.png` (GPU-stitched Pass 2 keyframes)
     - `colab_artifacts/<scenario>/debug_matrix.png` (GPU-stitched Pass 3 debug views)
     - `diff_heatmap.png` / `debug_diff_heatmap.png` (generated when `golden_refs/` exists on Colab)
   - Both `result_*.json` and `artifacts_*.tar.gz` are **permanently deleted** from Google Drive immediately after download.

## Local Checks & Shell Notes
- **Shell:** Windows PowerShell 5.1 — use `;` and check `$LASTEXITCODE`, never `&&` or `||`.
- **Unit tests (including `naga` WGSL validation):**
  ```powershell
  cargo test --quiet
  cargo test --features debug_vis --quiet
  ```
- **Local stripped production WASM build:** `.\build.ps1`
- **Local headless GPU benchmark:** `.\bench.ps1 --scenarios '01,03' --mode full --resolution 960x427 --debug-moments 2`

## Never Commit
Never stage or commit `.gdrive_credentials.json`, `.gdrive_token.json`, `.colab.env.json`, `run_artifacts/`, or `colab_artifacts/`.
