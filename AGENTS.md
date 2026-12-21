# AI Agent Instructions — SPACE

> **Building Procedural Generation (Biomes, Geology, Flora, Ant-Scale Objects)?** Read **[PROCGEN_AGENT_GUIDE.md](PROCGEN_AGENT_GUIDE.md)** first for exact shader/material entry points, multi-LOD WGSL/Rust worked examples, and the mandatory multi-distance Google Colab visual inspection workflow (paired with [Natural_Objects_Nested_List_Cosmic_to_Ant.md](Natural_Objects_Nested_List_Cosmic_to_Ant.md) and [ProcGen_spec.md](ProcGen_spec.md)).

This repository supports **two** remote Google Colab GPU benchmark transports:
1. **Google Drive tunnel (`colab_drive_*`)** — fastest for local Windows/Antigravity machines with `.gdrive_credentials.json` (see [COLAB_DRIVE_SETUP.md](COLAB_DRIVE_SETUP.md)).
2. **GitHub Issues & Releases (`colab_github_*`)** — works from Google AI Studio or any terminal with `GITHUB_TOKEN` and zero pip dependencies (see [COLAB_GITHUB_SETUP.md](COLAB_GITHUB_SETUP.md)).

---

## Option A: Running GPU Benchmarks via Google Drive (`colab_tunnel`)

1. **Check Colab health first:**
   ```powershell
   .\colab_drive_run.ps1 --transport drive --health
   ```
   Expect `"ready": true` and `"transport": "gdrive"`.

2. **Push code changes before remote runs** (unless passing `--no-pull`):
   - Colab pulls from `origin/main` when running `colab_drive_run.ps1` without `--no-pull`.
   - Use `--no-pull --no-build` only when re-running the exact commit already built on Colab.

3. **Run full or selective benchmark + visual/debug suite:**
   ```powershell
   # Full 9-scenario suite (~60s end-to-end on L4 via Drive)
   .\colab_drive_run.ps1 --transport drive --scenarios all --mode full --debug-views auto --debug-moments 3 --resolution 1280x720 --scale 0.50

   # Selective scenarios (quote comma lists in PowerShell)
   .\colab_drive_run.ps1 --transport drive --scenarios '03,09' --mode full --debug-views auto --debug-moments 3
   ```

---

## Option B: Running GPU Benchmarks via GitHub Issues & Releases (AI Studio / Any Terminal)

Requires `GITHUB_TOKEN` in the environment (or gitignored `.github_token` / `.env`) and `tools/colab_github_worker.py` running in Colab.

1. **Check Colab health first:**
   ```bash
   python3 tools/colab_github_client.py --health
   ```
   Expect `"ready": true` and `"transport": "github"`.

2. **Push/sync code changes to GitHub before running** (unless passing `--no-pull`). Use `--ref <branch_or_sha>` to target a specific branch or commit.

3. **Run full or selective benchmark + visual/debug suite:**
   ```bash
   # Full 9-scenario suite (cleans up temporary Release after download)
   python3 tools/colab_github_client.py --cleanup --scenarios all --mode full --debug-views auto --debug-moments 3 --resolution 1280x720 --scale 0.50

   # Selective scenarios
   python3 tools/colab_github_client.py --cleanup --scenarios 03,09 --mode full --debug-views auto --debug-moments 3
   ```
   *(On Windows PowerShell, you can also use `.\colab_github_run.ps1` with the same flags.)*

---

## Inspecting Results & Images (Both Transports)
- All downloaded outputs land in `colab_artifacts/` (or `--out-dir`):
  - `colab_artifacts/report.json` (metrics, pass/fail gates, diff stats)
  - `colab_artifacts/<scenario>/contact_sheet.png` (GPU-stitched Pass 2 keyframes)
  - `colab_artifacts/<scenario>/debug_matrix.png` (GPU-stitched Pass 3 debug views)
  - `diff_heatmap.png` / `debug_diff_heatmap.png` (generated when `golden_refs/` exists on Colab)
- Drive transport permanently deletes `result_*.json` and `artifacts_*.tar.gz` immediately after download.
- GitHub transport deletes the temporary `job-{number}` Release & tag when `--cleanup` is passed.

## Local Checks & Shell Notes
- **Shell (Windows):** PowerShell 5.1 — use `;` and check `$LASTEXITCODE`, never `&&` or `||`.
- **Unit tests (including `naga` WGSL validation):**
  ```powershell
  cargo test --quiet
  cargo test --features debug_vis --quiet
  ```
- **Local stripped production WASM build:** `.\build.ps1`
- **Local headless GPU benchmark:** `.\bench.ps1 --scenarios '01,03' --mode full --resolution 960x427 --debug-moments 2`

## Never Commit
Never stage or commit `.gdrive_credentials.json`, `.gdrive_token.json`, `.colab.env.json`, `.github_token`, `.env`, `run_artifacts/`, `colab_artifacts/`, or `results/`.
