#!/usr/bin/env python3
"""
GitHub Issues + Releases remote GPU benchmark worker for Google Colab.
Uses only Python stdlib — zero pip dependencies required.

How it works:
  1. Polls open GitHub Issues labeled `job:queued` every GITHUB_POLL_INTERVAL seconds (default: 15s).
  2. Claims the oldest queued issue by swapping `job:queued` -> `job:running`.
  3. Parses the JSON config from the issue body (`op`: "health" or "run").
  4. For `run`: optionally pulls/checks out git ref, builds `perf_bench`, executes it on Colab GPU,
     packages `run_artifacts/` into `artifacts.tar.gz`, creates a Release tagged `job-{number}`,
     and uploads `report.json` + `artifacts.tar.gz` as Release assets.
  5. Posts a summary comment (or error traceback), swaps the label to `job:done` or `job:failed`,
     and closes the issue.

Usage on Colab:
    export GITHUB_TOKEN="..."   # or set Colab Secret named GITHUB_TOKEN
    python3 /content/SPACE/tools/colab_github_worker.py
"""

import base64
import io
import json
import os
import pathlib
import re
import subprocess
import sys
import tarfile
import time
import traceback
import urllib.error
import urllib.parse
import urllib.request

DEFAULT_REPO = "antohaev100/SPACE"
REPO_DIR = pathlib.Path(os.environ.get("SPACE_REPO_DIR", "/content/SPACE")).resolve()
ARTIFACTS_DIR = REPO_DIR / "run_artifacts"
POLL_INTERVAL = max(5.0, float(os.environ.get("GITHUB_POLL_INTERVAL", "15")))
API_BASE = "https://api.github.com"

LABEL_QUEUED = "job:queued"
LABEL_RUNNING = "job:running"
LABEL_DONE = "job:done"
LABEL_FAILED = "job:failed"

REQUIRED_LABELS = [
    (LABEL_QUEUED, "0e8a16", "Queued remote Colab GPU benchmark job"),
    (LABEL_RUNNING, "fbca04", "Colab GPU benchmark job currently executing"),
    (LABEL_DONE, "1d76db", "Colab GPU benchmark job finished successfully"),
    (LABEL_FAILED, "d93f0b", "Colab GPU benchmark job failed"),
]


def resolve_token() -> str:
    token = os.environ.get("GITHUB_TOKEN", "").strip()
    if token:
        return token
    try:
        from google.colab import userdata  # type: ignore

        secret = userdata.get("GITHUB_TOKEN")
        if secret:
            return str(secret).strip()
    except Exception:
        pass
    raise SystemExit(
        "Missing GITHUB_TOKEN. Set Colab Secret 'GITHUB_TOKEN' (with Notebook access) "
        "or export GITHUB_TOKEN in the environment."
    )


def resolve_repo() -> str:
    env_repo = os.environ.get("GITHUB_REPO", "").strip()
    if env_repo:
        return env_repo
    try:
        proc = subprocess.run(
            ["git", "remote", "get-url", "origin"],
            cwd=str(REPO_DIR),
            capture_output=True,
            text=True,
            timeout=10,
        )
        if proc.returncode == 0:
            url = proc.stdout.strip()
            m = re.search(r"github\.com[:/]([^/]+/[^/\s]+?)(?:\.git)?$", url)
            if m:
                return m.group(1)
    except Exception:
        pass
    return DEFAULT_REPO


def gh_request(
    method: str,
    url: str,
    token: str,
    payload: dict | list | bytes | None = None,
    content_type: str = "application/json",
    timeout: int = 60,
) -> tuple[int, dict | list | None]:
    headers = {
        "Authorization": f"Bearer {token}",
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
        "User-Agent": "SPACE-Colab-GitHub-Worker/1.0",
    }
    data: bytes | None = None
    if isinstance(payload, bytes):
        data = payload
        headers["Content-Type"] = content_type
    elif payload is not None:
        data = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"

    req = urllib.request.Request(url, data=data, method=method, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read()
            if not raw:
                return resp.status, None
            return resp.status, json.loads(raw.decode("utf-8"))
    except urllib.error.HTTPError as exc:
        err_body = exc.read().decode("utf-8", errors="replace")
        try:
            parsed = json.loads(err_body)
        except Exception:
            parsed = {"message": err_body}
        return exc.code, parsed


def ensure_labels(repo: str, token: str) -> None:
    for name, color, desc in REQUIRED_LABELS:
        status, _ = gh_request(
            "POST",
            f"{API_BASE}/repos/{repo}/labels",
            token,
            payload={"name": name, "color": color, "description": desc},
        )
        if status not in (201, 422):
            print(f"[github-worker] Warning: could not ensure label '{name}' (HTTP {status})", flush=True)


def set_issue_job_label(repo: str, token: str, issue: dict, new_label: str) -> None:
    number = issue["number"]
    existing = [lbl["name"] for lbl in issue.get("labels", []) if isinstance(lbl, dict)]
    job_labels = {LABEL_QUEUED, LABEL_RUNNING, LABEL_DONE, LABEL_FAILED}
    kept = [lbl for lbl in existing if lbl not in job_labels]
    kept.append(new_label)
    status, resp = gh_request(
        "PUT",
        f"{API_BASE}/repos/{repo}/issues/{number}/labels",
        token,
        payload={"labels": kept},
    )
    if status not in (200, 201):
        raise RuntimeError(f"Failed setting labels on issue #{number}: HTTP {status} {resp}")


def post_comment(repo: str, token: str, issue_number: int, body: str) -> None:
    status, resp = gh_request(
        "POST",
        f"{API_BASE}/repos/{repo}/issues/{issue_number}/comments",
        token,
        payload={"body": body},
    )
    if status not in (200, 201):
        raise RuntimeError(f"Failed commenting on issue #{issue_number}: HTTP {status} {resp}")


def close_issue_with_label(repo: str, token: str, issue: dict, final_label: str) -> None:
    number = issue["number"]
    existing = [lbl["name"] for lbl in issue.get("labels", []) if isinstance(lbl, dict)]
    job_labels = {LABEL_QUEUED, LABEL_RUNNING, LABEL_DONE, LABEL_FAILED}
    kept = [lbl for lbl in existing if lbl not in job_labels]
    kept.append(final_label)
    status, resp = gh_request(
        "PATCH",
        f"{API_BASE}/repos/{repo}/issues/{number}",
        token,
        payload={"state": "closed", "labels": kept},
    )
    if status != 200:
        raise RuntimeError(f"Failed closing issue #{number}: HTTP {status} {resp}")


def parse_issue_config(body: str) -> dict:
    text = (body or "").strip()
    if not text:
        return {}
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL)
    candidate = fenced.group(1) if fenced else text
    parsed = json.loads(candidate)
    if not isinstance(parsed, dict):
        raise ValueError("Issue body JSON must be a JSON object")
    return parsed


def colab_gpu_env() -> dict:
    env = os.environ.copy()
    ld = env.get("LD_LIBRARY_PATH", "")
    if "/usr/lib64-nvidia" not in ld:
        env["LD_LIBRARY_PATH"] = f"/usr/lib64-nvidia:{ld}" if ld else "/usr/lib64-nvidia"
    icd_path = "/etc/vulkan/icd.d/nvidia_icd.json"
    if os.path.exists(icd_path):
        env["VK_ICD_FILENAMES"] = icd_path
    env["WGPU_BACKEND"] = "vulkan"
    cargo_bin = os.path.expanduser("~/.cargo/bin")
    if cargo_bin not in env.get("PATH", ""):
        env["PATH"] = f"{cargo_bin}:{env.get('PATH', '')}"
    return env


def run_cmd(cmd: list[str], env: dict, timeout_sec: int = 600) -> tuple[int, str, str]:
    proc = subprocess.run(
        cmd,
        cwd=str(REPO_DIR),
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout_sec,
    )
    return proc.returncode, proc.stdout, proc.stderr


def git_auth_args(token: str) -> list[str]:
    # Pass PAT via transient HTTP header so private repos pull cleanly without storing token in .git/config
    basic = base64.b64encode(f"x-access-token:{token}".encode("utf-8")).decode("ascii")
    return ["-c", f"http.https://github.com/.extraheader=AUTHORIZATION: basic {basic}"]


def build_artifacts_tar_gz(report_json: dict | None = None) -> bytes | None:
    if not ARTIFACTS_DIR.is_dir():
        return None
    allowed_dirs: set[str] | None = None
    if isinstance(report_json, dict) and isinstance(report_json.get("scenarios"), list):
        ids = {str(sc.get("id")) for sc in report_json["scenarios"] if isinstance(sc, dict) and sc.get("id")}
        if ids:
            allowed_dirs = ids
    buf = io.BytesIO()
    file_count = 0
    with tarfile.open(fileobj=buf, mode="w:gz", compresslevel=1) as tf:
        for item in sorted(ARTIFACTS_DIR.rglob("*")):
            if not (item.is_file() and item.suffix in (".png", ".json")):
                continue
            rel = item.relative_to(ARTIFACTS_DIR)
            if allowed_dirs is not None and len(rel.parts) > 1 and rel.parts[0] not in allowed_dirs:
                continue
            tf.add(item, arcname=rel.as_posix())
            file_count += 1
    if file_count == 0:
        return None
    return buf.getvalue()


def create_or_replace_release(
    repo: str, token: str, tag: str, target_sha: str, title: str, notes: str
) -> dict:
    # Delete any pre-existing release with the same tag (e.g. if an issue was re-queued)
    status, existing = gh_request("GET", f"{API_BASE}/repos/{repo}/releases/tags/{tag}", token)
    if status == 200 and isinstance(existing, dict) and existing.get("id"):
        gh_request("DELETE", f"{API_BASE}/repos/{repo}/releases/{existing['id']}", token)
        gh_request("DELETE", f"{API_BASE}/repos/{repo}/git/refs/tags/{tag}", token)

    payload = {
        "tag_name": tag,
        "name": title,
        "body": notes,
        "draft": False,
        "prerelease": True,
    }
    if target_sha:
        payload["target_commitish"] = target_sha

    status, rel = gh_request("POST", f"{API_BASE}/repos/{repo}/releases", token, payload=payload)
    if status not in (200, 201) or not isinstance(rel, dict):
        raise RuntimeError(f"Failed creating release '{tag}': HTTP {status} {rel}")
    return rel


def upload_release_asset(
    upload_url_template: str, token: str, filename: str, data: bytes, content_type: str
) -> dict:
    base_upload = upload_url_template.split("{", 1)[0]
    url = f"{base_upload}?name={urllib.parse.quote(filename)}"
    status, resp = gh_request(
        "POST", url, token, payload=data, content_type=content_type, timeout=300
    )
    if status not in (200, 201) or not isinstance(resp, dict):
        raise RuntimeError(f"Failed uploading asset '{filename}': HTTP {status} {resp}")
    return resp


def handle_health(env: dict) -> dict:
    _, sha, _ = run_cmd(["git", "rev-parse", "--short", "HEAD"], env, timeout_sec=10)
    _, branch, _ = run_cmd(["git", "rev-parse", "--abbrev-ref", "HEAD"], env, timeout_sec=10)
    _, gpu, _ = run_cmd(
        ["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"],
        env,
        timeout_sec=10,
    )
    bin_path = REPO_DIR / "target" / "bench-native" / "perf_bench"
    return {
        "ready": True,
        "transport": "github",
        "commit": sha.strip(),
        "branch": branch.strip(),
        "gpu": gpu.strip(),
        "repo_dir": str(REPO_DIR),
        "vulkan_icd_present": os.path.exists("/etc/vulkan/icd.d/nvidia_icd.json"),
        "perf_bench_built": bin_path.is_file(),
    }


def execute_run(
    token: str, do_pull: bool, do_build: bool, ref: str | None, bench_args: list[str]
) -> dict:
    env = colab_gpu_env()

    if do_pull:
        if ref:
            rc, out, err = run_cmd(
                ["git", *git_auth_args(token), "fetch", "--all", "--tags"], env, timeout_sec=90
            )
            if rc != 0:
                return {"exit_code": rc, "stage": "git_fetch", "stdout": out, "stderr": err}
            # Prefer origin/<ref> when ref is a remote branch so stale local branches (PG-005) are never used.
            rc_remote, _, _ = run_cmd(
                ["git", "show-ref", "--verify", "--quiet", f"refs/remotes/origin/{ref}"],
                env,
                timeout_sec=10,
            )
            if rc_remote == 0:
                rc, out, err = run_cmd(["git", "checkout", "-B", ref, f"origin/{ref}"], env, timeout_sec=30)
            else:
                rc, out, err = run_cmd(["git", "checkout", ref], env, timeout_sec=30)
            if rc != 0:
                return {
                    "exit_code": rc,
                    "stage": "git_checkout",
                    "stdout": out,
                    "stderr": err,
                }
        else:
            rc, out, err = run_cmd(
                ["git", *git_auth_args(token), "pull", "--ff-only"], env, timeout_sec=90
            )
            if rc != 0:
                return {"exit_code": rc, "stage": "git_pull", "stdout": out, "stderr": err}

    _, full_sha, _ = run_cmd(["git", "rev-parse", "HEAD"], env, timeout_sec=10)
    _, short_sha, _ = run_cmd(["git", "rev-parse", "--short", "HEAD"], env, timeout_sec=10)
    _, gpu, _ = run_cmd(
        ["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
        env,
        timeout_sec=10,
    )

    if do_build:
        rc, out, err = run_cmd(
            [
                "cargo",
                "build",
                "--profile",
                "bench-native",
                "--bin",
                "perf_bench",
                "--features",
                "native_bench",
            ],
            env,
            timeout_sec=600,
        )
        if rc != 0:
            return {
                "exit_code": rc,
                "stage": "build",
                "commit": short_sha.strip(),
                "full_commit": full_sha.strip(),
                "gpu": gpu.strip(),
                "stdout": out,
                "stderr": err,
            }

    bin_path = REPO_DIR / "target" / "bench-native" / "perf_bench"
    if not bin_path.is_file():
        return {
            "exit_code": 1,
            "stage": "perf_bench",
            "commit": short_sha.strip(),
            "full_commit": full_sha.strip(),
            "gpu": gpu.strip(),
            "stdout": "",
            "stderr": f"Binary not found at {bin_path}. Re-run without --no-build.",
        }

    rc, out, err = run_cmd([str(bin_path), *bench_args], env, timeout_sec=600)

    if "--anomaly-seq" in bench_args and ARTIFACTS_DIR.is_dir():
        analyzer = REPO_DIR / "tools" / "anomaly_analyzer.py"
        if analyzer.is_file():
            try:
                a_cmd = [
                    sys.executable,
                    str(analyzer),
                    str(ARTIFACTS_DIR),
                    "--flow",
                    "dis",
                    "--colormap",
                    "inferno",
                ]
                if os.environ.get("SPACE_ANOMALY_FLOW") in ("dis", "farneback", "raft"):
                    a_cmd[4] = os.environ["SPACE_ANOMALY_FLOW"]
                if os.environ.get("SPACE_ANOMALY_PERCEPTUAL") == "1":
                    a_cmd.append("--perceptual")
                arc, aout, aerr = run_cmd(a_cmd, env, timeout_sec=300)
                if aout:
                    out = f"{out}\n--- ANOMALY ANALYZER ---\n{aout}".lstrip()
                if arc != 0 and aerr:
                    err = f"{err}\nWarning: anomaly_analyzer exited {arc}: {aerr.strip()}".lstrip()
            except Exception as exc:
                err = f"{err}\nWarning: anomaly_analyzer skipped: {exc}".lstrip()

    report_json = None
    report_file = ARTIFACTS_DIR / "report.json"
    if report_file.is_file():
        try:
            report_json = json.loads(report_file.read_text(encoding="utf-8"))
        except Exception:
            report_json = None

    return {
        "exit_code": rc,
        "stage": "perf_bench",
        "commit": short_sha.strip(),
        "full_commit": full_sha.strip(),
        "gpu": gpu.strip(),
        "stdout": out,
        "stderr": err,
        "report": report_json,
    }


def format_summary_comment(
    issue_number: int, res: dict, release_url: str | None, uploaded_assets: list[str]
) -> str:
    rc = int(res.get("exit_code", 1))
    status_str = "PASSED" if rc == 0 else "FAILED"
    lines = [
        f"### Colab GPU Benchmark — {status_str}",
        f"- **Stage:** `{res.get('stage', 'unknown')}` (exit code `{rc}`)",
        f"- **Commit:** `{res.get('commit', 'unknown')}`",
        f"- **GPU:** `{res.get('gpu', 'unknown')}`",
    ]
    if release_url:
        assets_str = ", ".join(f"`{a}`" for a in uploaded_assets) if uploaded_assets else "none"
        lines.append(f"- **Release:** [`job-{issue_number}`]({release_url}) (assets: {assets_str})")

    report = res.get("report")
    if isinstance(report, dict) and isinstance(report.get("scenarios"), list):
        lines.append("")
        lines.append("| Scenario | Avg FPS | Raymarch (ms) | Bake (ms) | Atlas Used | Active Levels |")
        lines.append("|---|---:|---:|---:|---:|---|")
        for sc in report["scenarios"]:
            sid = sc.get("id", "?")
            perf = sc.get("perf") if isinstance(sc.get("perf"), dict) else sc
            passes = perf.get("gpu_passes_avg_ms") if isinstance(perf.get("gpu_passes_avg_ms"), dict) else {}
            fps = perf.get("avg_fps")
            rm = passes.get("raymarch", perf.get("gpu_raymarch_avg_ms"))
            bake = passes.get("bake_bricks", perf.get("gpu_bake_bricks_avg_ms"))
            atlas = perf.get("atlas_used_end", "-")
            levels = perf.get("active_levels_end", "-")
            fps_s = f"{fps:.1f}" if isinstance(fps, (int, float)) else "-"
            rm_s = f"{rm:.2f}" if isinstance(rm, (int, float)) else "-"
            bake_s = f"{bake:.3f}" if isinstance(bake, (int, float)) else "-"
            lines.append(f"| `{sid}` | {fps_s} | {rm_s} | {bake_s} | {atlas} | `{levels}` |")

    def _tail(text: str, limit: int = 3500) -> str:
        t = (text or "").strip()
        if len(t) <= limit:
            return t
        return "... (truncated)\n" + t[-limit:]

    if rc != 0:
        if res.get("stderr"):
            lines.append("\n<details><summary>stderr</summary>\n\n```\n" + _tail(res["stderr"]) + "\n```\n</details>")
        if res.get("stdout"):
            lines.append("\n<details><summary>stdout</summary>\n\n```\n" + _tail(res["stdout"]) + "\n```\n</details>")

    meta = {
        "exit_code": rc,
        "stage": res.get("stage"),
        "commit": res.get("commit"),
        "gpu": res.get("gpu"),
        "release_tag": f"job-{issue_number}" if release_url else None,
        "assets": uploaded_assets,
    }
    lines.append("\n```json\n" + json.dumps(meta, indent=2) + "\n```")
    return "\n".join(lines)


def process_issue(repo: str, token: str, issue: dict) -> None:
    number = issue["number"]
    title = issue.get("title", "")
    print(f"[github-worker] Claiming issue #{number}: {title}", flush=True)
    set_issue_job_label(repo, token, issue, LABEL_RUNNING)

    try:
        cfg = parse_issue_config(issue.get("body", ""))
        op = str(cfg.get("op", "run")).lower()

        if op == "health":
            info = handle_health(colab_gpu_env())
            comment = "### Colab GPU Worker Health\n```json\n" + json.dumps(info, indent=2) + "\n```"
            post_comment(repo, token, number, comment)
            close_issue_with_label(repo, token, issue, LABEL_DONE)
            print(f"[github-worker] Completed health check issue #{number}", flush=True)
            return

        do_pull = bool(cfg.get("pull", True))
        do_build = bool(cfg.get("build", True))
        ref = cfg.get("ref")
        ref_str = str(ref).strip() if ref else None
        bench_args = [
            str(a)
            for a in cfg.get(
                "args",
                [
                    "--scenarios",
                    "all",
                    "--mode",
                    "full",
                    "--debug-views",
                    "auto",
                    "--resolution",
                    "1280x720",
                    "--scale",
                    "0.50",
                ],
            )
        ]
        upload_artifacts = bool(cfg.get("upload_artifacts", True))

        t0 = time.time()
        res = execute_run(token, do_pull, do_build, ref_str, bench_args)
        elapsed = time.time() - t0
        rc = int(res.get("exit_code", 1))

        release_url = None
        uploaded_assets: list[str] = []
        if upload_artifacts and ARTIFACTS_DIR.is_dir():
            report_file = ARTIFACTS_DIR / "report.json"
            tar_bytes = build_artifacts_tar_gz(res.get("report"))
            if report_file.is_file() or tar_bytes is not None:
                tag = f"job-{number}"
                rel = create_or_replace_release(
                    repo,
                    token,
                    tag=tag,
                    target_sha=res.get("full_commit", ""),
                    title=f"Benchmark Job #{number}",
                    notes=f"Automated Colab GPU benchmark artifacts for issue #{number} (elapsed {elapsed:.1f}s).",
                )
                release_url = rel.get("html_url")
                upload_tpl = rel["upload_url"]

                if report_file.is_file():
                    upload_release_asset(
                        upload_tpl,
                        token,
                        "report.json",
                        report_file.read_bytes(),
                        "application/json",
                    )
                    uploaded_assets.append("report.json")

                if tar_bytes is not None:
                    upload_release_asset(
                        upload_tpl,
                        token,
                        "artifacts.tar.gz",
                        tar_bytes,
                        "application/gzip",
                    )
                    uploaded_assets.append("artifacts.tar.gz")

        comment = format_summary_comment(number, res, release_url, uploaded_assets)
        post_comment(repo, token, number, comment)
        close_issue_with_label(repo, token, issue, LABEL_DONE if rc == 0 else LABEL_FAILED)
        print(
            f"[github-worker] Completed issue #{number} (rc={rc}, elapsed={elapsed:.1f}s, assets={uploaded_assets})",
            flush=True,
        )
    except Exception as exc:
        tb = traceback.format_exc()
        print(f"[github-worker] Exception while handling issue #{number}: {exc}", flush=True)
        try:
            err_comment = (
                f"### Colab GPU Benchmark — WORKER ERROR\n\n```\n{tb[-4000:]}\n```"
            )
            post_comment(repo, token, number, err_comment)
            close_issue_with_label(repo, token, issue, LABEL_FAILED)
        except Exception as cleanup_exc:
            print(f"[github-worker] Failed reporting error on issue #{number}: {cleanup_exc}", flush=True)


def main() -> None:
    token = resolve_token()
    repo = resolve_repo()
    ensure_labels(repo, token)
    print("=" * 68, flush=True)
    print("COLAB GITHUB BENCHMARK WORKER READY", flush=True)
    print(f"Repo          : {repo}", flush=True)
    print(f"Local repo    : {REPO_DIR}", flush=True)
    print(f"Poll interval : {POLL_INTERVAL:.0f}s", flush=True)
    print(f"Listening for : open issues labeled '{LABEL_QUEUED}'", flush=True)
    print("=" * 68, flush=True)

    list_url = (
        f"{API_BASE}/repos/{repo}/issues"
        f"?labels={urllib.parse.quote(LABEL_QUEUED)}&state=open&sort=created&direction=asc&per_page=10"
    )

    try:
        while True:
            status, issues = gh_request("GET", list_url, token, timeout=30)
            if status == 200 and isinstance(issues, list):
                queued = [it for it in issues if isinstance(it, dict) and "pull_request" not in it]
                if queued:
                    process_issue(repo, token, queued[0])
                    continue
            else:
                print(f"[github-worker] Poll warning: HTTP {status} {issues}", flush=True)
            time.sleep(POLL_INTERVAL)
    except KeyboardInterrupt:
        print("\nShutting down Colab GitHub worker...")


if __name__ == "__main__":
    main()
