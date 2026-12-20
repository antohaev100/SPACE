#!/usr/bin/env python3
"""
CLI client that triggers remote GPU benchmarks on Google Colab via GitHub Issues & Releases
and downloads report.json + PNG contact sheets & debug matrices into ./colab_artifacts/.

Uses only Python stdlib — zero pip dependencies required (works in AI Studio terminal or locally).

Token lookup order:
  1. --token flag
  2. GITHUB_TOKEN environment variable
  3. ./.github_token (gitignored, raw token)
  4. ./.env (gitignored, GITHUB_TOKEN=...)

Examples:
  python3 tools/colab_github_client.py --health
  python3 tools/colab_github_client.py --scenarios 03,09 --mode full --debug-views auto --debug-moments 3
  python3 tools/colab_github_client.py --no-pull --no-build --cleanup --scenarios 03 --mode full
  python3 tools/colab_github_client.py --config bench_job.json --out-dir results/job-{job} --cleanup
"""

import argparse
import io
import json
import os
import pathlib
import re
import subprocess
import sys
import tarfile
import time
import urllib.error
import urllib.parse
import urllib.request

DEFAULT_REPO = "antohaev100/SPACE"
API_BASE = "https://api.github.com"

LABEL_QUEUED = "job:queued"
LABEL_RUNNING = "job:running"
LABEL_DONE = "job:done"
LABEL_FAILED = "job:failed"


class _CrossHostNoAuthRedirect(urllib.request.HTTPRedirectHandler):
    """Strip Authorization header when GitHub redirects Release downloads to objects.githubusercontent.com."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        new_req = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new_req is None:
            return None
        orig_host = urllib.parse.urlparse(req.full_url).netloc.lower()
        next_host = urllib.parse.urlparse(newurl).netloc.lower()
        if orig_host != next_host:
            new_req.remove_header("Authorization")
            new_req.remove_header("authorization")
        return new_req


def resolve_token(token_arg: str | None) -> str:
    if token_arg and token_arg.strip():
        return token_arg.strip()
    env_tok = os.environ.get("GITHUB_TOKEN", "").strip()
    if env_tok:
        return env_tok
    tok_file = pathlib.Path(".github_token")
    if tok_file.is_file():
        val = tok_file.read_text(encoding="utf-8").strip()
        if val:
            return val
    env_file = pathlib.Path(".env")
    if env_file.is_file():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            if k.strip() == "GITHUB_TOKEN":
                val = v.strip().strip('"').strip("'")
                if val:
                    return val
    raise SystemExit(
        "Missing GITHUB_TOKEN. Set the GITHUB_TOKEN environment variable, pass --token, "
        "or create a gitignored .github_token / .env file."
    )


def resolve_repo(repo_arg: str | None) -> str:
    if repo_arg and repo_arg.strip():
        return repo_arg.strip()
    env_repo = os.environ.get("GITHUB_REPO", "").strip()
    if env_repo:
        return env_repo
    try:
        proc = subprocess.run(
            ["git", "remote", "get-url", "origin"],
            capture_output=True,
            text=True,
            timeout=5,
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
    payload: dict | list | None = None,
    timeout: int = 30,
) -> tuple[int, dict | list | None]:
    headers = {
        "Authorization": f"Bearer {token}",
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
        "User-Agent": "SPACE-Colab-GitHub-Client/1.0",
    }
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    if data is not None:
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


def download_release_asset(asset_api_url: str, token: str, timeout: int = 180) -> bytes:
    opener = urllib.request.build_opener(_CrossHostNoAuthRedirect())
    req = urllib.request.Request(
        asset_api_url,
        headers={
            "Authorization": f"Bearer {token}",
            "Accept": "application/octet-stream",
            "X-GitHub-Api-Version": "2022-11-28",
            "User-Agent": "SPACE-Colab-GitHub-Client/1.0",
        },
    )
    with opener.open(req, timeout=timeout) as resp:
        return resp.read()


def extract_tar_gz_bytes(raw: bytes, out_dir: pathlib.Path) -> list[pathlib.Path]:
    out_resolved = out_dir.resolve()
    extracted: list[pathlib.Path] = []
    with tarfile.open(fileobj=io.BytesIO(raw), mode="r:gz") as tf:
        for member in tf.getmembers():
            if not member.isfile():
                continue
            dst = (out_dir / member.name).resolve()
            if not str(dst).startswith(str(out_resolved) + os.sep) and dst != out_resolved:
                continue
            dst.parent.mkdir(parents=True, exist_ok=True)
            src = tf.extractfile(member)
            if src is not None:
                dst.write_bytes(src.read())
                extracted.append(dst)
    return extracted


def fetch_latest_comment_body(repo: str, token: str, issue_number: int) -> str:
    status, comments = gh_request(
        "GET", f"{API_BASE}/repos/{repo}/issues/{issue_number}/comments?per_page=20", token
    )
    if status == 200 and isinstance(comments, list) and comments:
        return str(comments[-1].get("body", ""))
    return ""


def parse_json_block(text: str) -> dict | None:
    matches = re.findall(r"```json\s*(\{.*?\})\s*```", text or "", flags=re.DOTALL)
    if not matches:
        return None
    try:
        parsed = json.loads(matches[-1])
        return parsed if isinstance(parsed, dict) else None
    except Exception:
        return None


def cleanup_release(repo: str, token: str, tag: str, release_id: int | None) -> None:
    if release_id is not None:
        gh_request("DELETE", f"{API_BASE}/repos/{repo}/releases/{release_id}", token)
    gh_request("DELETE", f"{API_BASE}/repos/{repo}/git/refs/tags/{tag}", token)


def _fmt_hw(hw: dict | None) -> str:
    if not isinstance(hw, dict):
        return ""
    parts = []
    vp = hw.get("vram_peak_mb")
    vt = hw.get("vram_total_mb")
    if isinstance(vp, (int, float)):
        parts.append(f"VRAM={vp:.0f}/{vt:.0f}MB" if isinstance(vt, (int, float)) else f"VRAM={vp:.0f}MB")
    ga = hw.get("gpu_util_avg_pct")
    if isinstance(ga, (int, float)):
        parts.append(f"GPU={ga:.0f}%")
    rr = hw.get("ram_rss_mb")
    if isinstance(rr, (int, float)):
        parts.append(f"RAM={rr:.0f}MB")
    cu = hw.get("cpu_util_pct")
    if isinstance(cu, (int, float)):
        parts.append(f"CPU={cu:.0f}%")
    return " ".join(parts)


def print_report_summary(report: dict, out_dir: pathlib.Path) -> None:
    scenarios = report.get("scenarios")
    if not isinstance(scenarios, list):
        return
    print("\n--- BENCHMARK SUMMARY ---")
    meta = report.get("meta") if isinstance(report.get("meta"), dict) else {}
    suite_hw = _fmt_hw(meta.get("system_metrics"))
    if suite_hw:
        print(f"  [Suite Hardware] {suite_hw}")
    for sc in scenarios:
        sid = sc.get("id", "?")
        perf = sc.get("perf") if isinstance(sc.get("perf"), dict) else sc
        passes = perf.get("gpu_passes_avg_ms") if isinstance(perf.get("gpu_passes_avg_ms"), dict) else {}
        fps = perf.get("avg_fps")
        rm = passes.get("raymarch", perf.get("gpu_raymarch_avg_ms"))
        bake = passes.get("bake_bricks", perf.get("gpu_bake_bricks_avg_ms"))
        atlas = perf.get("atlas_used_end", "-")
        levels = perf.get("active_levels_end", "-")
        fps_s = f"{fps:.1f} FPS" if isinstance(fps, (int, float)) else "-"
        rm_s = f"raymarch={rm:.2f}ms" if isinstance(rm, (int, float)) else ""
        bake_s = f"bake={bake:.3f}ms" if isinstance(bake, (int, float)) else ""
        hw_s = _fmt_hw(perf.get("system_metrics"))
        hw_part = f" | {hw_s}" if hw_s else ""
        print(f"  {sid}: {fps_s} | {rm_s} {bake_s} | atlas={atlas} | levels={levels}{hw_part}")
    print(f"Report saved at: {out_dir / 'report.json'}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run SPACE GPU benchmarks on Google Colab via GitHub Issues & Releases"
    )
    parser.add_argument("--repo", help=f"GitHub owner/repo (default: auto or {DEFAULT_REPO})")
    parser.add_argument("--token", help="GitHub Fine-Grained PAT (or set GITHUB_TOKEN env var)")
    parser.add_argument("--config", help="Optional JSON config file for job payload")
    parser.add_argument("--health", action="store_true", help="Check Colab GitHub worker health")
    parser.add_argument("--ref", help="Git branch, tag, or commit SHA to checkout on Colab")
    parser.add_argument("--no-pull", action="store_true", help="Skip git pull on Colab")
    parser.add_argument("--no-build", action="store_true", help="Skip cargo build on Colab")
    parser.add_argument(
        "--out-dir",
        default="colab_artifacts",
        help="Output directory (supports {job} placeholder, e.g. results/job-{job})",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=600,
        help="Hard timeout in seconds while waiting for Colab (default: 600)",
    )
    parser.add_argument(
        "--poll-interval",
        type=float,
        default=None,
        help="Polling interval in seconds (default: 5 for --health, 15 for benchmark runs)",
    )
    parser.add_argument(
        "--cleanup",
        action="store_true",
        help="Delete temporary GitHub Release and tag after downloading artifacts",
    )
    parser.add_argument(
        "bench_args",
        nargs=argparse.REMAINDER,
        help="Arguments forwarded to perf_bench (use `-- ...` or pass directly)",
    )
    args, unknown = parser.parse_known_args()

    token = resolve_token(args.token)
    repo = resolve_repo(args.repo)

    payload: dict = {}
    if args.config:
        payload = json.loads(pathlib.Path(args.config).read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise SystemExit("--config must contain a JSON object")

    if args.health:
        payload["op"] = "health"
        title = "[colab-job] health check"
    else:
        payload.setdefault("op", "run")
        if args.no_pull:
            payload["pull"] = False
        else:
            payload.setdefault("pull", True)
        if args.no_build:
            payload["build"] = False
        else:
            payload.setdefault("build", True)
        if args.ref:
            payload["ref"] = args.ref

        forwarded = [a for a in (unknown + args.bench_args) if a != "--"]
        if forwarded:
            payload["args"] = forwarded
        elif "args" not in payload:
            payload["args"] = [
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
            ]
        arg_preview = " ".join(str(a) for a in payload["args"])
        title = f"[colab-job] perf_bench {arg_preview}"[:120]

    issue_body = "```json\n" + json.dumps(payload, indent=2) + "\n```\n"
    status, created = gh_request(
        "POST",
        f"{API_BASE}/repos/{repo}/issues",
        token,
        payload={"title": title, "body": issue_body, "labels": [LABEL_QUEUED]},
    )
    if status not in (200, 201) or not isinstance(created, dict):
        raise SystemExit(f"Failed creating GitHub job issue in {repo}: HTTP {status} {created}")

    issue_number = int(created["number"])
    issue_url = created.get("html_url", f"https://github.com/{repo}/issues/{issue_number}")
    print(f"Queued Colab job #{issue_number} -> {issue_url}", flush=True)

    poll_interval = args.poll_interval
    if poll_interval is None:
        poll_interval = 5.0 if args.health else 15.0
    poll_interval = max(3.0, poll_interval)

    deadline = time.time() + max(15, args.timeout)
    last_state_msg = ""
    final_label = None

    while time.time() < deadline:
        time.sleep(poll_interval)
        st, issue = gh_request("GET", f"{API_BASE}/repos/{repo}/issues/{issue_number}", token)
        if st != 200 or not isinstance(issue, dict):
            print(f"Warning: poll failed (HTTP {st}); retrying...", file=sys.stderr, flush=True)
            continue

        labels = {lbl["name"] for lbl in issue.get("labels", []) if isinstance(lbl, dict)}
        state = issue.get("state", "open")
        state_msg = f"state={state} labels={sorted(labels)}"
        if state_msg != last_state_msg:
            print(f"[job #{issue_number}] {state_msg}", flush=True)
            last_state_msg = state_msg

        if LABEL_DONE in labels:
            final_label = LABEL_DONE
            break
        if LABEL_FAILED in labels:
            final_label = LABEL_FAILED
            break
        if state == "closed":
            final_label = LABEL_DONE
            break

    if final_label is None:
        print(
            f"Timed out after {args.timeout}s waiting for Colab worker. Check issue: {issue_url}",
            file=sys.stderr,
        )
        sys.exit(124)

    comment_body = fetch_latest_comment_body(repo, token, issue_number)
    if args.health:
        parsed = parse_json_block(comment_body)
        if parsed is not None:
            print(json.dumps(parsed, indent=2))
        else:
            print(comment_body)
        sys.exit(0 if final_label == LABEL_DONE else 1)

    out_dir_str = args.out_dir.replace("{job}", str(issue_number))
    out_dir = pathlib.Path(out_dir_str)
    out_dir.mkdir(parents=True, exist_ok=True)

    tag = f"job-{issue_number}"
    rel_status, rel = gh_request("GET", f"{API_BASE}/repos/{repo}/releases/tags/{tag}", token)
    downloaded_files: list[pathlib.Path] = []
    release_id: int | None = None

    if rel_status == 200 and isinstance(rel, dict):
        release_id = rel.get("id")
        assets = rel.get("assets", [])
        t0 = time.time()
        for asset in assets:
            name = asset.get("name", "")
            asset_url = asset.get("url")
            if not name or not asset_url:
                continue
            raw = download_release_asset(asset_url, token)
            if name.endswith(".tar.gz"):
                extracted = extract_tar_gz_bytes(raw, out_dir)
                downloaded_files.extend(extracted)
            else:
                dst = out_dir / name
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.write_bytes(raw)
                downloaded_files.append(dst)
        png_count = sum(1 for p in downloaded_files if p.suffix == ".png")
        print(
            f"Downloaded {len(downloaded_files)} file(s) ({png_count} PNGs) from Release '{tag}' "
            f"-> {out_dir}/ ({time.time() - t0:.2f}s)"
        )

        if args.cleanup:
            cleanup_release(repo, token, tag, release_id)
            print(f"Cleaned up temporary Release & tag '{tag}'.")
    else:
        print(f"Note: no Release found for tag '{tag}' (HTTP {rel_status}).")

    report_path = out_dir / "report.json"
    if report_path.is_file():
        try:
            report = json.loads(report_path.read_text(encoding="utf-8"))
            print_report_summary(report, out_dir)
        except Exception as exc:
            print(f"Warning: could not parse {report_path}: {exc}", file=sys.stderr)
    elif comment_body:
        print("\n--- WORKER COMMENT ---")
        print(comment_body)

    if downloaded_files:
        pngs = sorted(p for p in downloaded_files if p.suffix == ".png")
        if pngs:
            print("\nDownloaded images:")
            for p in pngs:
                print(f"  {p.as_posix()}")

    if final_label != LABEL_DONE:
        if comment_body:
            print("\n--- WORKER COMMENT ---", file=sys.stderr)
            print(comment_body, file=sys.stderr)
        print(f"\nJob #{issue_number} failed. See issue: {issue_url}", file=sys.stderr)
        sys.exit(1)

    meta = parse_json_block(comment_body) or {}
    sys.exit(int(meta.get("exit_code", 0)))


if __name__ == "__main__":
    main()
