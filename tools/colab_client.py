#!/usr/bin/env python3
"""
Local CLI client that triggers remote GPU benchmarks/tests on Google Colab
and downloads report.json + PNG contact sheets & debug matrices into ./colab_artifacts/.

Config lookup order:
  1. --url / --token flags
  2. COLAB_URL / COLAB_TOKEN environment variables
  3. ./.colab.env.json (gitignored): {"url": "https://...", "token": "..."}
"""

import argparse
import concurrent.futures
import io
import json
import os
import pathlib
import sys
import tarfile
import urllib.error
import urllib.request


def load_config(url_arg: str | None, token_arg: str | None) -> tuple[str, str]:
    url = url_arg or os.environ.get("COLAB_URL")
    token = token_arg or os.environ.get("COLAB_TOKEN")

    cfg_path = pathlib.Path(".colab.env.json")
    if (not url or not token) and cfg_path.is_file():
        data = json.loads(cfg_path.read_text(encoding="utf-8"))
        url = url or data.get("url")
        token = token or data.get("token")

    if not url or not token:
        raise SystemExit(
            "Missing Colab URL/token. Pass --url/--token, set COLAB_URL/COLAB_TOKEN, "
            "or create .colab.env.json with {\"url\": \"...\", \"token\": \"...\"}."
        )
    return url.rstrip("/"), token


def http_get(url: str, token: str, timeout: int = 30) -> bytes:
    req = urllib.request.Request(url, headers={"Authorization": f"Bearer {token}"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def http_post_json(url: str, token: str, payload: dict, timeout: int = 620) -> dict:
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        method="POST",
        headers={
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
        },
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def download_artifact(base_url: str, token: str, rel_path: str, out_dir: pathlib.Path) -> None:
    raw = http_get(f"{base_url}/artifact/{rel_path.lstrip('/')}", token, timeout=60)
    dst = out_dir / rel_path
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_bytes(raw)


def download_artifacts_bundle(base_url: str, token: str, out_dir: pathlib.Path) -> int:
    raw = http_get(f"{base_url}/artifacts.tar.gz", token, timeout=120)
    out_resolved = out_dir.resolve()
    count = 0
    with tarfile.open(fileobj=io.BytesIO(raw), mode="r:gz") as tf:
        for member in tf.getmembers():
            if not member.isfile():
                continue
            dst = (out_dir / member.name).resolve()
            if not str(dst).startswith(str(out_resolved)):
                continue
            dst.parent.mkdir(parents=True, exist_ok=True)
            src = tf.extractfile(member)
            if src is not None:
                dst.write_bytes(src.read())
                if dst.suffix == ".png":
                    count += 1
    return count


def main() -> None:
    parser = argparse.ArgumentParser(description="Run SPACE tests remotely on Google Colab GPU")
    parser.add_argument("--url", help="Colab trycloudflare URL")
    parser.add_argument("--token", help="Colab Bearer token")
    parser.add_argument("--no-pull", action="store_true", help="Skip git pull on Colab")
    parser.add_argument("--no-build", action="store_true", help="Skip cargo build on Colab")
    parser.add_argument("--health", action="store_true", help="Only check Colab worker health")
    parser.add_argument("--out-dir", default="colab_artifacts", help="Local download directory")
    parser.add_argument(
        "bench_args",
        nargs=argparse.REMAINDER,
        help="Arguments forwarded to perf_bench (use `-- ...`)",
    )
    args, unknown = parser.parse_known_args()

    url, token = load_config(args.url, args.token)

    if args.health:
        info = json.loads(http_get(f"{url}/health", token).decode("utf-8"))
        print(json.dumps(info, indent=2))
        return

    forwarded = [a for a in (unknown + args.bench_args) if a != "--"]
    if not forwarded:
        forwarded = [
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

    print(f"Running on Colab ({url}): perf_bench {' '.join(forwarded)}")
    try:
        res = http_post_json(
            f"{url}/run",
            token,
            {
                "pull": not args.no_pull,
                "build": not args.no_build,
                "args": forwarded,
            },
        )
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise SystemExit(f"HTTP {exc.code} from Colab worker: {body}")

    if res.get("stdout"):
        print(res["stdout"])
    if res.get("stderr"):
        print(res["stderr"], file=sys.stderr)

    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    report = res.get("report")
    if isinstance(report, dict):
        (out_dir / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        downloaded = 0
        used_bundle = False
        try:
            downloaded = download_artifacts_bundle(url, token, out_dir)
            used_bundle = True
        except urllib.error.HTTPError as exc:
            if exc.code != 404:
                print(f"Warning: bundle download failed ({exc}), falling back to individual files", file=sys.stderr)
        except Exception as exc:
            print(f"Warning: bundle download failed ({exc}), falling back to individual files", file=sys.stderr)

        if not used_bundle:
            rels: list[str] = []
            for sc in report.get("scenarios", []):
                for block_key in ("visual", "debug"):
                    block = sc.get(block_key)
                    if not isinstance(block, dict):
                        continue
                    for img_key in (
                        "contact_sheet",
                        "diff_heatmap",
                        "debug_matrix",
                        "debug_diff_heatmap",
                    ):
                        rel = block.get(img_key)
                        if rel:
                            rels.append(rel)

            def _fetch(rel_path: str) -> bool:
                try:
                    download_artifact(url, token, rel_path, out_dir)
                    return True
                except Exception as exc:
                    print(f"Warning: failed downloading {rel_path}: {exc}", file=sys.stderr)
                    return False

            with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
                downloaded = sum(1 for ok in pool.map(_fetch, rels) if ok)
        print(f"Saved report.json + {downloaded} PNG artifact(s) -> {out_dir}/")

    sys.exit(int(res.get("exit_code", 1)))


if __name__ == "__main__":
    main()
