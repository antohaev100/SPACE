#!/usr/bin/env python3
"""
Google Drive tunnel (+ optional Cloudflare Quick Tunnel HTTP) worker for Google Colab GPU execution.
Uses only Python stdlib — zero pip dependencies required.

Usage on Colab:
    python3 /content/SPACE/tools/colab_drive_worker.py
"""

import hmac
import http.server
import io
import json
import os
import pathlib
import re
import secrets
import shutil
import socketserver
import subprocess
import sys
import tarfile
import threading
import time

REPO_DIR = pathlib.Path(os.environ.get("SPACE_REPO_DIR", "/content/SPACE")).resolve()
ARTIFACTS_DIR = REPO_DIR / "run_artifacts"
DRIVE_TUNNEL_DIR = pathlib.Path(
    os.environ.get("SPACE_DRIVE_TUNNEL_DIR", "/content/drive/MyDrive/colab_tunnel")
)
PORT = int(os.environ.get("COLAB_WORKER_PORT", "8765"))
TOKEN = os.environ.get("COLAB_TOKEN") or secrets.token_urlsafe(24)

RUN_LOCK = threading.Lock()


def build_artifacts_tar_gz() -> bytes | None:
    if not ARTIFACTS_DIR.is_dir():
        return None
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz", compresslevel=1) as tf:
        for item in sorted(ARTIFACTS_DIR.rglob("*")):
            if item.is_file() and item.suffix in (".png", ".json"):
                tf.add(item, arcname=item.relative_to(ARTIFACTS_DIR).as_posix())
    return buf.getvalue()


def write_drive_tunnel_bundle() -> str | None:
    if not DRIVE_TUNNEL_DIR.is_dir():
        return None
    data = build_artifacts_tar_gz()
    if data is None:
        return None
    now = time.time()
    # Best-effort cleanup of stale bundles older than 10 minutes
    for stale in DRIVE_TUNNEL_DIR.glob("artifacts_*.tar.gz"):
        try:
            if now - stale.stat().st_mtime > 600:
                stale.unlink()
        except Exception:
            pass
    name = f"artifacts_{int(now * 1000)}.tar.gz"
    tmp_path = DRIVE_TUNNEL_DIR / f".{name}.tmp"
    final_path = DRIVE_TUNNEL_DIR / name
    tmp_path.write_bytes(data)
    os.replace(tmp_path, final_path)
    return name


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


class WorkerHandler(http.server.BaseHTTPRequestHandler):
    server_version = "SpaceColabDriveWorker/1.0"

    def log_message(self, fmt: str, *args) -> None:
        sys.stderr.write(f"[drive-worker] {fmt % args}\n")

    def _authorized(self) -> bool:
        auth = self.headers.get("Authorization", "")
        expected = f"Bearer {TOKEN}"
        return hmac.compare_digest(auth.encode("utf-8"), expected.encode("utf-8"))

    def _send_json(self, status: int, payload: dict) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        if not self._authorized():
            self._send_json(401, {"error": "Unauthorized"})
            return

        if self.path == "/health":
            env = colab_gpu_env()
            _, sha, _ = run_cmd(["git", "rev-parse", "--short", "HEAD"], env, timeout_sec=10)
            _, gpu, _ = run_cmd(
                ["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
                env,
                timeout_sec=10,
            )
            self._send_json(
                200,
                {
                    "ready": True,
                    "commit": sha.strip(),
                    "gpu": gpu.strip(),
                    "repo": str(REPO_DIR),
                    "drive_tunnel_ready": DRIVE_TUNNEL_DIR.is_dir(),
                    "drive_tunnel_dir": str(DRIVE_TUNNEL_DIR),
                },
            )
            return

        if self.path == "/artifacts.tar.gz":
            data = build_artifacts_tar_gz()
            if data is None:
                self._send_json(404, {"error": "No artifacts directory"})
                return
            self.send_response(200)
            self.send_header("Content-Type", "application/gzip")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return

        if self.path.startswith("/artifact/"):
            rel = self.path[len("/artifact/") :].split("?", 1)[0].lstrip("/")
            target = (ARTIFACTS_DIR / rel).resolve()
            if not str(target).startswith(str(ARTIFACTS_DIR)) or not target.is_file():
                self._send_json(404, {"error": f"Artifact not found: {rel}"})
                return
            data = target.read_bytes()
            ctype = "image/png" if target.suffix == ".png" else "application/octet-stream"
            if target.suffix == ".json":
                ctype = "application/json"
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return

        self._send_json(404, {"error": "Unknown endpoint"})

    def do_POST(self) -> None:
        if not self._authorized():
            self._send_json(401, {"error": "Unauthorized"})
            return

        if self.path != "/run":
            self._send_json(404, {"error": "Unknown endpoint"})
            return

        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length) if length > 0 else b"{}"
        try:
            req = json.loads(raw.decode("utf-8"))
        except Exception as exc:
            self._send_json(400, {"error": f"Invalid JSON: {exc}"})
            return

        do_pull = bool(req.get("pull", True))
        do_build = bool(req.get("build", True))
        bench_args = [str(a) for a in req.get("args", ["--scenarios", "all", "--mode", "full"])]

        res = execute_run(do_pull, do_build, bench_args)
        self._send_json(200, res)


def execute_run(do_pull: bool, do_build: bool, bench_args: list[str]) -> dict:
    with RUN_LOCK:
        env = colab_gpu_env()

        if do_pull:
            rc, out, err = run_cmd(["git", "pull", "--ff-only"], env, timeout_sec=60)
            if rc != 0:
                return {
                    "exit_code": rc,
                    "stage": "git_pull",
                    "stdout": out,
                    "stderr": err,
                }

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
                    "stdout": out,
                    "stderr": err,
                }

        bin_path = REPO_DIR / "target" / "bench-native" / "perf_bench"
        rc, out, err = run_cmd([str(bin_path), *bench_args], env, timeout_sec=600)

        # Optional Python optical-flow & perceptual anomaly pass (OpenCV DIS/Farneback or GPU RAFT + LPIPS)
        if "--anomaly-seq" in bench_args and ARTIFACTS_DIR.is_dir():
            analyzer = REPO_DIR / "tools" / "anomaly_analyzer.py"
            if analyzer.is_file():
                try:
                    a_cmd = [sys.executable, str(analyzer), str(ARTIFACTS_DIR), "--flow", "dis", "--colormap", "inferno"]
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
                report_json = json.loads(report_file.read_text())
            except Exception:
                report_json = None

        drive_artifact = None
        try:
            drive_artifact = write_drive_tunnel_bundle()
        except Exception as exc:
            err = f"{err}\nWarning: failed writing Drive tunnel bundle: {exc}".lstrip()

        return {
            "exit_code": rc,
            "stage": "perf_bench",
            "stdout": out,
            "stderr": err,
            "report": report_json,
            "drive_artifact": drive_artifact,
        }


def drive_job_loop() -> None:
    if not DRIVE_TUNNEL_DIR.is_dir():
        return
    print(f"Google Drive job poller active: {DRIVE_TUNNEL_DIR}", flush=True)
    while True:
        try:
            for job_path in sorted(DRIVE_TUNNEL_DIR.glob("job_*.json")):
                try:
                    req = json.loads(job_path.read_text(encoding="utf-8"))
                except Exception:
                    continue
                job_id = str(req.get("id") or job_path.stem.removeprefix("job_"))
                try:
                    job_path.unlink()
                except Exception:
                    pass

                print(f"[drive-job] Received job {job_id} (op={req.get('op', 'run')})", flush=True)
                if req.get("op") == "health":
                    env = colab_gpu_env()
                    _, sha, _ = run_cmd(["git", "rev-parse", "--short", "HEAD"], env, timeout_sec=10)
                    _, gpu, _ = run_cmd(
                        ["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
                        env,
                        timeout_sec=10,
                    )
                    res = {
                        "ready": True,
                        "commit": sha.strip(),
                        "gpu": gpu.strip(),
                        "repo": str(REPO_DIR),
                        "drive_tunnel_ready": True,
                        "drive_tunnel_dir": str(DRIVE_TUNNEL_DIR),
                        "transport": "gdrive",
                    }
                else:
                    res = execute_run(
                        bool(req.get("pull", True)),
                        bool(req.get("build", True)),
                        [str(a) for a in req.get("args", ["--scenarios", "all", "--mode", "full"])],
                    )

                res_name = f"result_{job_id}.json"
                tmp_path = DRIVE_TUNNEL_DIR / f".{res_name}.tmp"
                final_path = DRIVE_TUNNEL_DIR / res_name
                tmp_path.write_text(json.dumps(res), encoding="utf-8")
                os.replace(tmp_path, final_path)
                print(f"[drive-job] Completed job {job_id} -> {res_name}", flush=True)
        except Exception as exc:
            print(f"[drive-job] Error: {exc}", flush=True)
        time.sleep(1.0)


class ThreadingHTTPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True


def start_cloudflared_tunnel(port: int) -> subprocess.Popen | None:
    if not shutil.which("cloudflared"):
        print("WARNING: cloudflared not found; listening only on localhost.", flush=True)
        return None

    proc = subprocess.Popen(
        ["cloudflared", "tunnel", "--url", f"http://127.0.0.1:{port}", "--no-autoupdate"],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )

    def _watch() -> None:
        assert proc.stdout is not None
        url_re = re.compile(r"https://[a-zA-Z0-9-]+\.trycloudflare\.com")
        for line in proc.stdout:
            m = url_re.search(line)
            if m:
                url = m.group(0)
                print("\n" + "=" * 68, flush=True)
                print("COLAB REMOTE RUNNER READY (DRIVE + HTTP)", flush=True)
                print(f"URL   : {url}", flush=True)
                print(f"TOKEN : {TOKEN}", flush=True)
                print("Save locally in .colab.env.json:", flush=True)
                print(json.dumps({"url": url, "token": TOKEN}, indent=2), flush=True)
                print("=" * 68 + "\n", flush=True)

    t = threading.Thread(target=_watch, daemon=True)
    t.start()
    return proc


def main() -> None:
    server = ThreadingHTTPServer(("127.0.0.1", PORT), WorkerHandler)
    tunnel = None
    if os.environ.get("COLAB_DISABLE_CLOUDFLARE") != "1":
        tunnel = start_cloudflared_tunnel(PORT)
    if DRIVE_TUNNEL_DIR.is_dir():
        t_drive = threading.Thread(target=drive_job_loop, daemon=True)
        t_drive.start()
    print(f"Listening on http://127.0.0.1:{PORT} (repo: {REPO_DIR})", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down Colab Drive worker...")
    finally:
        server.shutdown()
        if tunnel is not None:
            tunnel.terminate()


if __name__ == "__main__":
    main()
