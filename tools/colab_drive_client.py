#!/usr/bin/env python3
"""
Local CLI client that triggers remote GPU benchmarks/tests on Google Colab via Google Drive
(colab_tunnel) or optional Cloudflare HTTP tunnel, and downloads report.json + PNG contact sheets
& debug matrices into ./colab_artifacts/.

Config lookup order (HTTP fallback):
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
import time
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


def extract_tar_gz_bytes(raw: bytes, out_dir: pathlib.Path) -> int:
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


def download_artifacts_bundle(base_url: str, token: str, out_dir: pathlib.Path) -> int:
    raw = http_get(f"{base_url}/artifacts.tar.gz", token, timeout=120)
    return extract_tar_gz_bytes(raw, out_dir)


def _build_drive_service(creds_path: pathlib.Path, token_path: pathlib.Path):
    from google.auth.transport.requests import Request
    from google.oauth2 import service_account
    from google.oauth2.credentials import Credentials
    from google_auth_oauthlib.flow import InstalledAppFlow
    from googleapiclient.discovery import build

    scopes = ["https://www.googleapis.com/auth/drive"]
    creds_data = json.loads(creds_path.read_text(encoding="utf-8"))

    if creds_data.get("type") == "service_account":
        creds = service_account.Credentials.from_service_account_file(
            str(creds_path), scopes=scopes
        )
    else:
        creds = None
        if token_path.is_file():
            creds = Credentials.from_authorized_user_file(str(token_path), scopes)
        if not creds or not creds.valid:
            if creds and creds.expired and creds.refresh_token:
                creds.refresh(Request())
            else:
                flow = InstalledAppFlow.from_client_secrets_file(str(creds_path), scopes)
                creds = flow.run_local_server(port=0)
            token_path.write_text(creds.to_json(), encoding="utf-8")

    return build("drive", "v3", credentials=creds, cache_discovery=False)


def download_and_delete_from_drive(
    filename: str,
    folder_name: str,
    creds_path: pathlib.Path,
    token_path: pathlib.Path,
    out_dir: pathlib.Path,
    timeout_sec: float = 45.0,
) -> int:
    from googleapiclient.http import MediaIoBaseDownload

    service = _build_drive_service(creds_path, token_path)
    folder_q = (
        f"mimeType='application/vnd.google-apps.folder' "
        f"and name='{folder_name}' and trashed=false"
    )
    folders = (
        service.files()
        .list(q=folder_q, fields="files(id,name)", pageSize=5, supportsAllDrives=True, includeItemsFromAllDrives=True)
        .execute()
        .get("files", [])
    )
    if not folders:
        raise FileNotFoundError(
            f"Google Drive folder '{folder_name}' not found (if using a service account, share it as Editor)."
        )
    folder_id = folders[0]["id"]

    file_q = f"name='{filename}' and '{folder_id}' in parents and trashed=false"
    deadline = time.time() + timeout_sec
    file_info = None
    while time.time() < deadline:
        files = (
            service.files()
            .list(q=file_q, fields="files(id,name,size)", pageSize=5, supportsAllDrives=True, includeItemsFromAllDrives=True)
            .execute()
            .get("files", [])
        )
        if files:
            file_info = files[0]
            break
        time.sleep(1.0)

    if not file_info:
        raise TimeoutError(
            f"Timed out waiting for '{filename}' to appear in Google Drive folder '{folder_name}'."
        )

    file_id = file_info["id"]
    buf = io.BytesIO()
    req = service.files().get_media(fileId=file_id, supportsAllDrives=True)
    downloader = MediaIoBaseDownload(buf, req, chunksize=8 * 1024 * 1024)
    done = False
    while not done:
        _, done = downloader.next_chunk()

    raw = buf.getvalue()
    count = extract_tar_gz_bytes(raw, out_dir)

    # Permanently delete from Drive (skips Trash) so the folder acts like a tunnel.
    try:
        service.files().delete(fileId=file_id, supportsAllDrives=True).execute()
    except Exception as exc:
        print(f"Warning: downloaded {filename} but failed deleting from Drive: {exc}", file=sys.stderr)

    return count


def _find_drive_folder(service, folder_name: str) -> str:
    folder_q = (
        f"mimeType='application/vnd.google-apps.folder' "
        f"and name='{folder_name}' and trashed=false"
    )
    folders = (
        service.files()
        .list(
            q=folder_q,
            fields="files(id,name)",
            pageSize=5,
            supportsAllDrives=True,
            includeItemsFromAllDrives=True,
        )
        .execute()
        .get("files", [])
    )
    if not folders:
        raise FileNotFoundError(
            f"Google Drive folder '{folder_name}' not found (if using a service account, share it as Editor)."
        )
    return folders[0]["id"]


def drive_run_job(
    payload: dict,
    folder_name: str,
    creds_path: pathlib.Path,
    token_path: pathlib.Path,
    timeout_sec: float = 900.0,
) -> dict:
    from googleapiclient.http import MediaInMemoryUpload, MediaIoBaseDownload

    service = _build_drive_service(creds_path, token_path)
    folder_id = _find_drive_folder(service, folder_name)
    job_id = str(int(time.time() * 1000))
    body = dict(payload)
    body["id"] = job_id

    job_name = f"job_{job_id}.json"
    media = MediaInMemoryUpload(json.dumps(body).encode("utf-8"), mimetype="application/json")
    service.files().create(
        body={"name": job_name, "parents": [folder_id]},
        media_body=media,
        fields="id",
        supportsAllDrives=True,
    ).execute()

    res_name = f"result_{job_id}.json"
    file_q = f"name='{res_name}' and '{folder_id}' in parents and trashed=false"
    deadline = time.time() + timeout_sec
    res_info = None
    while time.time() < deadline:
        files = (
            service.files()
            .list(
                q=file_q,
                fields="files(id,name)",
                pageSize=5,
                supportsAllDrives=True,
                includeItemsFromAllDrives=True,
            )
            .execute()
            .get("files", [])
        )
        if files:
            res_info = files[0]
            break
        time.sleep(1.0)

    if not res_info:
        raise TimeoutError(
            f"Timed out waiting for '{res_name}' in Google Drive folder '{folder_name}'."
        )

    res_id = res_info["id"]
    buf = io.BytesIO()
    req = service.files().get_media(fileId=res_id, supportsAllDrives=True)
    downloader = MediaIoBaseDownload(buf, req, chunksize=4 * 1024 * 1024)
    done = False
    while not done:
        _, done = downloader.next_chunk()

    try:
        service.files().delete(fileId=res_id, supportsAllDrives=True).execute()
    except Exception as exc:
        print(f"Warning: downloaded {res_name} but failed deleting from Drive: {exc}", file=sys.stderr)

    return json.loads(buf.getvalue().decode("utf-8"))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run SPACE tests remotely on Google Colab GPU via Google Drive tunnel"
    )
    parser.add_argument("--url", help="Colab trycloudflare URL (optional HTTP fallback)")
    parser.add_argument("--token", help="Colab Bearer token (optional HTTP fallback)")
    parser.add_argument("--no-pull", action="store_true", help="Skip git pull on Colab")
    parser.add_argument("--no-build", action="store_true", help="Skip cargo build on Colab")
    parser.add_argument("--health", action="store_true", help="Only check Colab worker health")
    parser.add_argument("--out-dir", default="colab_artifacts", help="Local download directory")
    parser.add_argument(
        "--drive-folder",
        default=os.environ.get("SPACE_DRIVE_FOLDER", "colab_tunnel"),
        help="Google Drive folder name used for fast artifact transfer",
    )
    parser.add_argument(
        "--drive-creds",
        default=os.environ.get("SPACE_DRIVE_CREDS", ".gdrive_credentials.json"),
        help="Path to Google Drive API credentials JSON (OAuth client or Service Account)",
    )
    parser.add_argument(
        "--drive-token",
        default=os.environ.get("SPACE_DRIVE_TOKEN", ".gdrive_token.json"),
        help="Path to cached OAuth token JSON",
    )
    parser.add_argument(
        "--transport",
        choices=("auto", "drive", "http"),
        default="auto",
        help="Control transport: auto (try HTTP then Drive), drive (100%% Google Drive), or http",
    )
    parser.add_argument(
        "bench_args",
        nargs=argparse.REMAINDER,
        help="Arguments forwarded to perf_bench (use `-- ...`)",
    )
    args, unknown = parser.parse_known_args()

    creds_path = pathlib.Path(args.drive_creds)
    token_path = pathlib.Path(args.drive_token)

    use_drive_control = args.transport == "drive"
    url = None
    token = None
    if args.transport != "drive":
        try:
            url, token = load_config(args.url, args.token)
        except SystemExit:
            if args.transport == "auto" and creds_path.is_file():
                use_drive_control = True
            else:
                raise

    if args.health:
        if not use_drive_control and url and token:
            try:
                info = json.loads(http_get(f"{url}/health", token, timeout=10).decode("utf-8"))
                print(json.dumps(info, indent=2))
                return
            except Exception as exc:
                if args.transport == "auto" and creds_path.is_file():
                    print(f"HTTP health unreachable ({exc}); switching to Google Drive transport", file=sys.stderr)
                    use_drive_control = True
                else:
                    raise
        info = drive_run_job({"op": "health"}, args.drive_folder, creds_path, token_path, timeout_sec=60)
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

    payload = {
        "pull": not args.no_pull,
        "build": not args.no_build,
        "args": forwarded,
    }
    res = None
    if not use_drive_control and url and token:
        print(f"Running on Colab ({url}): perf_bench {' '.join(forwarded)}")
        try:
            res = http_post_json(f"{url}/run", token, payload)
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")
            raise SystemExit(f"HTTP {exc.code} from Colab worker: {body}")
        except Exception as exc:
            if args.transport == "auto" and creds_path.is_file():
                print(f"HTTP unreachable ({exc}); switching to Google Drive transport", file=sys.stderr)
                use_drive_control = True
            else:
                raise

    if use_drive_control:
        print(f"Running on Colab via Google Drive ('{args.drive_folder}'): perf_bench {' '.join(forwarded)}")
        res = drive_run_job(payload, args.drive_folder, creds_path, token_path)
    assert res is not None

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
        transport = "none"

        drive_artifact = res.get("drive_artifact")
        creds_path = pathlib.Path(args.drive_creds)
        if drive_artifact and creds_path.is_file():
            try:
                t0 = time.time()
                downloaded = download_and_delete_from_drive(
                    drive_artifact,
                    args.drive_folder,
                    creds_path,
                    pathlib.Path(args.drive_token),
                    out_dir,
                )
                used_bundle = True
                transport = f"gdrive ({time.time() - t0:.2f}s, deleted from Drive)"
            except Exception as exc:
                print(
                    f"Warning: Google Drive download failed ({exc}), falling back to tunnel",
                    file=sys.stderr,
                )

        if not used_bundle:
            try:
                t0 = time.time()
                downloaded = download_artifacts_bundle(url, token, out_dir)
                used_bundle = True
                transport = f"tunnel tar.gz ({time.time() - t0:.2f}s)"
            except urllib.error.HTTPError as exc:
                if exc.code != 404:
                    print(
                        f"Warning: bundle download failed ({exc}), falling back to individual files",
                        file=sys.stderr,
                    )
            except Exception as exc:
                print(
                    f"Warning: bundle download failed ({exc}), falling back to individual files",
                    file=sys.stderr,
                )

        if not used_bundle:
            t0 = time.time()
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
            transport = f"tunnel per-file ({time.time() - t0:.2f}s)"
        print(f"Saved report.json + {downloaded} PNG artifact(s) -> {out_dir}/ via {transport}")

    sys.exit(int(res.get("exit_code", 1)))


if __name__ == "__main__":
    main()
