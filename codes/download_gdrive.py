#!/usr/bin/env python3
"""
Efficient recursive Google Drive folder downloader for headless SSH servers.

Features:
  - Service-account auth (fully headless) or OAuth console flow (no browser GUI)
  - Recursive download of all subfolders/files, preserving structure
  - Parallel downloads with retries + exponential backoff
  - Resume: skips files that already exist with matching size
  - Shared Drives / "Shared with me" support
  - Optional export of Google Docs/Sheets/Slides to Office/PDF formats

Setup (once):
  1. Google Cloud Console → create a project → enable "Google Drive API"
  2a. Service account (recommended on servers):
        Create SA → download JSON key → share the Drive folder with the SA email
        (Viewer is enough). Put the JSON on the server (scp).
  2b. OAuth desktop client (personal Drive, no SA):
        Create OAuth "Desktop" credentials → download client_secret.json
        First run prints a URL; open it on any machine with a browser, paste the code.

Examples:
  python download_gdrive.py \\
      --folder-id 1ABC...xyz \\
      --out /data/datasets/wipthand \\
      --service-account /secure/sa.json \\
      --workers 8

  python download_gdrive.py \\
      --folder-id 1ABC...xyz \\
      --out ./data \\
      --credentials client_secret.json \\
      --workers 4
"""

from __future__ import annotations

import argparse
import io
import os
import random
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from google.auth.transport.requests import Request
from google.oauth2 import service_account
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from googleapiclient.discovery import build
from googleapiclient.errors import HttpError
from googleapiclient.http import MediaIoBaseDownload

SCOPES = ["https://www.googleapis.com/auth/drive.readonly"]
FOLDER_MIME = "application/vnd.google-apps.folder"
GOOGLE_APPS_PREFIX = "application/vnd.google-apps."

# Native Google formats → export MIME / extension
EXPORT_MAP = {
    "application/vnd.google-apps.document": (
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        ".docx",
    ),
    "application/vnd.google-apps.spreadsheet": (
        "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        ".xlsx",
    ),
    "application/vnd.google-apps.presentation": (
        "application/vnd.openxmlformats-officedocument.presentationml.presentation",
        ".pptx",
    ),
    "application/vnd.google-apps.drawing": ("image/png", ".png"),
}

print_lock = threading.Lock()
stats_lock = threading.Lock()
stats = {"downloaded": 0, "skipped": 0, "failed": 0, "bytes": 0}


def log(msg: str) -> None:
    with print_lock:
        print(msg, flush=True)


def parse_folder_id(value: str) -> str:
    """Accept a raw folder ID or a Drive URL."""
    value = value.strip()
    if "/folders/" in value:
        value = value.split("/folders/", 1)[1]
    if "?" in value:
        value = value.split("?", 1)[0]
    if "#/" in value:
        value = value.split("#/", 1)[-1]
    return value.strip("/")


def get_credentials(args: argparse.Namespace) -> Any:
    if args.service_account:
        path = Path(args.service_account).expanduser()
        if not path.is_file():
            sys.exit(f"Service account file not found: {path}")
        return service_account.Credentials.from_service_account_file(
            str(path), scopes=SCOPES
        )

    if not args.credentials:
        sys.exit(
            "Provide --service-account PATH or --credentials client_secret.json"
        )

    token_path = Path(args.token).expanduser()
    creds = None
    if token_path.is_file():
        creds = Credentials.from_authorized_user_file(str(token_path), SCOPES)

    if not creds or not creds.valid:
        if creds and creds.expired and creds.refresh_token:
            creds.refresh(Request())
        else:
            flow = InstalledAppFlow.from_client_secrets_file(
                str(Path(args.credentials).expanduser()), SCOPES
            )
            # Desktop OAuth needs a localhost redirect. On SSH either:
            #   A) Run this once on a laptop, then scp token.json to the server, or
            #   B) SSH tunnel:  ssh -L 8765:127.0.0.1:8765 user@server
            #      then open the printed URL in your local browser.
            print(
                "\nStarting local OAuth listener on 127.0.0.1:8765\n"
                "If you are on SSH, open a tunnel first:\n"
                "  ssh -L 8765:127.0.0.1:8765 <user>@<server>\n"
                "Then open the URL below in your local browser.\n"
                "(Prefer: auth once on a laptop and scp token.json instead.)\n"
            )
            creds = flow.run_local_server(
                host="127.0.0.1",
                port=8765,
                open_browser=False,
                access_type="offline",
                prompt="consent",
            )
        token_path.parent.mkdir(parents=True, exist_ok=True)
        token_path.write_text(creds.to_json())
        log(f"Saved OAuth token → {token_path}")

    return creds


def build_service(creds: Any):
    # cache_discovery=False avoids writing to ~/.cache which may be restricted
    return build("drive", "v3", credentials=creds, cache_discovery=False)


def list_children(service, folder_id: str) -> list[dict]:
    """List all direct children of a folder (handles pagination + Shared Drives)."""
    items: list[dict] = []
    page_token = None
    while True:
        resp = (
            service.files()
            .list(
                q=f"'{folder_id}' in parents and trashed=false",
                spaces="drive",
                fields="nextPageToken, files(id, name, mimeType, size, md5Checksum)",
                pageSize=1000,
                pageToken=page_token,
                supportsAllDrives=True,
                includeItemsFromAllDrives=True,
            )
            .execute()
        )
        items.extend(resp.get("files", []))
        page_token = resp.get("nextPageToken")
        if not page_token:
            break
    return items


def walk_tree(
    service, folder_id: str, local_dir: Path, export_google: bool
) -> tuple[list[tuple[dict, Path]], list[tuple[str, Path]]]:
    """
    BFS over Drive tree.
    Returns (file_jobs, folder_dirs) where file_jobs are (meta, dest_path).
    """
    file_jobs: list[tuple[dict, Path]] = []
    queue: list[tuple[str, Path]] = [(folder_id, local_dir)]

    while queue:
        fid, dest = queue.pop(0)
        dest.mkdir(parents=True, exist_ok=True)
        children = list_children(service, fid)
        log(f"  listed {len(children):4d} items in {dest}")

        for item in children:
            name = item["name"].replace("/", "_")
            mime = item["mimeType"]
            path = dest / name

            if mime == FOLDER_MIME:
                queue.append((item["id"], path))
                continue

            if mime.startswith(GOOGLE_APPS_PREFIX):
                if not export_google or mime not in EXPORT_MAP:
                    log(f"  skip Google-native (no binary): {path}")
                    continue
                _, ext = EXPORT_MAP[mime]
                if not path.name.endswith(ext):
                    path = path.with_name(path.name + ext)
                item = {**item, "_export": True}
            file_jobs.append((item, path))

    return file_jobs, []


def should_skip(meta: dict, dest: Path) -> bool:
    if not dest.is_file():
        return False
    remote_size = meta.get("size")
    if remote_size is None:
        # Google-native exports have no size; re-download unless --keep-existing
        return False
    return dest.stat().st_size == int(remote_size)


def download_one(
    creds: Any,
    meta: dict,
    dest: Path,
    chunk_mb: int,
    max_retries: int,
    keep_existing_exports: bool,
) -> str:
    """Download a single file. Returns status: downloaded|skipped|failed."""
    if meta.get("_export") and keep_existing_exports and dest.is_file() and dest.stat().st_size > 0:
        with stats_lock:
            stats["skipped"] += 1
        return "skipped"

    if not meta.get("_export") and should_skip(meta, dest):
        with stats_lock:
            stats["skipped"] += 1
        return "skipped"

    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".partial")
    service = build_service(creds)  # thread-local client

    for attempt in range(1, max_retries + 1):
        try:
            if meta.get("_export"):
                export_mime, _ = EXPORT_MAP[meta["mimeType"]]
                request = service.files().export_media(
                    fileId=meta["id"], mimeType=export_mime
                )
            else:
                request = service.files().get_media(
                    fileId=meta["id"], supportsAllDrives=True
                )

            with io.FileIO(tmp, "wb") as fh:
                downloader = MediaIoBaseDownload(
                    fh, request, chunksize=chunk_mb * 1024 * 1024
                )
                done = False
                while not done:
                    status, done = downloader.next_chunk()
                    if status:
                        pct = int(status.progress() * 100)
                        if pct in (25, 50, 75, 100) or done:
                            log(f"  [{pct:3d}%] {dest.name}")

            tmp.replace(dest)
            size = dest.stat().st_size
            with stats_lock:
                stats["downloaded"] += 1
                stats["bytes"] += size
            log(f"  OK  {dest} ({_fmt_bytes(size)})")
            return "downloaded"

        except HttpError as e:
            status = getattr(e.resp, "status", None)
            retryable = status in (403, 429, 500, 502, 503, 504)
            if tmp.exists():
                tmp.unlink(missing_ok=True)
            if retryable and attempt < max_retries:
                sleep = min(60, (2**attempt) + random.random())
                log(f"  retry {attempt}/{max_retries} {dest.name}: HTTP {status}, wait {sleep:.1f}s")
                time.sleep(sleep)
                continue
            log(f"  FAIL {dest}: {e}")
            with stats_lock:
                stats["failed"] += 1
            return "failed"
        except Exception as e:  # noqa: BLE001
            if tmp.exists():
                tmp.unlink(missing_ok=True)
            if attempt < max_retries:
                sleep = min(60, (2**attempt) + random.random())
                log(f"  retry {attempt}/{max_retries} {dest.name}: {e}, wait {sleep:.1f}s")
                time.sleep(sleep)
                continue
            log(f"  FAIL {dest}: {e}")
            with stats_lock:
                stats["failed"] += 1
            return "failed"

    return "failed"


def _fmt_bytes(n: int) -> str:
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if n < 1024:
            return f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} PB"


def main() -> None:
    p = argparse.ArgumentParser(
        description="Recursively download a Google Drive folder (SSH/headless)."
    )
    p.add_argument(
        "--folder-id",
        required=True,
        help="Drive folder ID or full folder URL",
    )
    p.add_argument(
        "--out",
        required=True,
        type=Path,
        help="Local destination directory",
    )
    auth = p.add_mutually_exclusive_group(required=True)
    auth.add_argument(
        "--service-account",
        help="Path to service-account JSON key (recommended on servers)",
    )
    auth.add_argument(
        "--credentials",
        help="OAuth client_secret.json (uses console auth code flow)",
    )
    p.add_argument(
        "--token",
        default="token.json",
        help="Where to cache OAuth token (default: ./token.json)",
    )
    p.add_argument(
        "--workers",
        type=int,
        default=8,
        help="Parallel download threads (default: 8; try 4–16)",
    )
    p.add_argument(
        "--chunk-mb",
        type=int,
        default=8,
        help="Download chunk size in MiB (default: 8)",
    )
    p.add_argument(
        "--retries",
        type=int,
        default=5,
        help="Max retries per file on transient errors (default: 5)",
    )
    p.add_argument(
        "--export-google",
        action="store_true",
        help="Export Docs/Sheets/Slides to docx/xlsx/pptx (default: skip)",
    )
    p.add_argument(
        "--keep-existing-exports",
        action="store_true",
        help="Skip Google-native exports if local file already exists",
    )
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="List files that would be downloaded, then exit",
    )
    args = p.parse_args()

    folder_id = parse_folder_id(args.folder_id)
    out: Path = args.out.expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)

    log("Authenticating…")
    creds = get_credentials(args)
    service = build_service(creds)

    # Resolve root folder name for a nice top-level directory
    try:
        root = (
            service.files()
            .get(
                fileId=folder_id,
                fields="id, name, mimeType",
                supportsAllDrives=True,
            )
            .execute()
        )
    except HttpError as e:
        sys.exit(
            f"Cannot access folder {folder_id}: {e}\n"
            "If using a service account, share the folder with the SA email."
        )

    if root["mimeType"] != FOLDER_MIME:
        sys.exit(f"Not a folder: {root.get('name')} ({root.get('mimeType')})")

    root_dir = out / root["name"].replace("/", "_")
    log(f"Root: {root['name']} → {root_dir}")
    log("Indexing Drive tree (this can take a while for huge datasets)…")

    t0 = time.time()
    file_jobs, _ = walk_tree(service, folder_id, root_dir, args.export_google)
    log(f"Found {len(file_jobs)} files in {time.time() - t0:.1f}s")

    if args.dry_run:
        for meta, dest in file_jobs:
            size = meta.get("size", "?")
            print(f"{size:>12}  {dest}")
        return

    if not file_jobs:
        log("Nothing to download.")
        return

    log(f"Downloading with {args.workers} workers…")
    t1 = time.time()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [
            pool.submit(
                download_one,
                creds,
                meta,
                dest,
                args.chunk_mb,
                args.retries,
                args.keep_existing_exports,
            )
            for meta, dest in file_jobs
        ]
        for _ in as_completed(futures):
            pass

    elapsed = time.time() - t1
    log(
        f"\nDone in {elapsed:.1f}s | "
        f"downloaded={stats['downloaded']} "
        f"skipped={stats['skipped']} "
        f"failed={stats['failed']} | "
        f"{_fmt_bytes(stats['bytes'])}"
    )
    if stats["failed"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
