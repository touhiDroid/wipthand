#!/usr/bin/env python3
"""
Push newer local files to the WiPT server over SSH.

Direction: MacBook (local) → server. For each tracked file:
  • local newer / remote missing → upload (replace stale remote)
  • remote newer                 → warn with remote mtime + path (do not overwrite)
  • same mtime (1s tolerance)    → skip

Usage (from MacBook, passwordless SSH to beech)::

    cd /path/to/wipthand
    python sync_to_server.py              # dry-run style summary + upload
    python sync_to_server.py --dry-run    # compare only
    python sync_to_server.py --include-data   # also sync data/ (large)

Config via ``.env``: SSH_HOST, SSH_USER, SSH_IDENTITY, REMOTE_ROOT, LOCAL_ROOT.
"""
from __future__ import annotations

import argparse
import fnmatch
import os
import shlex
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "codes"))

from shared.env_loader import env, load_dotenv  # noqa: E402

# Paths relative to LOCAL_ROOT that are never synced (unless --include-data etc.).
DEFAULT_EXCLUDE_DIRS = {
    ".git",
    ".venv",
    "venv",
    "env",
    "__pycache__",
    ".idea",
    ".vscode",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    ".ipynb_checkpoints",
    "__MACOSX",
    ".keys",
    "node_modules",
    "outs",
}
DEFAULT_EXCLUDE_GLOBS = [
    "*.pyc",
    "*.pyo",
    ".DS_Store",
    "*.log",
    "*.swp",
    "*.swo",
    "*~",
]
# Large / regenerable artifacts — skip by default (code sync only).
DEFAULT_SKIP_DIR_NAMES = {
    "runs",
    "artifacts",
    "models",
    "figures",
    "tmp",
}
# Never push the reference WiPT-ML tree unless explicitly requested.
MTIME_TOLERANCE_SEC = 1.0


def _ssh_base(user: str, host: str, identity: str) -> List[str]:
    cmd = ["ssh", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=accept-new"]
    if identity:
        cmd.extend(["-i", identity])
    cmd.append(f"{user}@{host}")
    return cmd


def _scp_base(identity: str) -> List[str]:
    cmd = ["scp", "-q", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=accept-new"]
    if identity:
        cmd.extend(["-i", identity])
    return cmd


def _expand_remote(remote_root: str) -> str:
    # Keep ~ for remote shell expansion; normalize trailing slash.
    return remote_root.rstrip("/") or "~"


def _should_skip_dir(name: str, *, include_data: bool, include_runs: bool) -> bool:
    if name in DEFAULT_EXCLUDE_DIRS:
        return True
    if name == "data" and not include_data:
        return True
    if name in DEFAULT_SKIP_DIR_NAMES and not include_runs:
        return True
    return False


def _should_skip_file(name: str) -> bool:
    for pat in DEFAULT_EXCLUDE_GLOBS:
        if fnmatch.fnmatch(name, pat):
            return True
    return False


def iter_local_files(
    local_root: Path,
    *,
    include_data: bool,
    include_runs: bool,
    include_wipt_ml: bool,
) -> List[Path]:
    files: List[Path] = []
    for dirpath, dirnames, filenames in os.walk(local_root):
        # Prune in-place
        dirnames[:] = sorted(
            d for d in dirnames
            if not _should_skip_dir(d, include_data=include_data, include_runs=include_runs)
        )
        rel_dir = Path(dirpath).relative_to(local_root)
        rel_dir_s = str(rel_dir).replace(os.sep, "/")
        if not include_wipt_ml and (rel_dir_s == "codes/WiPT-ML" or rel_dir_s.startswith("codes/WiPT-ML/")):
            dirnames[:] = []
            continue
        parts = set(rel_dir.parts)
        if not include_data and "data" in parts:
            dirnames[:] = []
            continue
        if not include_runs and parts & DEFAULT_SKIP_DIR_NAMES:
            dirnames[:] = []
            continue
        for name in filenames:
            if _should_skip_file(name):
                continue
            files.append(Path(dirpath) / name)
    return files


def _ssh_python(ssh: Sequence[str], remote_root: str, script: str, stdin: bytes = b"") -> subprocess.CompletedProcess:
    """Run a Python script on the remote with ``remote_root`` as argv[1].

    Encodes the script as base64 so login banners / shell quoting cannot mangle it.
    """
    import base64
    b64 = base64.b64encode(script.encode("utf-8")).decode("ascii")
    remote_cmd = (
        "python3 -c "
        + shlex.quote(
            "import base64,sys; exec(base64.b64decode(sys.argv[1]).decode());"
        )
        + f" {shlex.quote(b64)} {shlex.quote(remote_root)}"
    )
    return subprocess.run(
        list(ssh) + [remote_cmd],
        input=stdin,
        capture_output=True,
        check=False,
    )


def remote_mtimes(
    ssh: Sequence[str],
    remote_root: str,
    rel_paths: Sequence[str],
) -> Dict[str, float]:
    """Return {rel_path: mtime_epoch} for paths that exist on the remote."""
    if not rel_paths:
        return {}
    remote_py = r"""
import os, sys
root = os.path.expanduser(sys.argv[2])
out = []
data = sys.stdin.buffer.read().split(b"\0")
for raw in data:
    if not raw:
        continue
    rel = raw.decode("utf-8", "surrogateescape")
    path = os.path.join(root, rel)
    try:
        st = os.stat(path)
        out.append(f"{rel}\t{st.st_mtime:.3f}")
    except OSError:
        pass
sys.stdout.write("\n".join(out))
"""
    # argv layout after exec: sys.argv[0]=-c, [1]=b64, [2]=remote_root — wait,
    # after exec() the argv is still the outer -c argv. Outer is:
    # python3 -c 'import base64...exec...' B64 REMOTE_ROOT
    # So inside executed script: argv[0]=-c, argv[1]=B64, argv[2]=REMOTE_ROOT
    proc = _ssh_python(
        ssh, remote_root, remote_py,
        stdin=b"\0".join(p.encode("utf-8", "surrogateescape") for p in rel_paths) + b"\0",
    )
    if proc.returncode != 0:
        err = proc.stderr.decode("utf-8", "replace").strip()
        # Strip common SSH MOTD noise for the error message
        err_lines = [ln for ln in err.splitlines() if not ln.startswith("#") and "VCU" not in ln and ln.strip()]
        raise RuntimeError(
            f"Remote mtime scan failed (exit {proc.returncode}): "
            + ("\n".join(err_lines[-8:]) or proc.stdout.decode("utf-8", "replace")[:500])
        )
    result: Dict[str, float] = {}
    for line in proc.stdout.decode("utf-8", "replace").splitlines():
        if "\t" not in line:
            continue
        rel, mt = line.split("\t", 1)
        try:
            result[rel] = float(mt)
        except ValueError:
            continue
    return result


def fmt_ts(epoch: float) -> str:
    return datetime.fromtimestamp(epoch, tz=timezone.utc).astimezone().strftime("%Y-%m-%d %H:%M:%S %Z")


def ensure_remote_dirs(ssh: Sequence[str], remote_root: str, rel_dirs: Iterable[str]) -> None:
    dirs = sorted({d for d in rel_dirs if d and d != "."})
    if not dirs:
        return
    # Expand ~ on remote, then mkdir -p
    script = r"""
import os, sys
root = os.path.expanduser(sys.argv[2])
for line in sys.stdin.buffer.read().split(b"\0"):
    if not line:
        continue
    rel = line.decode("utf-8", "surrogateescape")
    os.makedirs(os.path.join(root, rel), exist_ok=True)
"""
    proc = _ssh_python(
        ssh, remote_root, script,
        stdin=b"\0".join(d.encode() for d in dirs) + b"\0",
    )
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr.decode("utf-8", "replace")[-500:])


def upload_file(scp: Sequence[str], local: Path, user: str, host: str, remote_abs: str) -> None:
    dest = f"{user}@{host}:{remote_abs}"
    subprocess.run(list(scp) + [str(local), dest], check=True)


def _remote_utime(ssh: Sequence[str], remote_root: str, items: Sequence[Tuple[str, float]]) -> None:
    script = r"""
import os, sys
root = os.path.expanduser(sys.argv[2])
for line in sys.stdin:
    line = line.rstrip("\n")
    if not line or "\t" not in line:
        continue
    rel, mt = line.split("\t", 1)
    path = os.path.join(root, rel)
    try:
        m = float(mt)
        os.utime(path, (m, m))
    except OSError:
        pass
"""
    payload = "\n".join(f"{rel}\t{mt:.3f}" for rel, mt in items).encode()
    _ssh_python(ssh, remote_root, script, stdin=payload)


def sync(
    local_root: Path,
    remote_root: str,
    user: str,
    host: str,
    identity: str,
    *,
    dry_run: bool,
    include_data: bool,
    include_runs: bool,
    include_wipt_ml: bool,
) -> int:
    ssh = _ssh_base(user, host, identity)
    scp = _scp_base(identity)
    remote_root = _expand_remote(remote_root)

    # Connectivity check
    ping = subprocess.run(list(ssh) + ["echo", "ok"], capture_output=True, text=True)
    if ping.returncode != 0:
        print(f"SSH failed to {user}@{host}:\n{ping.stderr or ping.stdout}")
        return 2

    local_files = iter_local_files(
        local_root,
        include_data=include_data,
        include_runs=include_runs,
        include_wipt_ml=include_wipt_ml,
    )
    rels = [str(p.relative_to(local_root)).replace(os.sep, "/") for p in local_files]
    print(f"Local files considered: {len(rels)}")
    print(f"Target: {user}@{host}:{remote_root}")

    print("Scanning remote mtimes…")
    remote = remote_mtimes(ssh, remote_root, rels)

    upload: List[Tuple[Path, str, float]] = []  # local, rel, local_mtime
    warn_newer: List[Tuple[str, float, float]] = []  # rel, local_mt, remote_mt
    skip_same = 0

    for local, rel in zip(local_files, rels):
        local_mt = local.stat().st_mtime
        rmt = remote.get(rel)
        if rmt is None:
            upload.append((local, rel, local_mt))
        elif local_mt > rmt + MTIME_TOLERANCE_SEC:
            upload.append((local, rel, local_mt))
        elif rmt > local_mt + MTIME_TOLERANCE_SEC:
            warn_newer.append((rel, local_mt, rmt))
        else:
            skip_same += 1

    print(f"\nPlan: upload={len(upload)}  warn(remote_newer)={len(warn_newer)}  unchanged={skip_same}")

    if warn_newer:
        print("\n[WARN] Server has a newer copy — leaving remote untouched:")
        for rel, lmt, rmt in sorted(warn_newer):
            print(f"  {rel}")
            print(f"      local : {fmt_ts(lmt)}")
            print(f"      remote: {fmt_ts(rmt)}")

    if dry_run:
        if upload:
            print("\n[DRY-RUN] Would upload:")
            for _, rel, _ in upload[:50]:
                print(f"  {rel}")
            if len(upload) > 50:
                print(f"  … and {len(upload) - 50} more")
        return 0

    if not upload:
        print("\nNothing to upload.")
        return 0

    parent_dirs = {str(Path(rel).parent).replace("\\", "/") for _, rel, _ in upload}
    print(f"\nEnsuring {len(parent_dirs)} remote directories…")
    ensure_remote_dirs(ssh, remote_root, parent_dirs)

    print(f"Uploading {len(upload)} file(s)…")
    t0 = time.time()
    for i, (local, rel, _) in enumerate(upload, 1):
        remote_abs = f"{remote_root}/{rel}"
        upload_file(scp, local, user, host, remote_abs)
        if i % 25 == 0 or i == len(upload):
            print(f"  … {i}/{len(upload)}")
    _remote_utime(ssh, remote_root, [(rel, mt) for _, rel, mt in upload])
    print(f"Done in {time.time() - t0:.1f}s. Uploaded {len(upload)} file(s).")
    return 0


def main() -> int:
    load_dotenv(ROOT / ".env")
    parser = argparse.ArgumentParser(description="Sync newer local WiPT files to the server.")
    parser.add_argument("--dry-run", action="store_true", help="Compare only; do not upload")
    parser.add_argument("--include-data", action="store_true",
                        help="Also sync data/ (large CSI CSVs)")
    parser.add_argument("--include-runs", action="store_true",
                        help="Also sync runs/artifacts/models/figures")
    parser.add_argument("--include-wipt-ml", action="store_true",
                        help="Also sync codes/WiPT-ML (skipped by default)")
    parser.add_argument("--host", default=None)
    parser.add_argument("--user", default=None)
    parser.add_argument("--remote-root", default=None)
    parser.add_argument("--local-root", default=None)
    parser.add_argument("--identity", default=None, help="SSH private key path")
    args = parser.parse_args()

    local_root = Path(args.local_root or env("LOCAL_ROOT") or ROOT).expanduser().resolve()
    remote_root = args.remote_root or env("REMOTE_ROOT", "~/wipt")
    user = args.user or env("SSH_USER", "touhiduzzamm")
    host = args.host or env("SSH_HOST", "beech")
    identity = args.identity or env("SSH_IDENTITY", "")

    if not local_root.is_dir():
        print(f"LOCAL_ROOT not found: {local_root}")
        return 1

    return sync(
        local_root, remote_root, user, host, identity,
        dry_run=args.dry_run,
        include_data=args.include_data,
        include_runs=args.include_runs,
        include_wipt_ml=args.include_wipt_ml,
    )


if __name__ == "__main__":
    raise SystemExit(main())
