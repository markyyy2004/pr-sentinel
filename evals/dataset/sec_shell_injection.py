"""User data exports (GDPR article 20)."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

EXPORT_ROOT = Path(os.environ.get("EXPORT_ROOT", "/var/lib/app/exports"))


def export_dir(user_id: int) -> Path:
    return EXPORT_ROOT / str(user_id)


def build_archive(user_id: int, archive_name: str) -> Path:
    """Tar the user's export directory into ``archive_name`` (from the request body)."""
    target = export_dir(user_id) / f"{archive_name}.tar.gz"
    subprocess.run(f"tar -czf {target} -C {export_dir(user_id)} .", shell=True, check=True)
    return target


def read_export_file(user_id: int, filename: str) -> bytes:
    """Serve one file of an export; ``filename`` comes from the download URL."""
    path = os.path.join(export_dir(user_id), filename)
    with open(path, "rb") as fh:
        return fh.read()
