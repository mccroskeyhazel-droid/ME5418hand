from __future__ import annotations

import io
import os
import tomllib


def load(fp_or_path: str | os.PathLike | io.BufferedIOBase):
    """Minimal TOML loader compatible with isaaclab_tasks expectations."""
    if isinstance(fp_or_path, (str, os.PathLike)):
        with open(fp_or_path, "rb") as buffer:
            return tomllib.load(buffer)
    return tomllib.load(fp_or_path)


def loads(data: str | bytes):
    """Parse TOML content from a string."""
    if isinstance(data, str):
        data = data.encode("utf-8")
    return tomllib.loads(data)
