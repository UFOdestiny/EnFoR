"""Filesystem locations, read from the environment or the repository-level ``.env`` file.

Variables already set in the environment take precedence over ``.env``. Relative paths are resolved against the
repository root.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import List

REPO_ROOT = Path(__file__).resolve().parent.parent


def load_dotenv(path: Path = REPO_ROOT / ".env") -> None:
    """Export ``KEY=VALUE`` lines of ``path`` that are not already set."""
    if not path.is_file():
        return
    for line in path.read_text().splitlines():
        line = line.split(" #", 1)[0].strip()
        if line and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip().strip("\"'"))


def _absolute(path: Path) -> Path:
    path = Path(path).expanduser()
    return path if path.is_absolute() else REPO_ROOT / path


def env_path(name: str, default: Path) -> Path:
    return _absolute(Path(os.environ.get(name) or default))


def env_paths(name: str, default: Path) -> List[Path]:
    """A list of folders separated by ``os.pathsep`` (``:`` on Linux)."""
    value = os.environ.get(name)
    return [_absolute(Path(v)) for v in value.split(os.pathsep) if v] if value else [_absolute(default)]


load_dotenv()

MODEL_DIRS = env_paths("ENFOR_MODELS", REPO_ROOT / "resource" / "models")  # searched in order
DATASETS_DIR = env_path("ENFOR_DATASETS", REPO_ROOT / "resource" / "datasets")
OUTPUT_DIR = env_path("ENFOR_OUTPUT", REPO_ROOT / "outputs")
DATA_DIR = REPO_ROOT / "data"  # evaluation sets derived for the paper (shipped with the code)
