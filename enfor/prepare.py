"""Download the public benchmarks into ``ENFOR_DATASETS`` at the revisions used in the paper.

    python -m enfor.prepare                       # every benchmark
    python -m enfor.prepare RoomSpace SpaceNLI    # selected benchmarks

The task modules draw the test samples from these copies with fixed seeds (see ``enfor/tasks``). Existing folders are
left as they are.
"""

from __future__ import annotations

import argparse
import re
import shutil
import subprocess
from pathlib import Path

from enfor.env import DATASETS_DIR

GIT = {
    "FoREST": ("https://github.com/HLR/FoREST", "05d9e78cbaad4540426dfa5281188b6822e15bad"),
    "RouteSurvey": (
        "https://github.com/zhanghaotong1/EMNLP-2026-perspective-transformation-in-LLMs",
        "3d2b768075c00910e030a4dfbf5b741221f28382",
    ),
}
ROOMSPACE = ("Fangjun/RoomSpace", "813a90a67704155b07a0166c7af9375a3154f2ae")  # branch SD-100_v1.0
SPATIALEVAL = ("MilaWang/SpatialEval", "59ce0450bf65ae8dfa3590062442cf642474d7fe", "tqa/test-00000-of-00001.parquet")
SPACENLI = ("tasksource/SpaceNLI", "4755020cda14b4ca1f7d464430aa72b3acb8eadb")

ROOM_SETTINGS = ["layout", "tpp", "o2", "o2_d2", "o2_d3", "o2_layout", "o2_d2_layout", "o2_d3_layout"]


def git_checkout(name: str, dest: Path) -> None:
    url, commit = GIT[name]
    subprocess.run(["git", "clone", "-q", url, str(dest)], check=True)
    subprocess.run(["git", "-C", str(dest), "checkout", "-q", commit], check=True)


def roomspace_rows(repo: str = ROOMSPACE[0], revision: str = ROOMSPACE[1]) -> list:
    """One row per (configuration, room, view, setting, question type), text only.

    The released files hold one row per room with a column per question; ``full_text`` is the released question text
    and is split before its last sentence into ``story`` and ``question`` (empty for the few empty questions).
    """
    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem

    fs = HfFileSystem()
    base = f"datasets/{repo}@{revision}"
    configs = sorted(p.rsplit("/", 1)[1] for p in fs.ls(base, detail=False) if re.search(r"/n\d+_m\d+_d\d+$", p))
    rows = []
    for config in configs:
        n, m, d = (int(v) for v in re.match(r"n(\d+)_m(\d+)_d(\d+)", config).groups())
        pf = pq.ParquetFile(fs.open(f"{base}/{config}/test-00000-of-00001.parquet"))
        names = [c for c in pf.schema_arrow.names if not c.startswith("image")]
        for r in pf.read(columns=names).to_pylist():
            for view in ("td", "sd"):
                for setting in ROOM_SETTINGS:
                    for q_type in ("yn", "fr"):
                        col = f"question_{view}_{setting}_{q_type}"
                        if col not in r:
                            continue
                        full = r[col]
                        head, _, question = full.rpartition(". ")
                        answer = r[f"answer_{view}_{setting}_{q_type}"]
                        rows.append(
                            dict(
                                config=config,
                                n_objects=n,
                                m_constraints=m,
                                domain_size=d,
                                room_id=r["id"],
                                view=view,
                                setting=setting,
                                q_type=q_type.upper(),
                                full_text=full,
                                story=head + "." if head else "",
                                question=question,
                                answer=[answer] if q_type == "yn" else list(answer),
                                candidate_answers=["Yes", "No"] if q_type == "yn" else list(r[f"options_{view}"]),
                            )
                        )
    return rows


def roomspace(dest: Path) -> None:
    from datasets import Dataset, DatasetDict

    DatasetDict({"test": Dataset.from_list(roomspace_rows())}).save_to_disk(str(dest / "hf_dataset"))


def spatialeval(dest: Path) -> None:
    from huggingface_hub import hf_hub_download

    repo, revision, path = SPATIALEVAL
    (dest / "tqa").mkdir(parents=True)
    shutil.copy(hf_hub_download(repo, path, repo_type="dataset", revision=revision), dest / path)


def spacenli(dest: Path) -> None:
    from datasets import load_dataset

    repo, revision = SPACENLI
    load_dataset(repo, revision=revision).save_to_disk(str(dest / "hf_dataset"))


BUILDERS = {
    "FoREST": lambda dest: git_checkout("FoREST", dest),
    "RouteSurvey": lambda dest: git_checkout("RouteSurvey", dest),
    "RoomSpace": roomspace,
    "SpatialEval": spatialeval,
    "SpaceNLI": spacenli,
}


def main():
    ap = argparse.ArgumentParser(prog="python -m enfor.prepare", description=__doc__.split("\n\n")[0])
    ap.add_argument("benchmarks", nargs="*", metavar="BENCHMARK", help=f"any of {', '.join(BUILDERS)} (default: all)")
    ap.add_argument("--root", type=Path, default=DATASETS_DIR, help="target folder (default: ENFOR_DATASETS)")
    a = ap.parse_args()
    unknown = set(a.benchmarks) - set(BUILDERS)
    if unknown:
        ap.error(f"unknown benchmark(s): {', '.join(sorted(unknown))}")
    a.root.mkdir(parents=True, exist_ok=True)
    for name in a.benchmarks or BUILDERS:
        dest = a.root / name
        if dest.exists():
            print(f"{name}: {dest} exists, skipped")
            continue
        partial = a.root / f".{name}.partial"  # renamed to dest only when complete
        shutil.rmtree(partial, ignore_errors=True)
        BUILDERS[name](partial)
        partial.rename(dest)
        print(f"{name}: {dest}")


if __name__ == "__main__":
    main()
