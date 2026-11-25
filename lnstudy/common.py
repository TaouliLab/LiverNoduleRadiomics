"""Experiment configuration, output locations, and the test-set lock."""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import pandas as pd
import yaml

CONFIG_ENV = "LNSTUDY_CONFIG"


@dataclass
class Experiment:
    config: dict
    root: Path

    def dir(self, *parts) -> Path:
        path = self.root.joinpath(*parts)
        path.mkdir(parents=True, exist_ok=True)
        return path

    def private(self, name: str) -> Path:
        """Files that hold identifiers. They never leave this folder."""
        folder = self.dir("private")
        folder.chmod(0o700)
        return folder / name

    @property
    def images(self) -> Path:
        return Path(self.config["images"])

    @property
    def seed(self) -> int:
        return int(self.config.get("seed", 0))

    @property
    def workers(self) -> int:
        return int(self.config.get("workers", 8))

    def log(self, message: str) -> None:
        line = f"{datetime.now():%Y-%m-%d %H:%M:%S} | {message}"
        print(line, flush=True)
        with open(self.dir("logs") / "run.log", "a") as f:
            f.write(line + "\n")

    # --- cohort access ---------------------------------------------------------------------------
    def lesions(self) -> pd.DataFrame:
        """All lesions with predictors and identifiers, without outcomes."""
        return pd.read_parquet(self.root / "cohort" / "lesions.parquet")

    def id_map(self) -> pd.DataFrame:
        return pd.read_csv(self.private("id_map.csv"), dtype=str)

    def outcomes(self, split: str = "development", reason: str = "") -> pd.DataFrame:
        """Outcome table. Test-set outcomes are released only for descriptive tables or after the protocol freeze."""
        table = pd.read_parquet(self.private("outcomes.parquet"))
        if split == "development":
            return table[table["split"] == "development"]
        frozen = (self.root / "modeling" / "protocol_frozen.json").is_file()
        if not (frozen or reason.startswith("descriptive")):
            raise PermissionError("Test-set outcomes are locked until the modelling protocol is frozen "
                                  "(or pass reason='descriptive: ...' for cohort description tables).")
        with open(self.dir("logs") / "test_access.log", "a") as f:
            f.write(f"{datetime.now():%Y-%m-%d %H:%M:%S} | split={split} | frozen={frozen} | {reason}\n")
        return table if split == "all" else table[table["split"] == split]


def load(config: str | os.PathLike | None = None) -> Experiment:
    path = Path(config or os.environ.get(CONFIG_ENV, ""))
    if not path.is_file():
        raise SystemExit(f"Config file not found. Pass --config or set {CONFIG_ENV}.")
    cfg = yaml.safe_load(path.read_text())
    root = Path(cfg["experiment"])
    root.mkdir(parents=True, exist_ok=True)
    return Experiment(cfg, root)


def limit_threads(threads: int) -> None:
    """Cap the threads of numerical libraries in this process and in workers started from it.

    ITK in particular takes every core by default, in every filter and every process."""
    for name in ("ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                 "NUMEXPR_NUM_THREADS"):
        os.environ[name] = str(threads)
    try:
        import SimpleITK as sitk
        sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(threads)
    except ImportError:
        pass
    try:                                            # BLAS/OpenMP pools that were created before the variables were set
        from threadpoolctl import threadpool_limits
        threadpool_limits(threads)
    except ImportError:
        pass


def use_gpu(min_free_mb: int = 8000) -> int:
    """Make the GPU with the most free memory the only visible one and return its index. Call it before the first
    CUDA use in this process. Raises when no GPU has `min_free_mb` free, rather than crowding one in use."""
    import subprocess

    listing = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.free", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, check=True).stdout
    free = {int(index): int(megabytes) for index, megabytes in (line.split(",") for line in listing.strip().splitlines())}
    best = max(free, key=free.get)
    if free[best] < min_free_mb:
        raise RuntimeError("no GPU with enough free memory; try again later")
    os.environ["CUDA_VISIBLE_DEVICES"] = str(best)
    return best


def write_json(path: Path, payload) -> None:
    path.write_text(json.dumps(payload, indent=2, default=str))
