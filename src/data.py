"""Download and load NASA's C-MAPSS turbofan engine dataset.

Each row in a C-MAPSS file is one engine at one flight cycle:
  - unit:     which engine (1, 2, 3, ...)
  - cycle:    how many flights that engine has done so far
  - op_1..3:  operating settings (altitude, speed, throttle)
  - s_1..21:  readings from 21 sensors (temperatures, pressures, fan speeds...)

In the TRAIN files every engine runs until it fails.
In the TEST files each engine stops some time before failure, and the
RUL file tells us how many cycles it really had left. RUL = Remaining Useful Life.
"""

from __future__ import annotations

import io
import zipfile
from pathlib import Path

import pandas as pd
import requests

DATA_URL = (
    "https://phm-datasets.s3.amazonaws.com/NASA/"
    "6.+Turbofan+Engine+Degradation+Simulation+Data+Set.zip"
)

# The project folder, worked out from where this file lives: turbofan-rul/src/data.py
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data" / "raw"

COLUMNS = (
    ["unit", "cycle", "op_1", "op_2", "op_3"]
    + [f"s_{i}" for i in range(1, 22)]
)


def _extract_txt_files(zip_bytes: bytes, out_dir: Path) -> None:
    """Pull every .txt file out of a zip, also looking inside zips within the zip."""
    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
        for name in zf.namelist():
            if name.endswith(".zip"):
                _extract_txt_files(zf.read(name), out_dir)
            elif name.endswith(".txt"):
                (out_dir / Path(name).name).write_bytes(zf.read(name))


def download_cmapss(force: bool = False) -> Path:
    """Download the dataset once and unpack it into data/raw/. Returns that folder."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    if (DATA_DIR / "train_FD001.txt").exists() and not force:
        print(f"Data already in {DATA_DIR.relative_to(PROJECT_ROOT)}/, skipping download.")
        return DATA_DIR

    print("Downloading C-MAPSS (about 12 MB)...")
    response = requests.get(DATA_URL, timeout=120)
    response.raise_for_status()
    _extract_txt_files(response.content, DATA_DIR)
    print(f"Done. Files saved in {DATA_DIR.relative_to(PROJECT_ROOT)}/")
    return DATA_DIR


def _read(path: Path) -> pd.DataFrame:
    # Values are separated by spaces; lines end with extra spaces, so only the 26 named columns are kept.
    df = pd.read_csv(path, sep=r"\s+", header=None)
    df = df.iloc[:, : len(COLUMNS)]
    df.columns = COLUMNS
    return df


def add_rul(train: pd.DataFrame) -> pd.DataFrame:
    """Add the RUL column to training data.

    An engine's last row is the cycle it failed, so:
        RUL = (that engine's last cycle) - (current cycle)
    """
    last_cycle = train.groupby("unit")["cycle"].transform("max")
    train = train.copy()
    train["RUL"] = last_cycle - train["cycle"]
    return train


def load_subset(subset: str = "FD001") -> tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    """Load one of the four C-MAPSS subsets (FD001 to FD004).

    Returns:
        train:    training rows with an RUL column added
        test:     test rows (engines cut off before failure)
        test_rul: the true remaining life for each test engine, at its last row
    """
    download_cmapss()
    train = add_rul(_read(DATA_DIR / f"train_{subset}.txt"))
    test = _read(DATA_DIR / f"test_{subset}.txt")
    test_rul = pd.read_csv(DATA_DIR / f"RUL_{subset}.txt", header=None).iloc[:, 0]
    test_rul.index = range(1, len(test_rul) + 1)  # engine numbers start at 1
    test_rul.name = "RUL"
    return train, test, test_rul
