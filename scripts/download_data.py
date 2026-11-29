"""Run this once:  python scripts/download_data.py"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # lets Python find src/

from src.data import download_cmapss

if __name__ == "__main__":
    folder = download_cmapss()
    for f in sorted(folder.glob("*.txt")):
        print(f"  {f.name}")
