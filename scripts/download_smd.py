#!/usr/bin/env python
"""Download the Server Machine Dataset (SMD) into data/raw/smd.

    python scripts/download_smd.py                          # all 28 machines
    python scripts/download_smd.py --machines machine-1-1 machine-1-2
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from iew.data.smd import download_smd  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-dir", default="data/raw/smd")
    parser.add_argument("--machines", nargs="*", default=None)
    args = parser.parse_args()
    done = download_smd(args.raw_dir, args.machines)
    print(f"Done: {len(done)} machine(s) in {args.raw_dir}")


if __name__ == "__main__":
    main()
