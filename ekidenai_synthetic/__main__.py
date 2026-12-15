"""python -m ekidenai_synthetic --out data --athletes 200 --seed 1"""

import argparse
import json
from pathlib import Path

from .writer import generate


def main() -> None:
    p = argparse.ArgumentParser(description="Generate the EKIDEN.AI synthetic runner dataset (fictional athletes).")
    p.add_argument("--out", type=Path, default=Path("data"), help="output folder")
    p.add_argument("--athletes", type=int, default=200)
    p.add_argument("--seed", type=int, default=1, help="the published dataset was made with a seed that is not public")
    p.add_argument("--no-records", action="store_true", help="skip the per-second fit_records table")
    p.add_argument("--truth-out", type=Path, default=None, help="folder for _truth.parquet (default: --out)")
    a = p.parse_args()
    if a.truth_out:
        a.truth_out.mkdir(parents=True, exist_ok=True)
    counts = generate(a.out, a.seed, a.athletes, with_records=not a.no_records, truth_out=a.truth_out)
    print(json.dumps(counts, indent=2))


if __name__ == "__main__":
    main()
