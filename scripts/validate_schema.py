from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from chiral_air.data import load_jsonl, validate_records


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("path")
    args = parser.parse_args()

    records = load_jsonl(args.path)
    errors = validate_records(records)
    if errors:
        for error in errors:
            print(error)
        raise SystemExit(1)
    print(f"OK: {len(records)} records")


if __name__ == "__main__":
    main()
