"""Compute both micro-averaged metrics from exported, labeled predictions."""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from geokcl.data import objects
from geokcl.metrics import evaluate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input", required=True, type=Path, help="JSONL with id, text, gold and pred"
    )
    args = parser.parse_args()
    print(json.dumps(evaluate(objects(args.input)), indent=2))


if __name__ == "__main__":
    main()
