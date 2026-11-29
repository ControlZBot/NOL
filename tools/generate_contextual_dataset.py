"""Generate the Run #33 rule-hidden contextual dataset."""
from pathlib import Path
import argparse
import json
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.contextual_inference import write_contextual_dataset

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--output_dir", required=True)
parser.add_argument("--seed", type=int, default=1337)
parser.add_argument("--per_rule", type=int, default=16)
parser.add_argument("--train_per_rule", type=int, default=48)
parser.add_argument("--demonstrations", type=int, choices=(2, 4, 8), default=4)
args = parser.parse_args()
print(json.dumps(write_contextual_dataset(
    args.output_dir, seed=args.seed, per_rule=args.per_rule,
    train_per_rule=args.train_per_rule, demonstrations=args.demonstrations,
), indent=2))
