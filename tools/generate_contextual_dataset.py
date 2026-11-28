"""Generate the Run #33 rule-hidden contextual dataset."""
import argparse
import json
from data.contextual_inference import write_contextual_dataset

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--output_dir", required=True)
parser.add_argument("--seed", type=int, default=1337)
parser.add_argument("--per_rule", type=int, default=16)
parser.add_argument("--train_per_rule", type=int, default=48)
args = parser.parse_args()
print(json.dumps(write_contextual_dataset(
    args.output_dir, seed=args.seed, per_rule=args.per_rule,
    train_per_rule=args.train_per_rule,
), indent=2))
