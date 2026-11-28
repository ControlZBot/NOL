"""Run the rule-hidden contextual inference experiment."""
import argparse
import json
from training.contextual import train_contextual

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--config", required=True)
parser.add_argument("--data_dir", required=True)
args = parser.parse_args()
print(json.dumps(train_contextual(args.config, args.data_dir), indent=2))
