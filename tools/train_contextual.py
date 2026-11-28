"""Run the rule-hidden contextual inference experiment."""
from pathlib import Path
import argparse
import json
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from training.contextual import train_contextual

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--config", required=True)
parser.add_argument("--data_dir", required=True)
args = parser.parse_args()
print(json.dumps(train_contextual(args.config, args.data_dir), indent=2))
