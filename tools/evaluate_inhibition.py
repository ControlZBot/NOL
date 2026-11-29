"""Run inference-time inhibitory-stream interventions on a saved checkpoint."""
import argparse
import numpy as np
import torch

from architecture.model import ModelConfig, NOLFieldNetwork
from evaluation.interventions import inhibitory_intervention_report, write_report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--input-ids', required=True, help='Path to a .npy array [batch, sequence]')
    parser.add_argument('--output', default='runs/inhibition_interventions.json')
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()
    checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    cfg = ModelConfig(**checkpoint['config']['model'])
    model = NOLFieldNetwork(cfg).to(args.device)
    model.load_state_dict(checkpoint['model'])
    input_ids = torch.from_numpy(np.load(args.input_ids)).long().to(args.device)
    rows = inhibitory_intervention_report(model, input_ids)
    path = write_report(rows, args.output)
    print(f'Wrote {path}')
    for row in rows:
        print(row)


if __name__ == '__main__':
    main()
