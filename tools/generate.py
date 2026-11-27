"""Diagnostic sampler for a trained NOL checkpoint.

This does not add training signals. It simply samples from the model's byte
readout so researchers can inspect what the current negative-only system emits.
"""
import argparse
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from architecture.model import ModelConfig, NOLFieldNetwork


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--prompt", default="")
    parser.add_argument("--max_new_bytes", type=int, default=256)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top_k", type=int, default=0)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--output", default="nol_sample.bin")
    args = parser.parse_args()

    if args.max_new_bytes < 1 or args.temperature <= 0 or args.top_k < 0:
        raise SystemExit("max_new_bytes must be positive, temperature >0, top_k >=0")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    config = ModelConfig(**state["config"]["model"])
    model = NOLFieldNetwork(config)
    model.load_state_dict(state["model"])
    model.to(device).eval()

    bos = 256
    prompt_bytes = args.prompt.encode("utf-8")
    sequence = torch.tensor([[bos, *prompt_bytes]], dtype=torch.long, device=device)
    generator = torch.Generator(device=device)
    generator.manual_seed(args.seed)
    generated = bytearray(prompt_bytes)

    with torch.no_grad():
        for _ in range(args.max_new_bytes):
            context = sequence[:, -config.max_seq_len:]
            # The model's readout contains byte IDs only: BOS/EOS/PAD cannot be emitted.
            logits = model(context)[:, -1, :].float() / args.temperature
            if args.top_k:
                k = min(args.top_k, logits.shape[-1])
                values, indices = torch.topk(logits, k)
                filtered = torch.full_like(logits, float("-inf"))
                filtered.scatter_(1, indices, values)
                logits = filtered
            probabilities = torch.softmax(logits, dim=-1)
            next_id = int(torch.multinomial(probabilities, 1, generator=generator).item())
            generated.append(next_id)
            sequence = torch.cat([sequence, torch.tensor([[next_id]], device=device)], dim=1)

    output_path = Path(args.output)
    output_path.write_bytes(bytes(generated))
    print(f"Wrote {len(generated)} bytes to {output_path}")
    print(bytes(generated).decode("utf-8", errors="replace"))
    print("Diagnostic byte sample only; output quality is not evidence that the learning hypothesis succeeded.")


if __name__ == "__main__":
    main()
