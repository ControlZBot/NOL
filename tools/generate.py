"""Diagnostic byte sampler and interactive terminal for a trained NOL checkpoint.

This is inference-only: it adds no training signals and makes no claim that the
model has learned language. The interactive mode exposes raw autoregressive
behavior for inspection.
"""
import argparse
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from architecture.model import ModelConfig, NOLFieldNetwork


def sample_bytes(model, history, config, device, generator, max_new_bytes,
                 temperature, top_k):
    """Autoregressively sample a bounded byte continuation."""
    sequence = torch.tensor(
        [[256, *history[-max(0, config.max_seq_len - 1):]]],
        dtype=torch.long,
        device=device,
    )
    generated = bytearray()

    with torch.no_grad():
        for _ in range(max_new_bytes):
            context = sequence[:, -config.max_seq_len:]
            logits = model(context)[:, -1, :].float() / temperature
            if top_k:
                k = min(top_k, logits.shape[-1])
                values, indices = torch.topk(logits, k)
                filtered = torch.full_like(logits, float("-inf"))
                filtered.scatter_(1, indices, values)
                logits = filtered
            probabilities = torch.softmax(logits, dim=-1)
            next_id = int(torch.multinomial(
                probabilities, 1, generator=generator
            ).item())
            generated.append(next_id)
            next_token = torch.tensor([[next_id]], dtype=torch.long, device=device)
            sequence = torch.cat([sequence, next_token], dim=1)

    return bytes(generated)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--prompt", default="")
    parser.add_argument("--interactive", action="store_true",
                        help="open a simple multi-turn experimental terminal")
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

    generator = torch.Generator(device=device)
    generator.manual_seed(args.seed)

    if args.interactive:
        print("NOL experimental byte-generation terminal")
        print("No EOS token is trained; each reply is limited by --max_new_bytes.")
        print("Type /exit to quit. This is raw model output, not a chat-tuned assistant.")
        history = bytearray(args.prompt.encode("utf-8"))
        while True:
            try:
                user_text = input("\nYou> ")
            except (EOFError, KeyboardInterrupt):
                print("\nSession ended.")
                break
            if user_text.strip().lower() in {"/exit", "/quit"}:
                print("Session ended.")
                break
            history.extend(b"\nUser: " + user_text.encode("utf-8") + b"\nAssistant:")
            history = history[-max(0, config.max_seq_len - 1):]
            generated = sample_bytes(
                model, history, config, device, generator,
                args.max_new_bytes, args.temperature, args.top_k,
            )
            print("NOL> " + generated.decode("utf-8", errors="replace"))
            history.extend(generated)
            history = history[-config.max_seq_len:]
        return

    prompt_bytes = args.prompt.encode("utf-8")
    generated = sample_bytes(
        model, prompt_bytes, config, device, generator,
        args.max_new_bytes, args.temperature, args.top_k,
    )
    output = prompt_bytes + generated
    output_path = Path(args.output)
    output_path.write_bytes(output)
    print(f"Wrote {len(output)} bytes to {output_path}")
    print(output.decode("utf-8", errors="replace"))
    print("Diagnostic byte sample only; output quality is not evidence that the learning hypothesis succeeded.")


if __name__ == "__main__":
    main()
