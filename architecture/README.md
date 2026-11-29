# NOL Constraint-Field Network (NCFN)

This is deliberately **not a Transformer**. The first custom core has:

1. A fixed byte-symbol embedding.
2. Multi-scale depthwise causal filters (local field).
3. Gated prefix associative memory implemented with cumulative scans.
4. An explicitly subtractive inhibitory stream.
5. Nonlinear field projection and gated channel update.
6. A byte readout used only to score candidate continuations.

There are no attention heads, attention matrices, self-attention layers, or Transformer blocks. The causal readout makes continuation scoring and experimental sampling possible, but the architecture's state dynamics are not those of a standard decoder-only Transformer.

The architecture is a research hypothesis, not a validated improvement. Its intermediate performance must be judged using its own internal diagnostics and pre-registered experiments, not conventional LLM benchmarks.
