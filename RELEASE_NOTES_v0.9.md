# NOL-100 v0.9 — research preflight hardening

## Purpose

This release does not change the NCFN architecture or the negative-only learning rule. It hardens the boundary between a software smoke run and authorization to start the first full 99.76M-parameter research run.

## Changes

- Added a human-reviewed source-provenance manifest format (CSV or JSON) with relative path, title, source URL, access date, rights-review category, and review notes.
- Dataset preparation can bind every usable source document to exactly one provenance record; missing, extra, duplicate, malformed, or unreviewed records are rejected.
- The 100M research configuration now requires reviewed source provenance. Smoke configurations remain usable without it.
- Dataset auditing now rejects duplicate source paths/hashes, documents omitted from the split assignment, unknown split documents, and document leakage.
- The target profile records the exact configuration SHA-256, device type, and total CUDA memory.
- Added `tools/research_preflight.py`, a strict GO/NO-GO gate checking dataset audit, provenance, source count, target parameter count, context length, gradient accumulation, exact config fingerprint, real CUDA execution, at least five profile steps, finite/nonzero gradients, and GPU memory headroom.
- The preflight report estimates the 10,000-step duration from measured target-GPU optimizer-step time. This is a planning estimate, not a guarantee of Kaggle session completion.

## Validation

- 56 tests passed.
- Source manifest schema and rights-status validation tested.
- Research preflight GO and NO-GO paths tested, including stale config, CPU-only profile, missing provenance, and zero-gradient cases.
- Full 1,024-byte CPU data-to-training smoke passed (4 optimizer steps, validation, final checkpoint, test report).
- Strict 30-document source-provenance preparation, audit, and 4-step CPU training smoke passed using synthetic fixtures.
- Target parameter count reverified at 99,761,664; matched ablation matrix passed; notebook JSON and code cells parsed successfully.
- CPU-only profile correctly produced NO_GO at the CUDA gate while passing the exact-config fingerprint and strict dataset checks.

## Limitations

- A completed provenance manifest records a human review; software cannot determine whether a work is public domain or licensed for a particular jurisdiction.
- No real research corpus or Kaggle GPU profile is included in this release.
- No full-scale training or learned-capability claim is made.
