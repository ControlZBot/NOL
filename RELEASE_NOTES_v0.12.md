# NOL-100 v0.12 — first-divergence supervision

- Added first_divergence and all_changed negative-position policies to dataset preparation.
- Made first_divergence the preparation default and required it in the 100M research configuration.
- Extended dataset audits to verify one marked position per sample under first_divergence, check metadata/mask agreement, and report changed-but-unsupervised byte counts.
- Kept all_changed available for controlled comparisons.
- Added regression coverage for clean-prefix alignment and policy-gate enforcement.

This change improves the causal context of each marked negative. It does not establish semantic invalidity of the substituted byte; that remains a separate data-label question.
