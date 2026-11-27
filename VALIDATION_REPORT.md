# NOL-100 v0.11 validation report

- Automated tests: 66 passed.
- Python compileall: passed.
- Kaggle notebook JSON: parsed successfully (11 cells).
- Research preflight regression: a deliberately undersized model is rejected even when a profile report falsely claims the target parameter count.
- GPU profiler: `--require_cuda` rejects CPU fallback.
- Archive integrity: verified after packaging.

## Not performed

No actual Kaggle GPU or TPU was available in this local development environment. No 99.76M target accelerator profile, eight-core TPU run, real-corpus training, or full research run is claimed. The corpus candidate list remains unreviewed and cannot pass the research data gate.
