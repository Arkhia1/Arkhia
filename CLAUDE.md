# Instructions for coding agents

- Rust kernel in `kernel/`; Python lab in `lab/`, used as the oracle of the formulas.
- Probabilities come from the Bayesian engine only. A human validates every final report.
- Each result says whether it is measured, reconstructed or simulated, with its uncertainty.
- Write the success criterion before a trial. Seeds of 1,000,000 and above are used once. Failures are published.
- Run `./scripts/check.sh` before each commit: format, clippy with zero warnings, tests.
