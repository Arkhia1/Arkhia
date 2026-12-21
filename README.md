# Arkhia

Bayesian fusion engine for ground-penetrating radar: it reconstructs what lies under a street, with calibrated probabilities.
Status: research code, validated on simulated scenes only. No result on a real site yet.
Check: `./scripts/check.sh` (Rust stable, Python 3.12+). Run: `cargo run --release --manifest-path kernel/Cargo.toml --bin gpr2077 -- help`.
Muon and X-ray modules are exploratory; X-rays were studied and set aside. License: Unlicense (public domain).
