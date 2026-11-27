# Paradigm Lab

Adversarial prototypes, tests, and post-audit benchmarks for three experimental computing paradigms in Rust:

1. **SBAC** (`src/sbac.rs`) — Symplectic Braid-Attractor Computing
2. **USS-Freivalds** (`src/uss_freivalds.rs`) — Unitary-DFT Prony Matrix-Product Repair
3. **BR-SSC** (`src/br_ssc.rs`) — Band-Renormalized Spectral-Syndrome Coded Quadratic Layer

See [REPORT.md](REPORT.md) for the full audit scorecard, verified metrics, and scope limitations.

## Run Tests & Benchmarks
```sh
./verify_all.sh
```
