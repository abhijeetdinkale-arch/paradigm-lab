#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"
echo "=== [1/2] Testing Paradigm Lab (BR-SSC & USS-Freivalds) ==="
cargo test --release

echo ""
echo "=== [2/2] Running Paradigm Lab Benchmark (SBAC, BR-SSC, USS-Freivalds) ==="
cargo run --release
