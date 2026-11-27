# Audit-Fixed Research & Engineering Report

This report reflects all code-level audit fixes and verified re-runs across all four investigated techniques:

1. **SBAC** *(Symplectic Braid-Attractor Computing — Fixed Gradient Bug; 7/10 Seeds Converged)*
2. **USS-Freivalds** *(Unitary-DFT Prony Matrix-Product Repair — Narrow Regime Only)*
3. **BR-SSC** *(Band-Renormalized Spectral-Syndrome Coded Quadratic Layer — Narrow Regime Only)*
4. **BDRSM** *(Left-Brace OT Collapse — Narrow Algebraic Correspondence)*

* **Repositories:**
  * `/Users/abhidinkale/.gemini/antigravity/scratch/paradigm_lab` (SBAC, BR-SSC, USS-Freivalds)
  * `/Users/abhidinkale/.gemini/antigravity/scratch/bdrsm` (BDRSM + [DISCOVERY.md](../bdrsm/DISCOVERY.md))

---

## Executive Scorecard (Post-Audit Verified)

| Technique | Status | Verified Behavior | Key Limitation / Trade-off |
| --- | --- | --- | --- |
| **SBAC** | **Trained & Length-Generalized** | With fixed central-difference Adam, **7/10** random seeds converged on all 5 $S_5$ generators; best trained model hit **100.0%** at $L=16$ and **100.0%** at $L=100{,}000$ (`2.483e-16` drift). | `3/10` seeds still hit 2D saddle/vanishing-RBF traps; `96` params/token exceeds the `25` entries of a $5\times 5$ matrix at $n=5$; at inference, crystallized transitions act as discrete permutations. |
| **USS-Freivalds** | **Narrow Regime Only** | With bit-reversal probe shuffling & blind rank selection ($s \in [1, 4]$), locates **100.0%** of `adjacent` and `var(1..4)` `fp32` faults at $N=256, 1024$; repairs `N=512, ncol=256` to `5.7e-15` in `9.88 ms`. | Unshuffled `adjacent` `fp32` fails (**0.0%**); random placement can still cluster (`97.5%` at $N=1024$); 2-probe selective recompute (`(6 + ncol) N^2` MACs) beats it in op count whenever $k_{\text{cols}} \lesssim 42$ (for $t=4$). |
| **BR-SSC** | **Narrow Regime Only** | With blind `T_MAX=15` and coded `Wu`/`Wv` on untrusted lanes, gets `1.20e-15`–`3.03e-15` on bursts $t \le 12$, and beats blocked TMR on `t=4` scattered faults (`6.43e-7` vs `2.25e-1` 20-trial median). | Blocked TMR (`3x`) gets `0.00e0` on any contiguous burst $\le 128$ lanes; random clustering breaks Prony at `t=12..15`; trusted `W_out` (`4,753` MACs) nearly equals an entire unprotected layer (`4,851` MACs); computes circular convolution in coded DFT domain. |
| **BDRSM** | **Narrow Correspondence** | Left-Brace OT collapse verified across `100,000 / 100,000` DAGs; scaling bug fixed (`0.04 us` merge at $\|H\|=10^6$, `seen_ooo_len == 0`); TCP cluster verified with quiescent leaf undo. | Concurrent ops merge to `a + b` (matrix counter CRDT); TP2 is Rump's cycle-set / Dehornoy's right-cyclic law; $r$ (not $T$) satisfies YBE; leaf undo cannot be checked locally; invariants break. |

---

## 1. SBAC (`paradigm_lab/src/sbac.rs`)

An initial implementation bug mutated parameter `0` in-place while holding a stale `base_loss`, corrupting `95/96` gradients and triggering an untrained random fallback. After fixing the optimizer to buffer all `96` **central-difference** gradients before updating Adam and retaining the lowest-loss trained braider:
* **Convergence:** **`7 / 10`** random seeds learned all 5 $S_5$ generators cleanly.
* **Sequence Accuracy & Zero-Drift Extrapolation:** Best trained model achieved $L=16$ rollout loss **`1.989e-7`**, **`100.0%`** accuracy at $L = 16$, and **`100.0%`** accuracy at **$L = 100{,}000$** with max particle drift **`2.483e-16`** (vs. `5.299e3` entry drift in an unnormalized `1e-3`-noisy $5 \times 5$ matrix RNN).
* **Honest Caveat:** `96` scalar parameters per token ($K = 4$ RBF layers, $M = 6$ centers) is larger than a $5 \times 5$ matrix (`25` entries) at $n = 5$, and `3 / 10` random seeds still failed to converge.

---

## 2. USS-Freivalds (`paradigm_lab/src/uss_freivalds.rs`)

* **Prior Work:** Gąsieniec et al. (2016, [arXiv:1602.00435v2](https://arxiv.org/abs/1602.00435v2)), 1980s real DFT codes, and Chen & Dongarra (2005, [ICL-UTK-232-2005](https://icl.utk.edu/files/publications/2005/icl-utk-232-2005.pdf)).
* **Fixes Applied:** Replaced oracle fault count with blind rank search ($s = 1 \dots t_{\max}$), added bit-reversal probe shuffling (`F = F0[:, bitrev]`), and fixed selective recomputation to cache-friendly `i-k-j` ordering.

### Observed Matvec Placement Results (`t_max = 4`, `fp32`, `±25` faults)

| Configuration | Located | Median Rel. Err | Worst Rel. Err |
| --- | --- | --- | --- |
| `N=256`, `adjacent`, `unshuffled` | **0.0%** | `7.16e0` | `2.57e1` |
| `N=256`, `adjacent`, `shuffled` | **100.0%** | `3.12e-7` | `4.80e-7` |
| `N=256`, `random`, `shuffled` | **98.0%** | `3.33e-7` | `5.74e0` (clustered) |
| `N=256`, `var(1..4)`, `shuffled` (blind rank) | **100.0%** | `3.05e-7` | `6.10e-7` |
| `N=1024`, `adjacent`, `unshuffled` | **0.0%** | `5.48e0` | `1.06e1` |
| `N=1024`, `adjacent`, `shuffled` | **100.0%** | `6.25e-7` | `7.56e-7` |
| `N=1024`, `random`, `shuffled` | **97.5%** | `6.68e-7` | `3.24e3` (clustered) |
| `N=1024`, `var(1..4)`, `shuffled` (blind rank) | **100.0%** | `6.24e-7` | `1.17e-6` |

### Fair `i-k-j` Selective Recompute vs. USS-Freivalds (`t_max = 4`, `1..4` variable faults/col)

| Matrix / Faults | Full GEMM | 2-Probe Selective (`i-k-j`) | USS-Freivalds (Blind + Shuffled) |
| --- | --- | --- | --- |
| `N=256, ncol=16` | `2.28 ms` | `0.92 ms` (`0.0e0`) | `0.82 ms` (`1.1e-15`) |
| `N=256, ncol=128` | `2.34 ms` | `3.71 ms` (`0.0e0`) | `2.59 ms` (`1.3e-15`) |
| `N=512, ncol=16` | `17.75 ms` | `3.02 ms` (`0.0e0`) | `2.81 ms` (`1.1e-15`) |
| `N=512, ncol=256` | `16.96 ms` | `27.73 ms` (`0.0e0`) | `9.88 ms` (`5.7e-15`) |

* **Operation-count crossover:** 2-probe selective recompute uses `(6 + ncol) N^2` real MACs vs. `~12 t N^2` real MACs (`48 N^2` for $t=4$) for complex DFT syndromes—so **selective recompute is strictly fewer MACs whenever `ncol < 42`**, and BLAS-backed selective recompute wins easily on few corrupted columns. USS-Freivalds only pays off when **many columns** (`ncol > 42` at $t=4$) each suffer sparse, unclustered faults.

---

## 3. BR-SSC (`paradigm_lab/src/br_ssc.rs`)

* **Prior Work:** Coded DNNs with layerwise decoding (Dutta et al., 2018, [arXiv:1811.10751](https://arxiv.org/pdf/1811.10751)).
* **Fixes Applied:** Removed `s_max` leak (blind `T_MAX = 15`), folded `Wu_coded` and `Wv_coded` onto untrusted lanes, allowed blocked TMR bursts to cross block boundaries, and averaged `random_fault_stress` across 20 trials with equal `dense_noise_sigma` on both methods.
* **Results (16 layers, $N=128, d=49, B=24$):**
  * **Bursts (`t=1..12`):** `TMR(blocked)` = `0.00e0`, `BR-SSC` = `1.20e-15`–`3.03e-15` (vs. `TMR(interleaved)` `2.39e0`–`3.67e0`).
  * **Random faults (20-trial median, equal `sigma`):** At `t=4, sigma=1e-6`, `TMR(blocked)` = `2.25e-1` vs. **`BR-SSC` = `6.43e-7`**. At `t=12, sigma=1e-6` or `t=15`, clustering breaks Prony (`1.73e0` and `8.96e0`).
  * **Cost caveat:** Trusted `W_out` (`4,753` MACs) is nearly as large as an entire unprotected layer (`4,851` MACs), and multiplication occurs in the coded DFT domain (circular convolution).

---

## 4. BDRSM (`bdrsm/`)

* **Fixes Applied:** Fixed `seq = ((step - 1) / 4 + 1)` in `simulator.rs` (asserting `seen_ooo_len() == 0`, yielding `0.04 us` BDRSM merge at `|H| = 1,000,000`), updated `net_demo.rs` to wait for global quiescence before node 0 undoes a true leaf op (`step = 9`) and verifies semantic post-undo equality, aligned left-cyclic / right-cyclic notation ([arXiv:1403.3019](https://arxiv.org/abs/1403.3019)), and updated stale docstrings in `Cargo.toml`, `main.rs`, and `protocol.rs`.

---

## 5. Reproducing All Checks

```bash
/Users/abhidinkale/.gemini/antigravity/scratch/paradigm_lab/verify_all.sh
```
