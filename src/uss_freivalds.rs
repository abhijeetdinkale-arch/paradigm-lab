//! Audit-updated benchmark for USS-Freivalds (Unitary Spectral-Syndrome Freivalds):
//!   1. Demonstrates adjacent-row conditioning collapse in fp32 with unshuffled probes
//!   2. Adds bit-reversal column shuffling on the DFT probes (fixing adjacent fp32 faults)
//!   3. Uses blind rank selection (s = 1..=t_max) without oracle fault-count leakage
//!   4. Compares against a cache-friendly i-k-j 2-probe selective column-recompute baseline
//!      at N = 256 and N = 512 (and matvec placement checks at N = 256 and N = 1024)

use std::f64::consts::PI;
use std::time::Instant;
use crate::br_ssc::{bit_rev_n, C64};
use crate::sbac::Rng;

pub fn matmul_f64(a: &[f64], b: &[f64], n: usize) -> Vec<f64> {
    let mut c = vec![0.0; n * n];
    for i in 0..n {
        for k in 0..n {
            let aik = a[i * n + k];
            for j in 0..n {
                c[i * n + j] += aik * b[k * n + j];
            }
        }
    }
    c
}

#[allow(dead_code)]
pub fn matmul_f32_as_f64(a: &[f64], b: &[f64], n: usize) -> Vec<f64> {
    let a32: Vec<f32> = a.iter().map(|&x| x as f32).collect();
    let b32: Vec<f32> = b.iter().map(|&x| x as f32).collect();
    let mut c = vec![0.0f64; n * n];
    for i in 0..n {
        for k in 0..n {
            let aik = a32[i * n + k];
            for j in 0..n {
                c[i * n + j] = (c[i * n + j] as f32 + aik * b32[k * n + j]) as f64;
            }
        }
    }
    c
}

fn matvec_f32_as_f64(a: &[f64], b: &[f64], n: usize) -> Vec<f64> {
    let mut out = vec![0.0f64; n];
    for i in 0..n {
        let mut acc = 0.0f32;
        for k in 0..n {
            acc += (a[i * n + k] as f32) * (b[k] as f32);
        }
        out[i] = acc as f64;
    }
    out
}

fn matvec_f64(a: &[f64], b: &[f64], n: usize) -> Vec<f64> {
    let mut out = vec![0.0f64; n];
    for i in 0..n {
        let mut acc = 0.0f64;
        for k in 0..n {
            acc += a[i * n + k] * b[k];
        }
        out[i] = acc;
    }
    out
}

fn build_dft_probes(n: usize, m: usize, k0: usize) -> Vec<C64> {
    let scale = 1.0 / (n as f64).sqrt();
    let mut f = vec![C64::new(0.0, 0.0); m * n];
    for k in 0..m {
        for r in 0..n {
            let ang = -2.0 * PI * (((k0 + k) * r) % n) as f64 / (n as f64);
            f[k * n + r] = C64::new(ang.cos() * scale, ang.sin() * scale);
        }
    }
    f
}

fn shuffle_probe_cols(f0: &[C64], m: usize, n: usize, bits: u32) -> Vec<C64> {
    let mut out = vec![C64::new(0.0, 0.0); m * n];
    for k in 0..m {
        for r in 0..n {
            out[k * n + r] = f0[k * n + bit_rev_n(r, bits)];
        }
    }
    out
}

fn cmul_real_vec(f: &[C64], m: usize, n: usize, v: &[f64]) -> Vec<C64> {
    let mut out = vec![C64::new(0.0, 0.0); m];
    for k in 0..m {
        let mut sum = C64::new(0.0, 0.0);
        for r in 0..n {
            let fkr = f[k * n + r];
            sum.re += fkr.re * v[r];
            sum.im += fkr.im * v[r];
        }
        out[k] = sum;
    }
    out
}

fn cmul_real_mat(f: &[C64], m: usize, mat: &[f64], n: usize) -> Vec<C64> {
    let mut out = vec![C64::new(0.0, 0.0); m * n];
    for i in 0..m {
        for k in 0..n {
            let fik = f[i * n + k];
            for j in 0..n {
                let bkj = mat[k * n + j];
                let idx = i * n + j;
                out[idx].re += fik.re * bkj;
                out[idx].im += fik.im * bkj;
            }
        }
    }
    out
}

fn real_mat_mul(p: &[f64], m: usize, mat: &[f64], n: usize) -> Vec<f64> {
    let mut out = vec![0.0; m * n];
    for i in 0..m {
        for k in 0..n {
            let pik = p[i * n + k];
            for j in 0..n {
                out[i * n + j] += pik * mat[k * n + j];
            }
        }
    }
    out
}

fn solve_complex_linear(mut a: Vec<Vec<C64>>, mut b: Vec<C64>) -> Option<Vec<C64>> {
    let n = b.len();
    for i in 0..n {
        let mut piv = i;
        let mut best = a[i][i].norm2();
        for r in (i + 1)..n {
            let v = a[r][i].norm2();
            if v > best {
                best = v;
                piv = r;
            }
        }
        if best < 1e-22 {
            return None;
        }
        a.swap(i, piv);
        b.swap(i, piv);
        let diag = a[i][i];
        let inv_d = C64::new(diag.re / best, -diag.im / best);
        for c in i..n {
            a[i][c] = a[i][c].mul(inv_d);
        }
        b[i] = b[i].mul(inv_d);
        for r in 0..n {
            if r == i { continue; }
            let fac = a[r][i];
            if fac.norm2() == 0.0 { continue; }
            for c in i..n {
                let sub = fac.mul(a[i][c]);
                a[r][c] = a[r][c].sub(sub);
            }
            let bsub = fac.mul(b[i]);
            b[r] = b[r].sub(bsub);
        }
    }
    Some(b)
}

fn solve_complex_ls(a: &[Vec<C64>], b: &[C64]) -> Option<Vec<C64>> {
    let rows = a.len();
    let cols = a[0].len();
    let mut ata = vec![vec![C64::new(0.0, 0.0); cols]; cols];
    let mut atb = vec![C64::new(0.0, 0.0); cols];
    for r in 0..rows {
        for c1 in 0..cols {
            let ac1 = a[r][c1].conj();
            atb[c1] = atb[c1].add(ac1.mul(b[r]));
            for c2 in 0..cols {
                ata[c1][c2] = ata[c1][c2].add(ac1.mul(a[r][c2]));
            }
        }
    }
    solve_complex_linear(ata, atb)
}

fn solve_real_constrained_ls(v: &[Vec<C64>], g: &[C64]) -> Option<Vec<f64>> {
    let m = v.len();
    let s = v[0].len();
    let mut ata = vec![vec![C64::new(0.0, 0.0); s]; s];
    let mut atb = vec![C64::new(0.0, 0.0); s];
    for r in 0..m {
        for c1 in 0..s {
            atb[c1].re += v[r][c1].re * g[r].re + v[r][c1].im * g[r].im;
            for c2 in 0..s {
                ata[c1][c2].re += v[r][c1].re * v[r][c2].re + v[r][c1].im * v[r][c2].im;
            }
        }
    }
    solve_complex_linear(ata, atb).map(|sol| sol.into_iter().map(|c| c.re).collect())
}

/// Blind-rank Prony decoder: searches s = 1..=t_max without knowing the true fault count.
/// Stops early once syndrome residual drops below `res_thresh`, otherwise picks lowest-residual s.
fn decode_prony_blind(g: &[C64], f0: &[C64], n: usize, t_max: usize, res_thresh: f64) -> Vec<(usize, f64)> {
    let m = g.len();
    let mut best_locs = Vec::new();
    let mut best_amps = Vec::new();
    let mut best_res = f64::INFINITY;

    for s in 1..=t_max {
        let rows = m - s;
        let mut h = vec![vec![C64::new(0.0, 0.0); s]; rows];
        let mut rhs = vec![C64::new(0.0, 0.0); rows];
        for r in 0..rows {
            for c in 0..s {
                h[r][c] = g[r + c];
            }
            rhs[r] = C64::new(-g[r + s].re, -g[r + s].im);
        }
        let lam = match solve_complex_ls(&h, &rhs) {
            Some(v) => v,
            None => break, // Hankel system became rank-deficient -> true rank < s
        };

        let mut scores: Vec<(f64, usize)> = (0..n)
            .map(|r| {
                let ang = -2.0 * PI * (r as f64) / (n as f64);
                let z = C64::new(ang.cos(), ang.sin());
                let mut pows = Vec::with_capacity(s + 1);
                pows.push(C64::new(1.0, 0.0));
                for _ in 0..s {
                    pows.push(pows.last().unwrap().mul(z));
                }
                let mut val = pows[s];
                for i in 0..s {
                    val = val.add(lam[i].mul(pows[i]));
                }
                (val.norm2(), r)
            })
            .collect();
        scores.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
        let mut locs: Vec<usize> = scores.iter().take(s).map(|x| x.1).collect();
        locs.sort_unstable();

        let mut v_mat = vec![vec![C64::new(0.0, 0.0); s]; m];
        for k in 0..m {
            for (c, &idx) in locs.iter().enumerate() {
                v_mat[k][c] = f0[k * n + idx];
            }
        }
        if let Some(amps) = solve_real_constrained_ls(&v_mat, g) {
            let mut res = 0.0;
            for k in 0..m {
                let mut pred = C64::new(0.0, 0.0);
                for c in 0..s {
                    pred = pred.add(C64::new(v_mat[k][c].re * amps[c], v_mat[k][c].im * amps[c]));
                }
                res += g[k].sub(pred).norm2();
            }
            if res < best_res {
                best_res = res;
                best_locs = locs;
                best_amps = amps;
            }
            if res <= res_thresh {
                break;
            }
        }
    }

    best_locs.into_iter().zip(best_amps.into_iter()).collect()
}

pub struct PlacementResult {
    pub label: String,
    pub located_pct: f64,
    pub median_err: f64,
    pub worst_err: f64,
}

pub struct SelectiveComparison {
    pub n: usize,
    pub ncol: usize,
    pub max_rows_per_col: usize,
    pub full_gemm_ms: f64,
    pub selective_ms: f64,
    pub uss_syndrome_plus_decode_ms: f64,
    pub selective_err: f64,
    pub uss_err: f64,
}

pub struct UssAuditReport {
    pub placements: Vec<PlacementResult>,
    pub comparisons: Vec<SelectiveComparison>,
    pub vandermonde_weight_ratio: f64,
}

fn eval_matvec_faults(
    n: usize,
    bits: u32,
    t_max: usize,
    heterogeneous_count: bool,
    adjacent: bool,
    shuffled: bool,
    fp32: bool,
    trials: usize,
    rng: &mut Rng,
) -> PlacementResult {
    let k0 = 1usize;
    let m = 2 * t_max;
    let f0 = build_dft_probes(n, m, k0);
    let f = if shuffled { shuffle_probe_cols(&f0, m, n, bits) } else { f0.clone() };
    let scale = 1.0 / (n as f64).sqrt();
    let a: Vec<f64> = (0..(n * n)).map(|_| rng.next_f64() * scale).collect();
    let fa = cmul_real_mat(&f, m, &a, n);

    let mut found = 0usize;
    let mut errs = Vec::with_capacity(trials);
    for _ in 0..trials {
        let b: Vec<f64> = (0..n).map(|_| rng.next_f64()).collect();
        let ref_v = matvec_f64(&a, &b, n);
        let ref_norm: f64 = ref_v.iter().map(|x| x * x).sum::<f64>().sqrt();
        let c = if fp32 { matvec_f32_as_f64(&a, &b, n) } else { ref_v.clone() };

        // If heterogeneous_count is true, actual faults s in 1..=t_max (unknown to decoder!)
        let s_true = if heterogeneous_count { 1 + rng.gen_range(t_max) } else { t_max };
        let mut rows = if adjacent {
            let r0 = rng.gen_range(n - s_true);
            (r0..(r0 + s_true)).collect::<Vec<_>>()
        } else {
            let mut chosen = Vec::with_capacity(s_true);
            while chosen.len() < s_true {
                let r = rng.gen_range(n);
                if !chosen.contains(&r) {
                    chosen.push(r);
                }
            }
            chosen.sort_unstable();
            chosen
        };
        rows.sort_unstable();

        let mut bad = c.clone();
        for &r in &rows {
            bad[r] += if rng.next_u64() % 2 == 0 { 25.0 } else { -25.0 };
        }
        let fc = cmul_real_vec(&f, m, n, &bad);
        let fab = cmul_real_vec(&fa, m, n, &b);
        let s: Vec<C64> = fc.iter().zip(fab.iter()).map(|(x, y)| x.sub(*y)).collect();

        let res_thresh = if fp32 { 1e-8 } else { 1e-18 };
        let fixes = decode_prony_blind(&s, &f0, n, t_max, res_thresh);
        let mut phys_locs: Vec<usize> = fixes
            .iter()
            .map(|&(sup, _)| if shuffled { bit_rev_n(sup, bits) } else { sup })
            .collect();
        phys_locs.sort_unstable();
        if phys_locs == rows {
            found += 1;
        }
        let mut fixed = bad;
        for (sup, amp) in fixes {
            let phys = if shuffled { bit_rev_n(sup, bits) } else { sup };
            fixed[phys] -= amp;
        }
        let d2: f64 = fixed.iter().zip(ref_v.iter()).map(|(x, y)| (x - y) * (x - y)).sum();
        errs.push(d2.sqrt() / ref_norm);
    }
    errs.sort_by(|x, y| x.partial_cmp(y).unwrap());
    let median_err = errs[errs.len() / 2];
    let worst_err = *errs.last().unwrap();
    let mode_str = if heterogeneous_count {
        "var(1..4)"
    } else if adjacent {
        "adjacent"
    } else {
        "random"
    };
    let label = format!(
        "N={:>4} t<={} {:<9} {} {}",
        n,
        t_max,
        mode_str,
        if fp32 { "fp32" } else { "f64 " },
        if shuffled { "shuffled  " } else { "unshuffled" }
    );
    PlacementResult {
        label,
        located_pct: 100.0 * found as f64 / trials as f64,
        median_err,
        worst_err,
    }
}

fn bench_selective_vs_uss(n: usize, bits: u32, ncol: usize, max_perrow: usize, rng: &mut Rng) -> SelectiveComparison {
    let t_max = 4usize;
    let m = 2 * t_max;
    let k0 = 1usize;
    let a: Vec<f64> = (0..(n * n)).map(|_| rng.next_f64()).collect();
    let b: Vec<f64> = (0..(n * n)).map(|_| rng.next_f64()).collect();

    let t0 = Instant::now();
    let ref_c = matmul_f64(&a, &b, n);
    let full_gemm_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let ref_norm: f64 = ref_c.iter().map(|x| x * x).sum::<f64>().sqrt();

    let mut c_corrupt = ref_c.clone();
    let mut bad_cols = Vec::with_capacity(ncol);
    while bad_cols.len() < ncol {
        let col = rng.gen_range(n);
        if !bad_cols.contains(&col) {
            bad_cols.push(col);
        }
    }
    for &col in &bad_cols {
        // Vary actual faults per column in 1..=max_perrow (blind decoder must infer s)
        let s_col = 1 + rng.gen_range(max_perrow);
        let mut rows = Vec::with_capacity(s_col);
        while rows.len() < s_col {
            let r = rng.gen_range(n);
            if !rows.contains(&r) {
                rows.push(r);
            }
        }
        for r in rows {
            c_corrupt[r * n + col] += if rng.next_u64() % 2 == 0 { 100.0 } else { -100.0 };
        }
    }

    // Fair Baseline: 2 random real probes + cache-friendly i-k-j recompute of detected bad columns
    let p_probe: Vec<f64> = (0..(2 * n)).map(|_| rng.next_f64()).collect();
    let ts0 = Instant::now();
    let pa = real_mat_mul(&p_probe, 2, &a, n);
    let pab = real_mat_mul(&pa, 2, &b, n);
    let pc = real_mat_mul(&p_probe, 2, &c_corrupt, n);
    let mut sel_out = c_corrupt.clone();
    let mut detected_cols = Vec::new();
    for j in 0..n {
        let d0 = (pc[j] - pab[j]).abs();
        let d1 = (pc[n + j] - pab[n + j]).abs();
        if d0.max(d1) > 1e-6 {
            detected_cols.push(j);
        }
    }
    for i in 0..n {
        for &j in &detected_cols {
            sel_out[i * n + j] = 0.0;
        }
    }
    for i in 0..n {
        for k in 0..n {
            let aik = a[i * n + k];
            for &j in &detected_cols {
                sel_out[i * n + j] += aik * b[k * n + j];
            }
        }
    }
    let selective_ms = ts0.elapsed().as_secs_f64() * 1000.0;
    let sel_err = sel_out
        .iter()
        .zip(ref_c.iter())
        .map(|(x, y)| (x - y) * (x - y))
        .sum::<f64>()
        .sqrt()
        / ref_norm;

    // USS-Freivalds (with bit-reversal shuffled DFT probes & blind rank decoder)
    let f0 = build_dft_probes(n, m, k0);
    let f = shuffle_probe_cols(&f0, m, n, bits);
    let tu0 = Instant::now();
    let fa = cmul_real_mat(&f, m, &a, n);
    let fab = cmul_real_mat(&fa, m, &b, n);
    let fc = cmul_real_mat(&f, m, &c_corrupt, n);
    let mut uss_out = c_corrupt.clone();
    for j in 0..n {
        let mut g = Vec::with_capacity(m);
        let mut energy = 0.0;
        for k in 0..m {
            let diff = fc[k * n + j].sub(fab[k * n + j]);
            energy += diff.norm2();
            g.push(diff);
        }
        if energy > 1e-12 {
            let fixes = decode_prony_blind(&g, &f0, n, t_max, 1e-16);
            for (sup, amp) in fixes {
                let phys = bit_rev_n(sup, bits);
                uss_out[phys * n + j] -= amp;
            }
        }
    }
    let uss_syndrome_plus_decode_ms = tu0.elapsed().as_secs_f64() * 1000.0;
    let uss_err = uss_out
        .iter()
        .zip(ref_c.iter())
        .map(|(x, y)| (x - y) * (x - y))
        .sum::<f64>()
        .sqrt()
        / ref_norm;

    SelectiveComparison {
        n,
        ncol,
        max_rows_per_col: max_perrow,
        full_gemm_ms,
        selective_ms,
        uss_syndrome_plus_decode_ms,
        selective_err: sel_err,
        uss_err,
    }
}

pub fn run_uss_freivalds_experiment() -> UssAuditReport {
    let mut rng = Rng::new(0xF4E1_2026);
    let mut placements = Vec::new();
    placements.push(eval_matvec_faults(256, 8, 4, false, true, false, true, 50, &mut rng));
    placements.push(eval_matvec_faults(256, 8, 4, false, true, true, true, 50, &mut rng));
    placements.push(eval_matvec_faults(256, 8, 4, false, false, true, true, 50, &mut rng));
    placements.push(eval_matvec_faults(256, 8, 4, true, false, true, true, 50, &mut rng));
    placements.push(eval_matvec_faults(1024, 10, 4, false, true, false, true, 40, &mut rng));
    placements.push(eval_matvec_faults(1024, 10, 4, false, true, true, true, 40, &mut rng));
    placements.push(eval_matvec_faults(1024, 10, 4, false, false, true, true, 40, &mut rng));
    placements.push(eval_matvec_faults(1024, 10, 4, true, false, true, true, 40, &mut rng));

    let comparisons = vec![
        bench_selective_vs_uss(256, 8, 16, 4, &mut rng),
        bench_selective_vs_uss(256, 8, 128, 4, &mut rng),
        bench_selective_vs_uss(512, 9, 16, 4, &mut rng),
        bench_selective_vs_uss(512, 9, 256, 4, &mut rng),
    ];

    UssAuditReport {
        placements,
        comparisons,
        vandermonde_weight_ratio: (256.0f64).powi(7),
    }
}
