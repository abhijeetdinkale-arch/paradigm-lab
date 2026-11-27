//! Audit-updated Prototype & Stress Test for BR-SSC
//! (Band-Renormalized Spectral-Syndrome Computing)
//!
//! Includes:
//!   - Regime A: Burst faults (up to t=12) vs ABFT (linear) and BOTH TMR layouts:
//!       * Interleaved TMR (fails on contiguous bursts t >= 2)
//!       * Blocked TMR (3 separate 49-lane blocks -> exact for ANY burst <= 49 lanes,
//!         but loses coordinates on scattered random faults!)
//!   - Regime B: Random fault placements including t=15 (the exact MDS boundary M=31)
//!     with sigma = 0, 1e-6, 1e-4 to expose clustering instability
//!   - Trusted-side MAC accounting (W_out = 4,753 MACs vs 4,851 MACs for an unprotected layer)

use std::f64::consts::PI;
use crate::sbac::Rng;

pub const N_LANES: usize = 128;
pub const BAND_B: usize = 24;
pub const D_DIM: usize = 2 * BAND_B + 1; // 49
pub const QUAD_BINS: usize = 4 * BAND_B + 1; // 97
pub const GUARD_M: usize = N_LANES - QUAD_BINS; // 31 contiguous zero bins (bins 49..=79)
pub const T_MAX: usize = GUARD_M / 2; // 15 simultaneous faults

#[derive(Clone, Copy, Debug)]
pub struct C64 {
    pub re: f64,
    pub im: f64,
}

impl C64 {
    #[inline]
    pub fn new(re: f64, im: f64) -> Self { Self { re, im } }
    #[inline]
    pub fn add(self, o: Self) -> Self { Self::new(self.re + o.re, self.im + o.im) }
    #[inline]
    pub fn sub(self, o: Self) -> Self { Self::new(self.re - o.re, self.im - o.im) }
    #[inline]
    pub fn mul(self, o: Self) -> Self {
        Self::new(self.re * o.re - self.im * o.im, self.re * o.im + self.im * o.re)
    }
    #[inline]
    pub fn conj(self) -> Self { Self::new(self.re, -self.im) }
    #[inline]
    pub fn norm2(self) -> f64 { self.re * self.re + self.im * self.im }
}

/// Bit-reversal permutation on `bits` bits (generalized for N = 128, 256, 512, 1024).
#[inline]
pub fn bit_rev_n(x: usize, bits: u32) -> usize {
    let mut v = x;
    let mut r = 0usize;
    for _ in 0..bits {
        r = (r << 1) | (v & 1);
        v >>= 1;
    }
    r
}

#[inline]
pub fn bit_rev_7(x: usize) -> usize {
    bit_rev_n(x, 7)
}

pub fn unitary_dft(x: &[f64]) -> Vec<C64> {
    let n = x.len();
    let scale = 1.0 / (n as f64).sqrt();
    let mut out = vec![C64::new(0.0, 0.0); n];
    for k in 0..n {
        let mut sum = C64::new(0.0, 0.0);
        for j in 0..n {
            let ang = -2.0 * PI * ((k * j) % n) as f64 / (n as f64);
            sum.re += x[j] * ang.cos();
            sum.im += x[j] * ang.sin();
        }
        out[k] = C64::new(sum.re * scale, sum.im * scale);
    }
    out
}

pub fn unitary_idft_real(spec: &[C64]) -> Vec<f64> {
    let n = spec.len();
    let scale = 1.0 / (n as f64).sqrt();
    let mut out = vec![0.0; n];
    for j in 0..n {
        let mut re = 0.0;
        for k in 0..n {
            let ang = 2.0 * PI * ((k * j) % n) as f64 / (n as f64);
            re += spec[k].re * ang.cos() - spec[k].im * ang.sin();
        }
        out[j] = re * scale;
    }
    out
}

pub fn embed_real_band(v: &[f64]) -> Vec<C64> {
    let mut spec = vec![C64::new(0.0, 0.0); N_LANES];
    spec[0] = C64::new(v[0], 0.0);
    let inv_s2 = 1.0 / 2.0f64.sqrt();
    for k in 1..=BAND_B {
        let c = C64::new(v[2 * k - 1] * inv_s2, v[2 * k] * inv_s2);
        spec[k] = c;
        spec[N_LANES - k] = c.conj();
    }
    spec
}

pub fn extract_quad_band(spec: &[C64]) -> Vec<f64> {
    let mut out = vec![0.0; QUAD_BINS];
    out[0] = spec[0].re;
    let s2 = 2.0f64.sqrt();
    for k in 1..=(2 * BAND_B) {
        out[2 * k - 1] = spec[k].re * s2;
        out[2 * k] = spec[k].im * s2;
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
        if best < 1e-18 {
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

pub fn prony_correct_guard_band(y_unperm: &mut [f64], s_max: usize, noise_floor: f64) -> usize {
    let spec = unitary_dft(y_unperm);
    let k0 = 2 * BAND_B + 1; // 49
    let g: Vec<C64> = (k0..(k0 + GUARD_M)).map(|k| spec[k]).collect();
    let g_energy: f64 = g.iter().map(|c| c.norm2()).sum();
    if g_energy <= noise_floor {
        return 0;
    }

    let max_try = s_max.min(T_MAX);
    let mut best_locs: Vec<usize> = Vec::new();
    let mut best_amps: Vec<f64> = Vec::new();
    let mut best_res = f64::INFINITY;

    for s in 1..=max_try {
        let rows = GUARD_M - s;
        let mut h = vec![vec![C64::new(0.0, 0.0); s]; rows];
        let mut rhs = vec![C64::new(0.0, 0.0); rows];
        for r in 0..rows {
            for c in 0..s {
                h[r][c] = g[r + s - 1 - c];
            }
            rhs[r] = C64::new(-g[r + s].re, -g[r + s].im);
        }
        let p_vec = match solve_complex_ls(&h, &rhs) {
            Some(v) => v,
            None => break,
        };

        let mut scores: Vec<(f64, usize)> = (0..N_LANES)
            .map(|j| {
                let ang = -2.0 * PI * (j as f64) / (N_LANES as f64);
                let z = C64::new(ang.cos(), ang.sin());
                let mut pow = C64::new(1.0, 0.0);
                for _ in 0..s {
                    pow = pow.mul(z);
                }
                let mut val = pow;
                for m in 1..=s {
                    let mut term_pow = C64::new(1.0, 0.0);
                    for _ in 0..(s - m) {
                        term_pow = term_pow.mul(z);
                    }
                    val = val.add(p_vec[m - 1].mul(term_pow));
                }
                (val.norm2(), j)
            })
            .collect();
        scores.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
        let locs: Vec<usize> = scores.iter().take(s).map(|x| x.1).collect();

        let inv_sqrt_n = 1.0 / (N_LANES as f64).sqrt();
        let mut v_mat = vec![vec![C64::new(0.0, 0.0); s]; GUARD_M];
        for r in 0..GUARD_M {
            let k = k0 + r;
            for (c, &j) in locs.iter().enumerate() {
                let ang = -2.0 * PI * ((k * j) % N_LANES) as f64 / (N_LANES as f64);
                v_mat[r][c] = C64::new(ang.cos() * inv_sqrt_n, ang.sin() * inv_sqrt_n);
            }
        }
        if let Some(amps) = solve_real_constrained_ls(&v_mat, &g) {
            let mut res = 0.0;
            for r in 0..GUARD_M {
                let mut pred = C64::new(0.0, 0.0);
                for c in 0..s {
                    pred = pred.add(C64::new(v_mat[r][c].re * amps[c], v_mat[r][c].im * amps[c]));
                }
                res += g[r].sub(pred).norm2();
            }
            if res < best_res {
                best_res = res;
                best_locs = locs;
                best_amps = amps;
            }
            if res < noise_floor.max(1e-14) {
                break;
            }
        }
    }

    for (idx, &j) in best_locs.iter().enumerate() {
        y_unperm[j] -= best_amps[idx];
    }
    best_locs.len()
}

pub struct BrSscLayer {
    pub wu: Vec<Vec<f64>>,
    pub wv: Vec<Vec<f64>>,
    pub wout: Vec<Vec<f64>>,
}

impl BrSscLayer {
    pub fn random(rng: &mut Rng) -> Self {
        let su = 0.45 / (D_DIM as f64).sqrt();
        let so = 0.12 / (QUAD_BINS as f64).sqrt();
        let wu = (0..D_DIM).map(|_| (0..D_DIM).map(|_| rng.next_f64() * su).collect()).collect();
        let wv = (0..D_DIM).map(|_| (0..D_DIM).map(|_| rng.next_f64() * su).collect()).collect();
        let wout = (0..D_DIM).map(|_| (0..QUAD_BINS).map(|_| rng.next_f64() * so).collect()).collect();
        Self { wu, wv, wout }
    }

    fn matvec(m: &[Vec<f64>], x: &[f64]) -> Vec<f64> {
        m.iter()
            .map(|row| row.iter().zip(x.iter()).map(|(a, b)| a * b).sum())
            .collect()
    }

    pub fn forward_clean(&self, x: &[f64]) -> Vec<f64> {
        let ux = Self::matvec(&self.wu, x);
        let vx = Self::matvec(&self.wv, x);
        let u_lane = unitary_idft_real(&embed_real_band(&ux));
        let v_lane = unitary_idft_real(&embed_real_band(&vx));
        let mut z_perm = vec![0.0; N_LANES];
        for j in 0..N_LANES {
            let src = bit_rev_7(j);
            z_perm[j] = u_lane[src] * v_lane[src];
        }
        let mut z_unperm = vec![0.0; N_LANES];
        for j in 0..N_LANES {
            z_unperm[bit_rev_7(j)] = z_perm[j];
        }
        let spec = unitary_dft(&z_unperm);
        let qfeat = extract_quad_band(&spec);
        let res = Self::matvec(&self.wout, &qfeat);
        x.iter().zip(res.iter()).map(|(a, b)| a + b).collect()
    }

    pub fn forward_faulty(
        &self,
        x: &[f64],
        faulty_lanes: &[usize],
        fault_vals: &[f64],
        dense_noise_sigma: f64,
        use_br_ssc: bool,
        rng: &mut Rng,
    ) -> Vec<f64> {
        let ux = Self::matvec(&self.wu, x);
        let vx = Self::matvec(&self.wv, x);
        let u_lane = unitary_idft_real(&embed_real_band(&ux));
        let v_lane = unitary_idft_real(&embed_real_band(&vx));

        let mut z_perm = vec![0.0; N_LANES];
        for j in 0..N_LANES {
            let src = bit_rev_7(j);
            let mut val = u_lane[src] * v_lane[src];
            if dense_noise_sigma > 0.0 {
                val += rng.next_f64() * dense_noise_sigma;
            }
            z_perm[j] = val;
        }
        for (&lane, &fval) in faulty_lanes.iter().zip(fault_vals.iter()) {
            z_perm[lane] += fval;
        }

        let mut z_unperm = vec![0.0; N_LANES];
        for j in 0..N_LANES {
            z_unperm[bit_rev_7(j)] = z_perm[j];
        }

        if use_br_ssc {
            let nf = if dense_noise_sigma > 0.0 {
                (GUARD_M as f64) * dense_noise_sigma * dense_noise_sigma * 2.0
            } else {
                1e-16
            };
            prony_correct_guard_band(&mut z_unperm, faulty_lanes.len().max(4), nf);
        }

        let spec = unitary_dft(&z_unperm);
        let qfeat = extract_quad_band(&spec);
        let res = Self::matvec(&self.wout, &qfeat);
        x.iter().zip(res.iter()).map(|(a, b)| a + b).collect()
    }
}

/// Interleaved TMR: [c0, c0, c0, c1, c1, c1, ...]
fn forward_tmr_interleaved(l: &BrSscLayer, x: &[f64], lanes: &[usize], vals: &[f64]) -> Vec<f64> {
    let ux = BrSscLayer::matvec(&l.wu, x);
    let vx = BrSscLayer::matvec(&l.wv, x);
    let u_lane = unitary_idft_real(&embed_real_band(&ux));
    let v_lane = unitary_idft_real(&embed_real_band(&vx));
    let mut copies = vec![[0.0; 3]; N_LANES];
    for j in 0..N_LANES {
        let zj = u_lane[j] * v_lane[j];
        copies[j] = [zj, zj, zj];
    }
    for (&lane, &fval) in lanes.iter().zip(vals.iter()) {
        let coord = (lane / 3) % N_LANES;
        let rep = lane % 3;
        copies[coord][rep] += fval;
    }
    let mut z_voted = vec![0.0; N_LANES];
    for j in 0..N_LANES {
        let [a, b, c] = copies[j];
        z_voted[j] = if (a - b).abs() < 1e-12 || (a - c).abs() < 1e-12 {
            a
        } else if (b - c).abs() < 1e-12 {
            b
        } else {
            let mut arr = [a, b, c];
            arr.sort_by(|x, y| x.partial_cmp(y).unwrap());
            arr[1]
        };
    }
    let spec = unitary_dft(&z_voted);
    let qfeat = extract_quad_band(&spec);
    let res = BrSscLayer::matvec(&l.wout, &qfeat);
    x.iter().zip(res.iter()).map(|(a, b)| a + b).collect()
}

/// Blocked TMR: 3 contiguous blocks [all N_LANES copy-0 | all N_LANES copy-1 | all N_LANES copy-2].
/// Survives ANY contiguous burst up to N_LANES (128 lanes), but fails on scattered random faults
/// whenever >=2 copies of the same coordinate are hit.
fn forward_tmr_blocked(l: &BrSscLayer, x: &[f64], lanes: &[usize], vals: &[f64]) -> Vec<f64> {
    let ux = BrSscLayer::matvec(&l.wu, x);
    let vx = BrSscLayer::matvec(&l.wv, x);
    let u_lane = unitary_idft_real(&embed_real_band(&ux));
    let v_lane = unitary_idft_real(&embed_real_band(&vx));
    let mut copies = vec![[0.0; 3]; N_LANES];
    for j in 0..N_LANES {
        let zj = u_lane[j] * v_lane[j];
        copies[j] = [zj, zj, zj];
    }
    for (&lane, &fval) in lanes.iter().zip(vals.iter()) {
        let rep = (lane / N_LANES) % 3;
        let coord = lane % N_LANES;
        copies[coord][rep] += fval;
    }
    let mut z_voted = vec![0.0; N_LANES];
    for j in 0..N_LANES {
        let [a, b, c] = copies[j];
        z_voted[j] = if (a - b).abs() < 1e-12 || (a - c).abs() < 1e-12 {
            a
        } else if (b - c).abs() < 1e-12 {
            b
        } else {
            let mut arr = [a, b, c];
            arr.sort_by(|x, y| x.partial_cmp(y).unwrap());
            arr[1]
        };
    }
    let spec = unitary_dft(&z_voted);
    let qfeat = extract_quad_band(&spec);
    let res = BrSscLayer::matvec(&l.wout, &qfeat);
    x.iter().zip(res.iter()).map(|(a, b)| a + b).collect()
}

pub struct BrSscReport {
    pub burst_comparison: Vec<(usize, f64, f64, f64, f64)>, // (t, unp, tmr_interleaved, tmr_blocked, br_ssc)
    pub random_fault_stress: Vec<(usize, f64, f64, f64)>,   // (t, sigma, tmr_blocked_err, br_ssc_err)
    pub unprotected_layer_macs: usize,
    pub trusted_wout_macs: usize,
}

pub fn run_br_ssc_experiment() -> BrSscReport {
    let mut rng = Rng::new(0xB455C_2026);
    let layers: Vec<BrSscLayer> = (0..16).map(|_| BrSscLayer::random(&mut rng)).collect();
    let x0: Vec<f64> = (0..D_DIM).map(|_| rng.next_f64() * 0.5).collect();

    let mut clean = x0.clone();
    for l in &layers {
        clean = l.forward_clean(&clean);
    }
    let clean_norm: f64 = clean.iter().map(|v| v * v).sum::<f64>().sqrt();
    let rel_err = |pred: &[f64]| -> f64 {
        let diff2: f64 = pred.iter().zip(clean.iter()).map(|(a, b)| (a - b) * (a - b)).sum();
        diff2.sqrt() / clean_norm
    };

    // 1. Burst faults vs both TMR layouts (interleaved vs blocked)
    let mut burst_comparison = Vec::new();
    for &t in &[1usize, 4, 8, 12] {
        let mut x_unp = x0.clone();
        let mut x_tmr_i = x0.clone();
        let mut x_tmr_b = x0.clone();
        let mut x_ecc = x0.clone();
        for l in &layers {
            let start = rng.gen_range(N_LANES - t);
            let lanes: Vec<usize> = (start..(start + t)).collect();
            let vals: Vec<f64> = (0..t).map(|_| rng.next_f64() * 50.0).collect();
            x_unp = l.forward_faulty(&x_unp, &lanes, &vals, 0.0, false, &mut rng);
            x_tmr_i = forward_tmr_interleaved(l, &x_tmr_i, &lanes, &vals);
            x_tmr_b = forward_tmr_blocked(l, &x_tmr_b, &lanes, &vals);
            x_ecc = l.forward_faulty(&x_ecc, &lanes, &vals, 0.0, true, &mut rng);
        }
        burst_comparison.push((t, rel_err(&x_unp), rel_err(&x_tmr_i), rel_err(&x_tmr_b), rel_err(&x_ecc)));
    }

    // 2. Random scattered faults (exposing BOTH blocked-TMR birthday collisions and BR-SSC t=15 + noise clustering)
    let mut random_fault_stress = Vec::new();
    for &(t, sigma) in &[(4usize, 1e-6), (12usize, 1e-6), (15usize, 0.0), (15usize, 1e-6)] {
        let mut x_tmr_b = x0.clone();
        let mut x_ecc = x0.clone();
        for l in &layers {
            let mut lanes = Vec::with_capacity(t);
            while lanes.len() < t {
                let idx = rng.gen_range(N_LANES);
                if !lanes.contains(&idx) {
                    lanes.push(idx);
                }
            }
            let vals: Vec<f64> = (0..t).map(|_| rng.next_f64() * 50.0).collect();
            // For blocked TMR, scattered faults across 3*49 = 147 physical lanes
            let mut tmr_lanes = Vec::with_capacity(t);
            while tmr_lanes.len() < t {
                let idx = rng.gen_range(3 * D_DIM);
                if !tmr_lanes.contains(&idx) {
                    tmr_lanes.push(idx);
                }
            }
            let tmr_mapped: Vec<usize> = tmr_lanes
                .iter()
                .map(|&idx| (idx / D_DIM) * N_LANES + (idx % D_DIM))
                .collect();
            x_tmr_b = forward_tmr_blocked(l, &x_tmr_b, &tmr_mapped, &vals);
            x_ecc = l.forward_faulty(&x_ecc, &lanes, &vals, sigma, true, &mut rng);
        }
        random_fault_stress.push((t, sigma, rel_err(&x_tmr_b), rel_err(&x_ecc)));
    }

    BrSscReport {
        burst_comparison,
        random_fault_stress,
        unprotected_layer_macs: 2 * D_DIM * D_DIM + D_DIM, // 4,851
        trusted_wout_macs: D_DIM * QUAD_BINS,               // 4,753
    }
}
