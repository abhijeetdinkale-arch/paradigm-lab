mod br_ssc;
mod sbac;
mod uss_freivalds;

use std::time::Instant;

fn main() {
    println!("==================================================================");
    println!("  Paradigm Lab: Audit-Fixed Benchmarks (SBAC, BR-SSC, USS-Freivalds)");
    println!("==================================================================\n");

    let t0 = Instant::now();
    println!("[1/3] SBAC (Symplectic Braid-Attractor Computing) on S_5 (fixed central-diff Adam)...");
    let sb = sbac::run_sbac_experiment();
    println!(
        "  - Random-init Adam convergence: {}/{} seeds (params/token={})",
        sb.seeds_converged, sb.seeds_tested, sb.params_per_token
    );
    println!("  - Best trained L=16 sequence loss: {:.3e}", sb.train_seq_loss);
    println!(
        "  - Best trained SBAC Accuracy: L=16 -> {:.1}% | L=100,000 -> {:.1}% (drift: {:.3e})",
        sb.acc_len_16, sb.acc_len_100k, sb.max_drift_len_100k
    );

    println!("\n[2/3] BR-SSC (16 layers, d=49, N=128, 2.61x vs TMR 3x; blind T_MAX=15)...");
    let br = br_ssc::run_br_ssc_experiment();
    println!(
        "  - Trusted W_out MACs = {} vs Unprotected whole layer = {} MACs",
        br.trusted_wout_macs, br.unprotected_layer_macs
    );
    println!("  Burst faults (vs interleaved & blocked TMR):");
    for (t, unp, tmri, tmrb, ecc) in &br.burst_comparison {
        println!(
            "    t={:>2} -> Unp: {:.2e} | TMR(interleaved): {:.2e} | TMR(blocked): {:.2e} | BR-SSC: {:.2e}",
            t, unp, tmri, tmrb, ecc
        );
    }
    println!("  Random scattered faults (20-trial median, equal noise sigma on TMR & BR-SSC):");
    for (t, sig, tmrb, ecc) in &br.random_fault_stress {
        println!(
            "    t={:>2}, sigma={:.0e} -> TMR(blocked) med: {:.2e} | BR-SSC med: {:.2e}",
            t, sig, tmrb, ecc
        );
    }

    println!("\n[3/3] USS-Freivalds (Blind Prony + Bit-Reversal Shuffle + Fair i-k-j Selective Baseline)...");
    let uss = uss_freivalds::run_uss_freivalds_experiment();
    println!("  Placement / Conditioning Check:");
    for p in &uss.placements {
        println!(
            "    {} | located {:>5.1}% | median {:.2e} | worst {:.2e}",
            p.label, p.located_pct, p.median_err, p.worst_err
        );
    }
    println!("  2-Probe Selective Recompute (i-k-j) vs USS-Freivalds (t_max=4, variable 1..4 rows/col):");
    for c in &uss.comparisons {
        println!(
            "    N={:>4}, ncol={:>3}, max_rows={} -> Full: {:>6.2} ms | Selective: {:>6.2} ms (err {:.1e}) | USS: {:>6.2} ms (err {:.1e})",
            c.n, c.ncol, c.max_rows_per_col, c.full_gemm_ms, c.selective_ms, c.selective_err, c.uss_syndrome_plus_decode_ms, c.uss_err
        );
    }
    println!(
        "  Vandermonde RS-ABFT weight ratio (N=256, m=8): {:.3e}",
        uss.vandermonde_weight_ratio
    );

    println!("\nElapsed: {:.2}s", t0.elapsed().as_secs_f64());
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn br_ssc_recovers_12_burst_faults_across_16_layers() {
        let br = br_ssc::run_br_ssc_experiment();
        for (t, _unp, _tmri, _tmrb, ecc) in br.burst_comparison {
            assert!(ecc < 1e-12, "BR-SSC burst recovery failed at t={t}: {ecc}");
        }
    }

    #[test]
    fn uss_shuffled_fixes_adjacent_fp32_at_256_and_1024() {
        let uss = uss_freivalds::run_uss_freivalds_experiment();
        for p in &uss.placements {
            if p.label.contains("adjacent") && p.label.contains("shuffled") && !p.label.contains("unshuffled") {
                assert!(p.located_pct >= 98.0, "Shuffled adjacent failed: {} ({:.1}%)", p.label, p.located_pct);
            }
        }
    }
}
