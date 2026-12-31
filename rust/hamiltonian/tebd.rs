//! Merged-half-step cached-exponential 2nd-order Strang-splitting 1D MPS TEBD dynamics.
//! See docs/algorithms/hamiltonian.md and docs/performance-doctrine.md.
use super::{single_pauli_2x2, Local1D, C64};
use crate::circuit_engine::{Mps, PauliBits};
use nalgebra::DMatrix;

fn expm_hermitian_4x4(h: [[C64; 4]; 4], dt: f64) -> [[C64; 4]; 4] {
    let mut big = DMatrix::<f64>::zeros(8, 8);
    for r in 0..4 {
        for c in 0..4 {
            big[(r, c)] = h[r][c].re;
            big[(4 + r, 4 + c)] = h[r][c].re;
            big[(r, 4 + c)] = -h[r][c].im;
            big[(4 + r, c)] = h[r][c].im;
        }
    }
    let eig = big.symmetric_eigen();
    let mut exp_big = DMatrix::<f64>::zeros(8, 8);
    for k in 0..8 {
        let lam = eig.eigenvalues[k];
        let (s, c) = (-lam * dt).sin_cos();
        let v = eig.eigenvectors.column(k);
        for r in 0..4 {
            let vr = v[r];
            let vi = v[4 + r];
            let ur = c * vr - s * vi;
            let ui = s * vr + c * vi;
            for col in 0..4 {
                let wr = v[col];
                let wi = v[4 + col];
                exp_big[(r, col)] += 0.5 * (ur * wr + ui * wi);
                exp_big[(4 + r, col)] += 0.5 * (ui * wr - ur * wi);
            }
        }
    }
    let mut out = [[C64::new(0.0, 0.0); 4]; 4];
    for r in 0..4 {
        for c in 0..4 {
            out[r][c] = C64::new(exp_big[(r, c)], exp_big[(4 + r, c)]);
        }
    }
    out
}

fn mat4_eq(a: &[[C64; 4]; 4], b: &[[C64; 4]; 4]) -> bool {
    for r in 0..4 {
        for c in 0..4 {
            if (a[r][c] - b[r][c]).norm_sqr() > 1e-26 {
                return false;
            }
        }
    }
    true
}

fn build_cached_gates(
    bond_hs: &[[[C64; 4]; 4]],
    indices: impl Iterator<Item = usize>,
    dt: f64,
) -> Vec<(usize, [[C64; 4]; 4])> {
    type Mat4 = [[C64; 4]; 4];
    let mut cache: Vec<(Mat4, Mat4)> = Vec::new();
    let mut out = Vec::new();
    for i in indices {
        let h = bond_hs[i];
        let u = if let Some(&(_, cached_u)) = cache.iter().find(|(ch, _)| mat4_eq(ch, &h)) {
            cached_u
        } else {
            let computed = expm_hermitian_4x4(h, dt);
            cache.push((h, computed));
            computed
        };
        out.push((i, u));
    }
    out
}

/// Merged-half-step cached-expm 2nd-order Strang TEBD dynamics on 1D nearest-neighbor
/// Hamiltonians (`n <= 64`): merges interior `even_half * even_half -> even_full` (cutting
/// SVD count by 33% at identical precision) and evaluates observables with a single norm pass.
pub(super) fn tebd_dynamics(
    local: &Local1D,
    times: &[f64],
    obs: &[(f64, PauliBits)],
    init: &[u8],
    max_bond: usize,
    dt: f64,
) -> (Vec<f64>, f64) {
    let n = local.n;
    let mut mps = Mps::product_zero(n, max_bond);
    let x_mat = single_pauli_2x2(true, false);
    for (q, &b) in init.iter().enumerate() {
        if b == 1 {
            mps.apply_1q(q, x_mat);
        }
    }
    let bond_hs: Vec<[[C64; 4]; 4]> = (0..(n - 1)).map(|i| local.bond_matrix_4x4(i)).collect();
    let even_half = build_cached_gates(&bond_hs, (0..(n - 1)).step_by(2), 0.5 * dt);
    let even_full = build_cached_gates(&bond_hs, (0..(n - 1)).step_by(2), dt);
    let odd_full = build_cached_gates(&bond_hs, (1..(n - 1)).step_by(2), dt);

    let mut order: Vec<usize> = (0..times.len()).collect();
    order.sort_by(|&a, &b| times[a].total_cmp(&times[b]));
    let mut values = vec![0.0; times.len()];
    let mut cur_t = 0.0;

    for i in order {
        let target_t = times[i];
        let mut rem = target_t - cur_t;
        // Count full dt steps so we can merge interior even_half layers (33% fewer SVDs!).
        let full_steps = ((rem + 1e-12) / dt).floor() as usize;
        if full_steps > 0 {
            for &(b, u) in &even_half {
                mps.apply_adjacent_2q(b, u);
            }
            for step in 0..full_steps {
                for &(b, u) in &odd_full {
                    mps.apply_adjacent_2q(b, u);
                }
                if step + 1 < full_steps {
                    for &(b, u) in &even_full {
                        mps.apply_adjacent_2q(b, u);
                    }
                } else {
                    for &(b, u) in &even_half {
                        mps.apply_adjacent_2q(b, u);
                    }
                }
            }
            rem = (rem - (full_steps as f64) * dt).max(0.0);
        }
        if rem > 1e-12 {
            let rem_eh = build_cached_gates(&bond_hs, (0..(n - 1)).step_by(2), 0.5 * rem);
            let rem_of = build_cached_gates(&bond_hs, (1..(n - 1)).step_by(2), rem);
            for &(b, u) in &rem_eh {
                mps.apply_adjacent_2q(b, u);
            }
            for &(b, u) in &rem_of {
                mps.apply_adjacent_2q(b, u);
            }
            for &(b, u) in &rem_eh {
                mps.apply_adjacent_2q(b, u);
            }
        }
        cur_t = target_t;
        values[i] = mps.expectation_sum(obs);
    }
    let l1_obs: f64 = obs.iter().map(|(c, _)| c.abs()).sum();
    let err = 2.0 * l1_obs * mps.discarded_weight.sqrt();
    (values, err)
}
