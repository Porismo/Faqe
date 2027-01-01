//! Merged-half-step cached-exponential 2nd-order Strang-splitting 1D MPS TEBD dynamics.
//! See docs/algorithms/hamiltonian.md and https://github.com/Porismo/Perf-Canon.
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
/// Hamiltonians (`n <= 64`) with exact backward causal light-cone pruning (`U^dagger U = I`
/// outside the observable support cone) and single-norm observable evaluation.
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

    type GateLayer = Vec<(usize, [[C64; 4]; 4])>;
    enum Event {
        Layer(usize),
        Measure(usize),
    }

    let mut layers: Vec<GateLayer> = vec![even_half, even_full, odd_full];
    let mut events: Vec<Event> = Vec::new();

    let mut order: Vec<usize> = (0..times.len()).collect();
    order.sort_by(|&a, &b| times[a].total_cmp(&times[b]));
    let mut cur_t = 0.0;

    for i in order {
        let target_t = times[i];
        let mut rem = target_t - cur_t;
        // Count full dt steps so we can merge interior even_half layers (33% fewer SVDs!).
        let full_steps = ((rem + 1e-12) / dt).floor() as usize;
        if full_steps > 0 {
            events.push(Event::Layer(0));
            for step in 0..full_steps {
                events.push(Event::Layer(2));
                if step + 1 < full_steps {
                    events.push(Event::Layer(1));
                } else {
                    events.push(Event::Layer(0));
                }
            }
            rem = (rem - (full_steps as f64) * dt).max(0.0);
        }
        if rem > 1e-12 {
            let rem_eh = layers.len();
            layers.push(build_cached_gates(
                &bond_hs,
                (0..(n - 1)).step_by(2),
                0.5 * rem,
            ));
            let rem_of = layers.len();
            layers.push(build_cached_gates(&bond_hs, (1..(n - 1)).step_by(2), rem));
            events.push(Event::Layer(rem_eh));
            events.push(Event::Layer(rem_of));
            events.push(Event::Layer(rem_eh));
        }
        cur_t = target_t;
        events.push(Event::Measure(i));
    }

    // Exact backward causal light-cone (Tier 0 dissolution): any 2-qubit gate whose sites
    // never touch the backward support of any future observable cancels identically (`U^H U = I`).
    let mut obs_mask = [0u64; 2];
    for (_, p) in obs {
        obs_mask[0] |= p.x[0] | p.z[0];
        obs_mask[1] |= p.x[1] | p.z[1];
    }
    let bit_set = |mask: &[u64; 2], q: usize| -> bool { (mask[q >> 6] >> (q & 63)) & 1 != 0 };
    let set_bit = |mask: &mut [u64; 2], q: usize| {
        mask[q >> 6] |= 1u64 << (q & 63);
    };

    let mut active_bonds: Vec<Vec<bool>> = vec![Vec::new(); events.len()];
    let mut support = [0u64; 2];
    for idx in (0..events.len()).rev() {
        match events[idx] {
            Event::Measure(_) => {
                support[0] |= obs_mask[0];
                support[1] |= obs_mask[1];
            }
            Event::Layer(lid) => {
                let layer = &layers[lid];
                let mut flags = vec![false; layer.len()];
                let mut next_support = support;
                for (g_idx, &(b, _)) in layer.iter().enumerate() {
                    if bit_set(&support, b) || bit_set(&support, b + 1) {
                        flags[g_idx] = true;
                        set_bit(&mut next_support, b);
                        set_bit(&mut next_support, b + 1);
                    }
                }
                support = next_support;
                active_bonds[idx] = flags;
            }
        }
    }

    let mut values = vec![0.0; times.len()];
    for (idx, ev) in events.iter().enumerate() {
        match *ev {
            Event::Layer(lid) => {
                let layer = &layers[lid];
                let flags = &active_bonds[idx];
                for (g_idx, &(b, u)) in layer.iter().enumerate() {
                    if flags[g_idx] {
                        mps.apply_adjacent_2q(b, u);
                    }
                }
            }
            Event::Measure(t_idx) => {
                values[t_idx] = mps.expectation_sum(obs);
            }
        }
    }

    let l1_obs: f64 = obs.iter().map(|(c, _)| c.abs()).sum();
    let err = 2.0 * l1_obs * mps.discarded_weight.sqrt();
    (values, err)
}
