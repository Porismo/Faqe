//! Preallocated, warm-start Olsen (1990) orthogonalized thick-restart Davidson eigensolver
//! shared by `nitrogen` selected CI (`rust/chemistry.rs`) and general 64-orbital FCI / HCI
//! (`rust/chemistry/fci.rs`, `rust/chemistry/hci.rs`).
//! See docs/algorithms/chemistry.md and https://github.com/Porismo/Perf-Canon.
use nalgebra::DMatrix;

#[derive(Copy, Clone)]
pub(crate) struct DavidsonOpts {
    pub(crate) max_sub: usize,
    pub(crate) max_iter: usize,
    pub(crate) tol: f64,
    pub(crate) shift_floor: f64,
    /// When true and `warm_start` is `None`, initialize from index `0` (Hartree-Fock reference);
    /// otherwise initialize from the lowest diagonal entry.
    pub(crate) init_zero: bool,
}

impl Default for DavidsonOpts {
    fn default() -> Self {
        Self {
            max_sub: 20,
            max_iter: 160,
            tol: 1e-8,
            shift_floor: 0.05,
            init_zero: false,
        }
    }
}

#[inline]
pub(crate) fn dot_f64(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(&x, &y)| x * y).sum()
}

#[inline]
fn axpy_f64(dst: &mut [f64], alpha: f64, src: &[f64]) {
    for (d, &s) in dst.iter_mut().zip(src) {
        *d += alpha * s;
    }
}

/// Matrix-free restarted Davidson with Olsen (1990) exact orthogonalized Newton correction
/// (`t = D^{-1}(-r + (<c, D^{-1}r>/<c, D^{-1}c>) c)`), lazy subspace growth (avoiding
/// upfront page faults when converging in few iterations), thick restart keeping the lowest
/// 2 Ritz pairs, and optional warm-start vector.
pub(crate) fn davidson_solve(
    m: usize,
    diag: &[f64],
    warm_start: Option<&[f64]>,
    opts: DavidsonOpts,
    mut apply: impl FnMut(&[f64], &mut [f64]),
) -> (f64, Vec<f64>, bool) {
    let max_sub = opts.max_sub.min(m).max(1);
    let mut basis: Vec<Vec<f64>> = Vec::with_capacity(max_sub);
    let mut images: Vec<Vec<f64>> = Vec::with_capacity(max_sub);
    let mut trial = vec![0.0; m];
    let mut ritz = vec![0.0; m];
    let mut res = vec![0.0; m];
    let mut restart_b: Vec<Vec<f64>> = Vec::new();
    let mut restart_i: Vec<Vec<f64>> = Vec::new();
    let mut order: Vec<usize> = Vec::with_capacity(max_sub);
    let mut h_sub = DMatrix::<f64>::zeros(max_sub, max_sub);

    let init_idx = if opts.init_zero {
        0
    } else {
        diag.iter()
            .enumerate()
            .min_by(|a, b| a.1.total_cmp(b.1))
            .map(|(i, _)| i)
            .unwrap_or(0)
    };

    if let Some(ws) = warm_start {
        let len = ws.len().min(m);
        trial[..len].copy_from_slice(&ws[..len]);
        let nrm = dot_f64(&trial, &trial).sqrt();
        if nrm > 1e-12 {
            let inv = 1.0 / nrm;
            for v in &mut trial {
                *v *= inv;
            }
        } else {
            trial.fill(0.0);
            trial[init_idx] = 1.0;
        }
    } else {
        trial[init_idx] = 1.0;
    }

    let tol2 = opts.tol * opts.tol;
    let inv_floor = 1.0 / opts.shift_floor;
    let mut sub_k = 0usize;
    let mut last_e = diag[init_idx];

    for _iter in 0..opts.max_iter {
        for _ in 0..2 {
            for b in &basis[..sub_k] {
                let p = dot_f64(&trial, b);
                axpy_f64(&mut trial, -p, b);
            }
        }
        let nrm = dot_f64(&trial, &trial).sqrt();
        if nrm <= 1e-14 {
            return (last_e, ritz, true);
        }
        let inv_nrm = 1.0 / nrm;
        if sub_k == basis.len() {
            basis.push(vec![0.0; m]);
            images.push(vec![0.0; m]);
        }
        for (dst, &src) in basis[sub_k].iter_mut().zip(&trial) {
            *dst = src * inv_nrm;
        }
        apply(&basis[sub_k], &mut images[sub_k]);

        for r in 0..=sub_k {
            let d = dot_f64(&basis[r], &images[sub_k]);
            h_sub[(sub_k, r)] = d;
            h_sub[(r, sub_k)] = d;
        }
        let cur_dim = sub_k + 1;
        let eig = h_sub
            .view((0, 0), (cur_dim, cur_dim))
            .into_owned()
            .symmetric_eigen();
        let (idx, e) = eig.eigenvalues.argmin();

        ritz.fill(0.0);
        res.fill(0.0);
        for i in 0..cur_dim {
            let c = eig.eigenvectors[(i, idx)];
            axpy_f64(&mut ritz, c, &basis[i]);
            axpy_f64(&mut res, c, &images[i]);
        }
        let mut res_norm2 = 0.0;
        for (rs, &rx) in res.iter_mut().zip(&ritz) {
            let r_val = *rs - e * rx;
            *rs = r_val;
            res_norm2 += r_val * r_val;
        }
        last_e = e;
        if res_norm2 < tol2 {
            return (last_e, ritz, true);
        }

        if cur_dim == max_sub {
            // Thick restart keeping lowest 2 Ritz vectors when available.
            let keep = if cur_dim >= 2 { 2 } else { 1 };
            if restart_b.len() < keep {
                restart_b.resize_with(keep, || vec![0.0; m]);
                restart_i.resize_with(keep, || vec![0.0; m]);
            }
            order.clear();
            order.extend(0..cur_dim);
            order.sort_by(|&a, &b| eig.eigenvalues[a].total_cmp(&eig.eigenvalues[b]));
            for (slot, &ev_idx) in order[..keep].iter().enumerate() {
                restart_b[slot].fill(0.0);
                restart_i[slot].fill(0.0);
                for j in 0..cur_dim {
                    let c = eig.eigenvectors[(j, ev_idx)];
                    axpy_f64(&mut restart_b[slot], c, &basis[j]);
                    axpy_f64(&mut restart_i[slot], c, &images[j]);
                }
            }
            for slot in 0..keep {
                basis[slot].copy_from_slice(&restart_b[slot]);
                images[slot].copy_from_slice(&restart_i[slot]);
            }
            for r in 0..keep {
                for c_col in 0..=r {
                    let d = dot_f64(&basis[r], &images[c_col]);
                    h_sub[(r, c_col)] = d;
                    h_sub[(c_col, r)] = d;
                }
            }
            sub_k = keep;
        } else {
            sub_k = cur_dim;
        }

        // Olsen (1990) exact orthogonalized Newton correction:
        // t_i = (-r_i + alpha * c_i) / d_i, where alpha = <c, D^{-1} r> / <c, D^{-1} c>.
        let mut num = 0.0;
        let mut den = 0.0;
        for i in 0..m {
            let d_raw = diag[i] - e;
            let inv_d = if d_raw.abs() < opts.shift_floor {
                if d_raw >= 0.0 {
                    inv_floor
                } else {
                    -inv_floor
                }
            } else {
                1.0 / d_raw
            };
            let ci = ritz[i];
            num += ci * res[i] * inv_d;
            den += ci * ci * inv_d;
            trial[i] = inv_d;
        }
        let alpha = if den.abs() > 1e-14 { num / den } else { 0.0 };
        for i in 0..m {
            let inv_d = trial[i];
            trial[i] = (-res[i] + alpha * ritz[i]) * inv_d;
        }
    }
    (last_e, ritz, false)
}
