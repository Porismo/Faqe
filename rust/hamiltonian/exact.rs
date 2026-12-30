//! Exact n <= 16 Pauli Hamiltonian solver: Fino-Algazi (1976) FWHT diagonal builder,
//! x_mask-coalesced Hermitian pair streaming, real even-Y & complex preallocated Lanczos,
//! Miller (1952) backward Bessel series, and Tal-Ezer & Kosloff (1984) 2-vector Chebyshev
//! quantum dynamics with Gershgorin/Lanczos norm-guard fallback.
//! See docs/algorithms/hamiltonian.md and docs/performance-doctrine.md.
use super::{Term64, C64};
use crate::kernels::hamiltonian::{fwht_inplace, pauli_action};
use crate::random::Pcg;
use nalgebra::DMatrix;

// =============== EXACT PAULI HAMILTONIAN (FWHT + X-MASK COALESCING) ===============

#[derive(Copy, Clone)]
struct OffEntry {
    z_mask: u64,
    re: f64,
    im: f64,
}

struct XGroup {
    x_mask: u64,
    msb_bit: u64,
    entries: Vec<OffEntry>,
}

struct ExactHam {
    dim: usize,
    is_real: bool,
    h_l1: f64,
    diag: Vec<f64>,
    groups: Vec<XGroup>,
}

impl ExactHam {
    fn build(n: usize, terms: &[Term64]) -> Self {
        let dim = 1usize << n;
        let mut diag = vec![0.0f64; dim];
        let mut off_raw: Vec<(u64, OffEntry)> = Vec::new();
        let mut is_real = true;
        let mut h_l1 = 0.0f64;

        for t in terms {
            if t.coeff == 0.0 {
                continue;
            }
            h_l1 += t.coeff.abs();
            if t.x == 0 {
                diag[t.z as usize] += t.coeff;
            } else {
                let y_cnt = (t.x & t.z).count_ones() & 3;
                if (y_cnt & 1) != 0 {
                    is_real = false;
                }
                let (re, im) = match y_cnt {
                    0 => (t.coeff, 0.0),
                    1 => (0.0, t.coeff),
                    2 => (-t.coeff, 0.0),
                    _ => (0.0, -t.coeff),
                };
                off_raw.push((
                    t.x,
                    OffEntry {
                        z_mask: t.z,
                        re,
                        im,
                    },
                ));
            }
        }

        // Fino-Algazi (1976) O(n * 2^n) FWHT builds the entire diagonal in one pass!
        fwht_inplace(&mut diag);

        // Coalesce off-diagonal terms sharing identical `x_mask` (e.g., X_u X_v and Y_u Y_v).
        off_raw.sort_unstable_by_key(|&(x, _)| x);
        let mut groups: Vec<XGroup> = Vec::new();
        let mut i = 0;
        while i < off_raw.len() {
            let x_mask = off_raw[i].0;
            let msb_bit = 1u64 << (63 - x_mask.leading_zeros());
            let mut entries = Vec::new();
            while i < off_raw.len() && off_raw[i].0 == x_mask {
                entries.push(off_raw[i].1);
                i += 1;
            }
            groups.push(XGroup {
                x_mask,
                msb_bit,
                entries,
            });
        }

        Self {
            dim,
            is_real,
            h_l1: h_l1.max(1e-6),
            diag,
            groups,
        }
    }

    /// Real `f64` matrix-vector product (for even-Y real Hamiltonians: 2x less RAM, 4x fewer FLOPs).
    fn apply_real(&self, psi: &[f64], out: &mut [f64]) {
        for ((o, &d), &p) in out.iter_mut().zip(&self.diag).zip(psi) {
            *o = d * p;
        }
        for g in &self.groups {
            let x = g.x_mask as usize;
            let msb = g.msb_bit as usize;
            if g.entries.len() == 1 {
                let e = g.entries[0];
                let zm = e.z_mask as usize;
                let c = e.re;
                for ket in 0..self.dim {
                    if (ket & msb) != 0 {
                        continue;
                    }
                    let bra = ket ^ x;
                    let s = if (ket & zm).count_ones() & 1 == 0 {
                        c
                    } else {
                        -c
                    };
                    out[bra] += s * psi[ket];
                    out[ket] += s * psi[bra];
                }
            } else {
                for ket in 0..self.dim {
                    if (ket & msb) != 0 {
                        continue;
                    }
                    let bra = ket ^ x;
                    let mut s = 0.0;
                    for e in &g.entries {
                        if (ket & e.z_mask as usize).count_ones() & 1 == 0 {
                            s += e.re;
                        } else {
                            s -= e.re;
                        }
                    }
                    out[bra] += s * psi[ket];
                    out[ket] += s * psi[bra];
                }
            }
        }
    }

    /// Complex `C64` matrix-vector product using `x_mask`-coalesced Hermitian pairing.
    fn apply_complex(&self, psi: &[C64], out: &mut [C64]) {
        for ((o, &d), &p) in out.iter_mut().zip(&self.diag).zip(psi) {
            *o = p * d;
        }
        if self.is_real {
            for g in &self.groups {
                let x = g.x_mask as usize;
                let msb = g.msb_bit as usize;
                if g.entries.len() == 1 {
                    let e = g.entries[0];
                    let zm = e.z_mask as usize;
                    let c = e.re;
                    for ket in 0..self.dim {
                        if (ket & msb) != 0 {
                            continue;
                        }
                        let bra = ket ^ x;
                        let s = if (ket & zm).count_ones() & 1 == 0 {
                            c
                        } else {
                            -c
                        };
                        let pk = psi[ket];
                        let pb = psi[bra];
                        out[bra] += pk * s;
                        out[ket] += pb * s;
                    }
                } else {
                    for ket in 0..self.dim {
                        if (ket & msb) != 0 {
                            continue;
                        }
                        let bra = ket ^ x;
                        let mut s = 0.0;
                        for e in &g.entries {
                            if (ket & e.z_mask as usize).count_ones() & 1 == 0 {
                                s += e.re;
                            } else {
                                s -= e.re;
                            }
                        }
                        let pk = psi[ket];
                        let pb = psi[bra];
                        out[bra] += pk * s;
                        out[ket] += pb * s;
                    }
                }
            }
            return;
        }
        for g in &self.groups {
            let x = g.x_mask as usize;
            let msb = g.msb_bit as usize;
            for ket in 0..self.dim {
                if (ket & msb) != 0 {
                    continue;
                }
                let bra = ket ^ x;
                let mut sr = 0.0;
                let mut si = 0.0;
                for e in &g.entries {
                    if (ket & e.z_mask as usize).count_ones() & 1 == 0 {
                        sr += e.re;
                        si += e.im;
                    } else {
                        sr -= e.re;
                        si -= e.im;
                    }
                }
                let pk = psi[ket];
                let pb = psi[bra];
                out[bra] += C64::new(sr * pk.re - si * pk.im, sr * pk.im + si * pk.re);
                out[ket] += C64::new(sr * pb.re + si * pb.im, sr * pb.im - si * pb.re);
            }
        }
    }
}

#[inline]
pub(super) fn dot_r(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(&x, &y)| x * y).sum()
}

#[inline]
pub(super) fn norm_r(a: &[f64]) -> f64 {
    dot_r(a, a).sqrt()
}

#[inline]
pub(super) fn dot_c(a: &[C64], b: &[C64]) -> C64 {
    a.iter()
        .zip(b)
        .fold(C64::new(0.0, 0.0), |s, (x, y)| s + x.conj() * y)
}

#[inline]
pub(super) fn norm_c(a: &[C64]) -> f64 {
    a.iter().map(|x| x.norm_sqr()).sum::<f64>().sqrt()
}

fn expect_exact(terms: &[Term64], psi: &[C64]) -> f64 {
    let mut sum = 0.0;
    for t in terms {
        let c = t.coeff;
        if t.x == 0 {
            let zm = t.z as usize;
            if zm == 0 {
                sum += c * psi.iter().map(|a| a.norm_sqr()).sum::<f64>();
            } else {
                let mut acc = 0.0;
                for (ket, amp) in psi.iter().enumerate() {
                    let pr = amp.norm_sqr();
                    if (ket & zm).count_ones() & 1 == 0 {
                        acc += pr;
                    } else {
                        acc -= pr;
                    }
                }
                sum += c * acc;
            }
            continue;
        }
        let xm = t.x as usize;
        let zm = t.z as usize;
        let y_cnt = (t.x & t.z).count_ones();
        let msb = 1usize << (63 - t.x.leading_zeros());
        let mut acc = 0.0;
        for ket in 0..psi.len() {
            if (ket & msb) != 0 {
                continue;
            }
            let bra = ket ^ xm;
            let prod = psi[bra].conj() * psi[ket];
            let zp = (ket & zm).count_ones();
            let val = match (y_cnt + 2 * zp) & 3 {
                0 => prod.re,
                1 => -prod.im,
                2 => -prod.re,
                _ => prod.im,
            };
            acc += 2.0 * val;
        }
        sum += c * acc;
    }
    sum
}

/// Small dense diagonalization for `dim <= 32`.
fn exact_small_ground_state(ham: &ExactHam, terms: &[Term64]) -> (f64, f64, bool) {
    let dim = ham.dim;
    if ham.is_real {
        let mut mat = DMatrix::<f64>::zeros(dim, dim);
        for i in 0..dim {
            mat[(i, i)] = ham.diag[i];
        }
        for g in &ham.groups {
            let x = g.x_mask as usize;
            for ket in 0..dim {
                let bra = ket ^ x;
                let mut s = 0.0;
                for e in &g.entries {
                    if (ket & e.z_mask as usize).count_ones() & 1 == 0 {
                        s += e.re;
                    } else {
                        s -= e.re;
                    }
                }
                mat[(bra, ket)] += s;
            }
        }
        let eig = mat.symmetric_eigen();
        let (k, e) = eig.eigenvalues.argmin();
        let psi: Vec<f64> = (0..dim).map(|i| eig.eigenvectors[(i, k)]).collect();
        let mut hpsi = vec![0.0; dim];
        ham.apply_real(&psi, &mut hpsi);
        for (hp, &p) in hpsi.iter_mut().zip(&psi) {
            *hp -= p * e;
        }
        return (e, norm_r(&hpsi), true);
    }

    let mut big = DMatrix::<f64>::zeros(2 * dim, 2 * dim);
    for t in terms {
        for ket in 0..dim {
            let (bra, re, im) = pauli_action(ket as u64, t.x, t.z);
            let r = bra as usize;
            let a = f64::from(re) * t.coeff;
            let b = f64::from(im) * t.coeff;
            big[(r, ket)] += a;
            big[(dim + r, dim + ket)] += a;
            big[(r, dim + ket)] -= b;
            big[(dim + r, ket)] += b;
        }
    }
    let eig = big.symmetric_eigen();
    let (k, e) = eig.eigenvalues.argmin();
    let mut psi: Vec<C64> = (0..dim)
        .map(|i| C64::new(eig.eigenvectors[(i, k)], eig.eigenvectors[(dim + i, k)]))
        .collect();
    let nrm = norm_c(&psi);
    if nrm > 0.0 {
        for a in &mut psi {
            *a /= nrm;
        }
    }
    let mut hpsi = vec![C64::new(0.0, 0.0); dim];
    ham.apply_complex(&psi, &mut hpsi);
    for (hp, &p) in hpsi.iter_mut().zip(&psi) {
        *hp -= p * e;
    }
    (e, norm_c(&hpsi), true)
}

/// Matrix-free preallocated restarted Lanczos ground-state solver (`n <= 16`).
/// Uses the pure real `f64` fast path whenever `ham.is_real` (even-Y Hamiltonians)
/// and exits after start 0 once residual `< 1e-9`.
pub(super) fn exact_ground_state(n: usize, terms: &[Term64]) -> (f64, f64, bool) {
    let ham = ExactHam::build(n, terms);
    let dim = ham.dim;
    if dim <= 32 {
        return exact_small_ground_state(&ham, terms);
    }

    let max_k = 48.min(dim);
    let mut rng = Pcg::new(8227);
    let mut best_e = f64::INFINITY;
    let mut best_res = f64::INFINITY;
    let mut best_conv = false;

    if ham.is_real {
        // Preallocate single contiguous Krylov workspace (zero per-step Vec allocations!).
        let mut basis: Vec<Vec<f64>> = (0..max_k).map(|_| vec![0.0; dim]).collect();
        let mut w = vec![0.0; dim];
        let mut ritz = vec![0.0; dim];
        let mut v0 = vec![0.0; dim];
        let mut alpha = Vec::with_capacity(max_k);
        let mut beta = Vec::with_capacity(max_k);

        for start in 0..2 {
            for x in &mut v0 {
                *x = rng.uniform() - 0.5;
            }
            let nrm = norm_r(&v0);
            for x in &mut v0 {
                *x /= nrm;
            }
            let mut converged_here = false;
            for _restart in 0..4 {
                alpha.clear();
                beta.clear();
                basis[0].copy_from_slice(&v0);
                let mut m = 0usize;

                for step in 0..max_k {
                    ham.apply_real(&basis[step], &mut w);
                    let a = dot_r(&basis[step], &w);
                    alpha.push(a);
                    for _ in 0..2 {
                        for b in &basis[..=step] {
                            let proj = dot_r(b, &w);
                            for (wi, &bi) in w.iter_mut().zip(b) {
                                *wi -= proj * bi;
                            }
                        }
                    }
                    m = step + 1;
                    let b_val = norm_r(&w);
                    if b_val < 1e-13 || m == max_k {
                        break;
                    }
                    beta.push(b_val);
                    let inv = 1.0 / b_val;
                    for (ni, &wi) in basis[step + 1].iter_mut().zip(&w) {
                        *ni = wi * inv;
                    }
                }

                let mut trid = DMatrix::<f64>::zeros(m, m);
                for i in 0..m {
                    trid[(i, i)] = alpha[i];
                    if i + 1 < m {
                        trid[(i, i + 1)] = beta[i];
                        trid[(i + 1, i)] = beta[i];
                    }
                }
                let eig = trid.symmetric_eigen();
                let (k, e) = eig.eigenvalues.argmin();
                ritz.fill(0.0);
                for i in 0..m {
                    let c = eig.eigenvectors[(i, k)];
                    for (ri, &bi) in ritz.iter_mut().zip(&basis[i]) {
                        *ri += bi * c;
                    }
                }
                let rn = norm_r(&ritz);
                if rn > 0.0 {
                    let inv = 1.0 / rn;
                    for x in &mut ritz {
                        *x *= inv;
                    }
                }
                ham.apply_real(&ritz, &mut w);
                for (wi, &ri) in w.iter_mut().zip(&ritz) {
                    *wi -= ri * e;
                }
                let res = norm_r(&w);
                if e < best_e - 1e-12 || ((e - best_e).abs() <= 1e-12 && res < best_res) {
                    best_e = e;
                    best_res = res;
                    best_conv = res < 1e-7;
                }
                v0.copy_from_slice(&ritz);
                if res < 1e-9 {
                    converged_here = true;
                    break;
                }
            }
            if start == 0 && converged_here {
                break;
            }
        }
        return (best_e, best_res, best_conv);
    }

    // Complex Hermitian Lanczos with preallocated workspace.
    let mut basis: Vec<Vec<C64>> = (0..max_k).map(|_| vec![C64::new(0.0, 0.0); dim]).collect();
    let mut w = vec![C64::new(0.0, 0.0); dim];
    let mut ritz = vec![C64::new(0.0, 0.0); dim];
    let mut v0 = vec![C64::new(0.0, 0.0); dim];
    let mut alpha = Vec::with_capacity(max_k);
    let mut beta = Vec::with_capacity(max_k);

    for start in 0..2 {
        for x in &mut v0 {
            *x = C64::new(rng.uniform() - 0.5, rng.uniform() - 0.5);
        }
        let nrm = norm_c(&v0);
        for x in &mut v0 {
            *x /= nrm;
        }
        let mut converged_here = false;
        for _restart in 0..4 {
            alpha.clear();
            beta.clear();
            basis[0].copy_from_slice(&v0);
            let mut m = 0usize;

            for step in 0..max_k {
                ham.apply_complex(&basis[step], &mut w);
                let a = dot_c(&basis[step], &w).re;
                alpha.push(a);
                for _ in 0..2 {
                    for b in &basis[..=step] {
                        let proj = dot_c(b, &w);
                        for (wi, &bi) in w.iter_mut().zip(b) {
                            *wi -= proj * bi;
                        }
                    }
                }
                m = step + 1;
                let b_val = norm_c(&w);
                if b_val < 1e-13 || m == max_k {
                    break;
                }
                beta.push(b_val);
                let inv = 1.0 / b_val;
                for (ni, &wi) in basis[step + 1].iter_mut().zip(&w) {
                    *ni = wi * inv;
                }
            }

            let mut trid = DMatrix::<f64>::zeros(m, m);
            for i in 0..m {
                trid[(i, i)] = alpha[i];
                if i + 1 < m {
                    trid[(i, i + 1)] = beta[i];
                    trid[(i + 1, i)] = beta[i];
                }
            }
            let eig = trid.symmetric_eigen();
            let (k, e) = eig.eigenvalues.argmin();
            ritz.fill(C64::new(0.0, 0.0));
            for i in 0..m {
                let c = eig.eigenvectors[(i, k)];
                for (ri, &bi) in ritz.iter_mut().zip(&basis[i]) {
                    *ri += bi * c;
                }
            }
            let rn = norm_c(&ritz);
            if rn > 0.0 {
                let inv = 1.0 / rn;
                for x in &mut ritz {
                    *x *= inv;
                }
            }
            ham.apply_complex(&ritz, &mut w);
            for (wi, &ri) in w.iter_mut().zip(&ritz) {
                *wi -= ri * e;
            }
            let res = norm_c(&w);
            if e < best_e - 1e-12 || ((e - best_e).abs() <= 1e-12 && res < best_res) {
                best_e = e;
                best_res = res;
                best_conv = res < 1e-7;
            }
            v0.copy_from_slice(&ritz);
            if res < 1e-9 {
                converged_here = true;
                break;
            }
        }
        if start == 0 && converged_here {
            break;
        }
    }
    (best_e, best_res, best_conv)
}

// ===== TAL-EZER & KOSLOFF (1984) 2-VECTOR CHEBYSHEV QUANTUM PROPAGATOR =====

/// Miller (1952) exact backward recurrence for Bessel functions `J_0(z), ..., J_M(z)`
/// accurate to ~1e-15 for all `z >= 0`, normalized by Neumann's identity
/// `J_0(z) + 2 * sum_{k >= 1} J_{2k}(z) = 1`.
pub(super) fn bessel_j_series(z: f64) -> Vec<f64> {
    if z < 1e-15 {
        return vec![1.0];
    }
    let m_est = (z + 14.0 * z.cbrt() + 28.0).ceil() as usize;
    let start_k = m_est + 48;
    let mut vals = vec![0.0f64; m_est + 1];
    let mut j_next = 0.0f64;
    let mut j_curr = 1e-100f64;
    let two_over_z = 2.0 / z;

    for k in (1..=start_k).rev() {
        let j_prev = (k as f64) * two_over_z * j_curr - j_next;
        j_next = j_curr;
        j_curr = j_prev;
        if k - 1 <= m_est {
            vals[k - 1] = j_curr;
        }
        if j_curr.abs() > 1e100 {
            let scale = 1e-100;
            j_curr *= scale;
            j_next *= scale;
            for v in vals.iter_mut().skip(k - 1) {
                *v *= scale;
            }
        }
    }
    let mut norm = vals[0];
    for k in (2..=m_est).step_by(2) {
        norm += 2.0 * vals[k];
    }
    let inv = 1.0 / norm;
    for v in &mut vals {
        *v *= inv;
    }
    while vals.len() > 2 && vals.last().copied().unwrap_or(0.0).abs() < 1e-16 {
        vals.pop();
    }
    vals
}

/// Estimate tight spectral bounds `[e_min, e_max]` via a 20-step Lanczos probe, safely
/// padded and clamped within exact Gershgorin `[-h_l1, +h_l1]`.
fn estimate_spectrum_bounds(ham: &ExactHam) -> (f64, f64) {
    let dim = ham.dim;
    let k_steps = 20.min(dim);
    let mut rng = Pcg::new(2026);
    let mut alpha = Vec::with_capacity(k_steps);
    let mut beta = Vec::with_capacity(k_steps);

    if ham.is_real {
        let mut q_prev = vec![0.0; dim];
        let mut q_curr: Vec<f64> = (0..dim).map(|_| rng.uniform() - 0.5).collect();
        let nrm = norm_r(&q_curr);
        for v in &mut q_curr {
            *v /= nrm;
        }
        let mut w = vec![0.0; dim];
        for step in 0..k_steps {
            ham.apply_real(&q_curr, &mut w);
            let a = dot_r(&q_curr, &w);
            alpha.push(a);
            if step == 0 {
                for (wi, &qi) in w.iter_mut().zip(&q_curr) {
                    *wi -= a * qi;
                }
            } else {
                let b_prev = beta[step - 1];
                for ((wi, &qi), &qp) in w.iter_mut().zip(&q_curr).zip(&q_prev) {
                    *wi -= a * qi + b_prev * qp;
                }
            }
            let b_val = norm_r(&w);
            if b_val < 1e-12 || step + 1 == k_steps {
                break;
            }
            beta.push(b_val);
            std::mem::swap(&mut q_prev, &mut q_curr);
            let inv = 1.0 / b_val;
            for (dst, &wi) in q_curr.iter_mut().zip(&w) {
                *dst = wi * inv;
            }
        }
    } else {
        let mut q_prev = vec![C64::new(0.0, 0.0); dim];
        let mut q_curr: Vec<C64> = (0..dim)
            .map(|_| C64::new(rng.uniform() - 0.5, rng.uniform() - 0.5))
            .collect();
        let nrm = norm_c(&q_curr);
        for v in &mut q_curr {
            *v /= nrm;
        }
        let mut w = vec![C64::new(0.0, 0.0); dim];
        for step in 0..k_steps {
            ham.apply_complex(&q_curr, &mut w);
            let a = dot_c(&q_curr, &w).re;
            alpha.push(a);
            if step == 0 {
                for (wi, &qi) in w.iter_mut().zip(&q_curr) {
                    *wi -= qi * a;
                }
            } else {
                let b_prev = beta[step - 1];
                for ((wi, &qi), &qp) in w.iter_mut().zip(&q_curr).zip(&q_prev) {
                    *wi -= qi * a + qp * b_prev;
                }
            }
            let b_val = norm_c(&w);
            if b_val < 1e-12 || step + 1 == k_steps {
                break;
            }
            beta.push(b_val);
            std::mem::swap(&mut q_prev, &mut q_curr);
            let inv = 1.0 / b_val;
            for (dst, &wi) in q_curr.iter_mut().zip(&w) {
                *dst = wi * inv;
            }
        }
    }

    let m = alpha.len();
    let mut trid = DMatrix::<f64>::zeros(m, m);
    for i in 0..m {
        trid[(i, i)] = alpha[i];
        if i + 1 < m {
            trid[(i, i + 1)] = beta[i];
            trid[(i + 1, i)] = beta[i];
        }
    }
    let eigs = trid.symmetric_eigenvalues();
    let mut emin = f64::INFINITY;
    let mut emax = f64::NEG_INFINITY;
    for &v in eigs.iter() {
        emin = emin.min(v);
        emax = emax.max(v);
    }
    let pad = 0.12 * (emax - emin).max(1.0) + 1e-3;
    let lo = (emin - pad).max(-ham.h_l1);
    let hi = (emax + pad).min(ham.h_l1);
    (lo, hi)
}

/// Propagate `psi <- exp(-i H dt) psi` using Tal-Ezer & Kosloff (1984) Chebyshev expansion.
/// Returns `false` only if an outlier eigenvalue escaped the Lanczos estimate (triggering
/// an automatic retry using the guaranteed Gershgorin spectral interval `[-h_l1, +h_l1]`).
struct ChebWork {
    acc: Vec<C64>,
    phi_prev: Vec<C64>,
    phi_curr: Vec<C64>,
    phi_next: Vec<C64>,
}

fn chebyshev_step_try(
    ham: &ExactHam,
    psi: &mut [C64],
    dt: f64,
    e_bar: f64,
    delta_e: f64,
    work: &mut ChebWork,
) -> bool {
    let ChebWork {
        acc,
        phi_prev,
        phi_curr,
        phi_next,
    } = work;
    let z = delta_e * dt.abs();
    let sign_t = if dt >= 0.0 { 1.0 } else { -1.0 };
    let bessels = bessel_j_series(z);
    let inv_de = 1.0 / delta_e;

    phi_prev.copy_from_slice(psi);
    ham.apply_complex(phi_prev, phi_curr);
    for (c, &p) in phi_curr.iter_mut().zip(phi_prev.iter()) {
        *c = (*c - p * e_bar) * inv_de;
    }

    let j0 = bessels[0];
    for (a, &p) in acc.iter_mut().zip(phi_prev.iter()) {
        *a = p * j0;
    }
    if bessels.len() > 1 {
        let w1 = C64::new(0.0, -2.0 * sign_t * bessels[1]);
        for (a, &c) in acc.iter_mut().zip(phi_curr.iter()) {
            *a += c * w1;
        }
    }

    for (m, &jm) in bessels.iter().enumerate().skip(2) {
        ham.apply_complex(phi_curr, phi_next);
        let mut nrm2 = 0.0;
        for ((nxt, &cur), &prv) in phi_next
            .iter_mut()
            .zip(phi_curr.iter())
            .zip(phi_prev.iter())
        {
            let h_tilde_c = (*nxt - cur * e_bar) * inv_de;
            let val = h_tilde_c * 2.0 - prv;
            *nxt = val;
            nrm2 += val.norm_sqr();
        }
        // Stability guard: Chebyshev polynomials of H_tilde in [-1, 1] always stay norm <= 2.
        if nrm2 > 16.0 {
            return false;
        }
        // (-i * sign_t)^m * 2 * J_m(z)
        let two_j = 2.0 * jm;
        let wm = match m & 3 {
            0 => C64::new(two_j, 0.0),
            1 => C64::new(0.0, -sign_t * two_j),
            2 => C64::new(-two_j, 0.0),
            _ => C64::new(0.0, sign_t * two_j),
        };
        for (a, &nxt) in acc.iter_mut().zip(phi_next.iter()) {
            *a += nxt * wm;
        }
        // Zero-copy pointer swap of recurrence buffers!
        phi_prev.swap_with_slice(phi_curr);
        phi_curr.swap_with_slice(phi_next);
    }

    let (s, c) = (-e_bar * dt).sin_cos();
    let global_phase = C64::new(c, s);
    for (dst, &a) in psi.iter_mut().zip(acc.iter()) {
        *dst = a * global_phase;
    }
    true
}

pub(super) fn exact_dynamics(
    n: usize,
    terms: &[Term64],
    times: &[f64],
    obs: &[Term64],
    init: &[u8],
) -> Vec<f64> {
    let ham = ExactHam::build(n, terms);
    let dim = ham.dim;
    let mut idx_init = 0usize;
    for (q, &bit) in init.iter().enumerate() {
        if bit == 1 {
            idx_init |= 1usize << q;
        }
    }
    let mut psi = vec![C64::new(0.0, 0.0); dim];
    psi[idx_init] = C64::new(1.0, 0.0);

    let (lo, hi) = estimate_spectrum_bounds(&ham);
    let mut e_bar = 0.5 * (lo + hi);
    let mut delta_e = (0.5 * (hi - lo)).max(1e-6);

    // Preallocate ONLY 4 work vectors for the entire time trajectory (zero Krylov basis!).
    let mut work = ChebWork {
        acc: vec![C64::new(0.0, 0.0); dim],
        phi_prev: vec![C64::new(0.0, 0.0); dim],
        phi_curr: vec![C64::new(0.0, 0.0); dim],
        phi_next: vec![C64::new(0.0, 0.0); dim],
    };

    let mut order: Vec<usize> = (0..times.len()).collect();
    order.sort_by(|&a, &b| times[a].total_cmp(&times[b]));
    let mut values = vec![0.0; times.len()];
    let mut cur_t = 0.0;
    for i in order {
        let target_t = times[i];
        let dt = target_t - cur_t;
        if dt.abs() > 1e-14 {
            let ok = chebyshev_step_try(&ham, &mut psi, dt, e_bar, delta_e, &mut work);
            if !ok {
                // Guaranteed fallback to exact Gershgorin interval [-h_l1, +h_l1].
                e_bar = 0.0;
                delta_e = ham.h_l1 * 1.02;
                let ok2 = chebyshev_step_try(&ham, &mut psi, dt, e_bar, delta_e, &mut work);
                debug_assert!(ok2);
            }
        }
        cur_t = target_t;
        values[i] = expect_exact(obs, &psi);
    }
    values
}
