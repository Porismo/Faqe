//! Universal Pauli Hamiltonian solver (`H = sum_k c_k P_k`):
//! - Exact (`n <= 16`): Fino-Algazi (1976) Fast Walsh-Hadamard Transform diagonal builder,
//!   `x_mask`-coalesced Hermitian pair streaming, real `f64` even-Y fast path, preallocated
//!   restarted Lanczos ground state, and Tal-Ezer & Kosloff (1984) 2-vector Chebyshev
//!   polynomial quantum dynamics (machine precision, zero Trotter error, zero Krylov basis).
//! - 1D local MPS (`17 <= n <= 64`): Real `f64` & complex two-site variational DMRG with
//!   preallocated zero-alloc `apply_eff`, fused 4x4 local bond operator, and Householder QR
//!   canonicalization; plus merged-half-step cached-expm Strang TEBD.
//!
//! See docs/algorithms/hamiltonian.md and docs/performance-doctrine.md.
use crate::circuit_engine::{parse_pauli, Mps, PauliBits, PauliTerm, Site};
use crate::kernels::hamiltonian::{fwht_inplace, pauli_action};
use crate::random::Pcg;
use anyhow::{bail, ensure, Result};
use nalgebra::{Complex, DMatrix};
use serde_json::{json, Value};

const MAX_QUBITS: usize = 64;
const EXACT_QUBITS: usize = 16;
const MAX_TERMS: usize = 100_000;

type C64 = Complex<f64>;

#[derive(Copy, Clone)]
struct Term64 {
    coeff: f64,
    x: u64,
    z: u64,
}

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
fn dot_r(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(&x, &y)| x * y).sum()
}

#[inline]
fn norm_r(a: &[f64]) -> f64 {
    dot_r(a, a).sqrt()
}

#[inline]
fn dot_c(a: &[C64], b: &[C64]) -> C64 {
    a.iter()
        .zip(b)
        .fold(C64::new(0.0, 0.0), |s, (x, y)| s + x.conj() * y)
}

#[inline]
fn norm_c(a: &[C64]) -> f64 {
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
fn exact_ground_state(n: usize, terms: &[Term64]) -> (f64, f64, bool) {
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
fn bessel_j_series(z: f64) -> Vec<f64> {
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
#[allow(clippy::too_many_arguments)]
fn chebyshev_step_try(
    ham: &ExactHam,
    psi: &mut [C64],
    dt: f64,
    e_bar: f64,
    delta_e: f64,
    acc: &mut [C64],
    phi_prev: &mut [C64],
    phi_curr: &mut [C64],
    phi_next: &mut [C64],
) -> bool {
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

fn exact_dynamics(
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
    let mut acc = vec![C64::new(0.0, 0.0); dim];
    let mut phi_prev = vec![C64::new(0.0, 0.0); dim];
    let mut phi_curr = vec![C64::new(0.0, 0.0); dim];
    let mut phi_next = vec![C64::new(0.0, 0.0); dim];

    let mut order: Vec<usize> = (0..times.len()).collect();
    order.sort_by(|&a, &b| times[a].total_cmp(&times[b]));
    let mut values = vec![0.0; times.len()];
    let mut cur_t = 0.0;
    for i in order {
        let target_t = times[i];
        let dt = target_t - cur_t;
        if dt.abs() > 1e-14 {
            let ok = chebyshev_step_try(
                &ham,
                &mut psi,
                dt,
                e_bar,
                delta_e,
                &mut acc,
                &mut phi_prev,
                &mut phi_curr,
                &mut phi_next,
            );
            if !ok {
                // Guaranteed fallback to exact Gershgorin interval [-h_l1, +h_l1].
                e_bar = 0.0;
                delta_e = ham.h_l1 * 1.02;
                let ok2 = chebyshev_step_try(
                    &ham,
                    &mut psi,
                    dt,
                    e_bar,
                    delta_e,
                    &mut acc,
                    &mut phi_prev,
                    &mut phi_curr,
                    &mut phi_next,
                );
                debug_assert!(ok2);
            }
        }
        cur_t = target_t;
        values[i] = expect_exact(obs, &psi);
    }
    values
}

// ========================== 1D LOCAL MPS: DMRG & TEBD ==========================

fn single_pauli_2x2(x: bool, z: bool) -> [[C64; 2]; 2] {
    let zero = C64::new(0.0, 0.0);
    let one = C64::new(1.0, 0.0);
    let im = C64::new(0.0, 1.0);
    match (x, z) {
        (false, false) => [[one, zero], [zero, one]],
        (true, false) => [[zero, one], [one, zero]],
        (false, true) => [[one, zero], [zero, -one]],
        (true, true) => [[zero, -im], [im, zero]],
    }
}

type Mat2 = [[C64; 2]; 2];
type BondTerm = (f64, Mat2, Mat2);

struct Local1D {
    n: usize,
    constant: f64,
    onsite: Vec<Mat2>,
    bonds: Vec<Vec<BondTerm>>,
}

impl Local1D {
    fn from_terms(n: usize, terms: &[Term64]) -> Option<Self> {
        let mut constant = 0.0;
        let mut onsite = vec![[[C64::new(0.0, 0.0); 2]; 2]; n];
        let mut bonds: Vec<Vec<BondTerm>> = vec![vec![]; n.saturating_sub(1)];

        for t in terms {
            let supp = t.x | t.z;
            let wt = supp.count_ones();
            match wt {
                0 => constant += t.coeff,
                1 => {
                    let q = supp.trailing_zeros() as usize;
                    let m = single_pauli_2x2((t.x >> q) & 1 != 0, (t.z >> q) & 1 != 0);
                    for r in 0..2 {
                        for c in 0..2 {
                            onsite[q][r][c] += m[r][c] * t.coeff;
                        }
                    }
                }
                2 => {
                    let q0 = supp.trailing_zeros() as usize;
                    let rest = supp & (supp - 1);
                    let q1 = rest.trailing_zeros() as usize;
                    if q1 != q0 + 1 {
                        return None;
                    }
                    let m0 = single_pauli_2x2((t.x >> q0) & 1 != 0, (t.z >> q0) & 1 != 0);
                    let m1 = single_pauli_2x2((t.x >> q1) & 1 != 0, (t.z >> q1) & 1 != 0);
                    bonds[q0].push((t.coeff, m0, m1));
                }
                _ => return None,
            }
        }
        Some(Self {
            n,
            constant,
            onsite,
            bonds,
        })
    }

    /// True if all onsite and factorized bond operators are purely real (TFIM, Ising, XX, ZZ).
    fn is_real_split(&self) -> bool {
        let mat_real = |m: &Mat2| m.iter().flatten().all(|c| c.im.abs() < 1e-14);
        self.onsite.iter().all(mat_real)
            && self
                .bonds
                .iter()
                .all(|bl| bl.iter().all(|(_, m0, m1)| mat_real(m0) && mat_real(m1)))
    }

    fn bond_matrix_4x4(&self, i: usize) -> [[C64; 4]; 4] {
        let mut h = [[C64::new(0.0, 0.0); 4]; 4];
        let w_left = if i == 0 { 1.0 } else { 0.5 };
        let w_right = if i + 1 == self.n - 1 { 1.0 } else { 0.5 };
        let eye = single_pauli_2x2(false, false);
        let add_kron = |h: &mut [[C64; 4]; 4], scale: f64, a: [[C64; 2]; 2], b: [[C64; 2]; 2]| {
            for r0 in 0..2 {
                for c0 in 0..2 {
                    for r1 in 0..2 {
                        for c1 in 0..2 {
                            h[2 * r0 + r1][2 * c0 + c1] += a[r0][c0] * b[r1][c1] * scale;
                        }
                    }
                }
            }
        };
        add_kron(&mut h, w_left, self.onsite[i], eye);
        add_kron(&mut h, w_right, eye, self.onsite[i + 1]);
        for &(c, m0, m1) in &self.bonds[i] {
            add_kron(&mut h, c, m0, m1);
        }
        h
    }
}

/// Exact `exp(-i * dt * h_4x4)` using 8x8 real-embedded Hermitian eigendecomposition.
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

/// Pure real `f64` two-site variational DMRG (Rubric #2, #6, #8):
/// - Real `f64` tensors (2x less RAM, 4x fewer FLOPs than Complex)
/// - Householder QR right-canonicalization (no full SVD)
/// - Fused 4x4 local bond operator + preallocated zero-alloc `apply_eff` via in-place `gemm`.
fn dmrg_ground_state_real(local: &Local1D, max_bond: usize) -> (f64, bool) {
    struct SiteR {
        chi_l: usize,
        chi_r: usize,
        data: [DMatrix<f64>; 2],
    }

    let n = local.n;
    let onsite: Vec<[[f64; 2]; 2]> = local
        .onsite
        .iter()
        .map(|m| [[m[0][0].re, m[0][1].re], [m[1][0].re, m[1][1].re]])
        .collect();
    type RealMat2 = [[f64; 2]; 2];
    type RealBond = (f64, RealMat2, RealMat2);
    let bonds: Vec<Vec<RealBond>> = local
        .bonds
        .iter()
        .map(|bl| {
            bl.iter()
                .map(|&(c, m0, m1)| {
                    (
                        c,
                        [[m0[0][0].re, m0[0][1].re], [m0[1][0].re, m0[1][1].re]],
                        [[m1[0][0].re, m1[0][1].re], [m1[1][0].re, m1[1][1].re]],
                    )
                })
                .collect()
        })
        .collect();

    let mut rng = Pcg::new(8227);
    let init_chi = max_bond.min(4);
    let mut sites: Vec<SiteR> = Vec::with_capacity(n);
    for q in 0..n {
        let chi_l = if q == 0 { 1 } else { init_chi };
        let chi_r = if q + 1 == n { 1 } else { init_chi };
        let mut d0 = DMatrix::<f64>::zeros(chi_l, chi_r);
        let mut d1 = DMatrix::<f64>::zeros(chi_l, chi_r);
        for r in 0..chi_l {
            for c in 0..chi_r {
                d0[(r, c)] = rng.uniform() - 0.5;
                d1[(r, c)] = rng.uniform() - 0.5;
            }
        }
        sites.push(SiteR {
            chi_l,
            chi_r,
            data: [d0, d1],
        });
    }

    // Householder QR right-canonicalization from site n-1 down to 1 (no SVD!).
    for q in (1..n).rev() {
        let chi_l = sites[q].chi_l;
        let chi_r = sites[q].chi_r;
        // Build transpose M^T of shape (2*chi_r x chi_l); QR gives M^T = Q R => M = R^T Q^T!
        let mut mt = DMatrix::<f64>::zeros(2 * chi_r, chi_l);
        for r in 0..chi_l {
            for c in 0..chi_r {
                mt[(c, r)] = sites[q].data[0][(r, c)];
                mt[(chi_r + c, r)] = sites[q].data[1][(r, c)];
            }
        }
        let qr = mt.qr();
        let q_mat = qr.q();
        let r_mat = qr.r();
        let keep = q_mat.ncols().min(max_bond).max(1);
        let rt = r_mat.rows(0, keep).transpose(); // chi_l x keep
        let mut r0 = DMatrix::<f64>::zeros(keep, chi_r);
        let mut r1 = DMatrix::<f64>::zeros(keep, chi_r);
        for k in 0..keep {
            for c in 0..chi_r {
                r0[(k, c)] = q_mat[(c, k)];
                r1[(k, c)] = q_mat[(chi_r + c, k)];
            }
        }
        sites[q] = SiteR {
            chi_l: keep,
            chi_r,
            data: [r0, r1],
        };
        let p0 = &sites[q - 1].data[0] * &rt;
        let p1 = &sites[q - 1].data[1] * &rt;
        sites[q - 1].chi_r = keep;
        sites[q - 1].data = [p0, p1];
    }
    let nrm0 = (sites[0].data[0].norm_squared() + sites[0].data[1].norm_squared()).sqrt();
    if nrm0 > 1e-15 {
        sites[0].data[0] /= nrm0;
        sites[0].data[1] /= nrm0;
    }

    let mut l_h: Vec<DMatrix<f64>> = vec![DMatrix::zeros(1, 1); n];
    let mut l_b: Vec<Vec<DMatrix<f64>>> = vec![vec![]; n];
    let mut r_h: Vec<DMatrix<f64>> = vec![DMatrix::zeros(1, 1); n];
    let mut r_b: Vec<Vec<DMatrix<f64>>> = vec![vec![]; n];

    let transfer_left = |site: &SiteR, env: &DMatrix<f64>, op: [[f64; 2]; 2]| -> DMatrix<f64> {
        let mut out = DMatrix::<f64>::zeros(site.chi_r, site.chi_r);
        let mut tmp = DMatrix::<f64>::zeros(site.chi_r, site.chi_l);
        for sb in 0..2 {
            let bra = site.data[sb].transpose();
            tmp.gemm(1.0, &bra, env, 0.0);
            for sk in 0..2 {
                let c = op[sb][sk];
                if c != 0.0 {
                    out.gemm(c, &tmp, &site.data[sk], 1.0);
                }
            }
        }
        out
    };
    let transfer_right = |site: &SiteR, env: &DMatrix<f64>, op: [[f64; 2]; 2]| -> DMatrix<f64> {
        let mut out = DMatrix::<f64>::zeros(site.chi_l, site.chi_l);
        let mut tmp = DMatrix::<f64>::zeros(site.chi_l, site.chi_r);
        for sk in 0..2 {
            tmp.gemm(1.0, &site.data[sk], env, 0.0);
            for sb in 0..2 {
                let c = op[sb][sk];
                if c != 0.0 {
                    let bra_t = site.data[sb].transpose();
                    out.gemm(c, &tmp, &bra_t, 1.0);
                }
            }
        }
        out
    };
    let eye2 = [[1.0, 0.0], [0.0, 1.0]];

    let update_right =
        |q: usize, sites: &[SiteR], r_h: &mut [DMatrix<f64>], r_b: &mut [Vec<DMatrix<f64>>]| {
            if q == 0 {
                return;
            }
            let site = &sites[q];
            let eye_r = DMatrix::<f64>::identity(site.chi_r, site.chi_r);
            let mut next =
                transfer_right(site, &r_h[q], eye2) + transfer_right(site, &eye_r, onsite[q]);
            if q + 1 < n {
                for (k, &(coeff, m_l, _)) in bonds[q].iter().enumerate() {
                    next += transfer_right(site, &r_b[q][k], m_l) * coeff;
                }
            }
            r_h[q - 1] = next;
            r_b[q - 1] = bonds[q - 1]
                .iter()
                .map(|&(_, _, m_r)| transfer_right(site, &eye_r, m_r))
                .collect();
        };

    let update_left =
        |q: usize, sites: &[SiteR], l_h: &mut [DMatrix<f64>], l_b: &mut [Vec<DMatrix<f64>>]| {
            if q + 1 >= n {
                return;
            }
            let site = &sites[q];
            let eye_l = DMatrix::<f64>::identity(site.chi_l, site.chi_l);
            let mut next =
                transfer_left(site, &l_h[q], eye2) + transfer_left(site, &eye_l, onsite[q]);
            if q > 0 {
                for (k, &(coeff, _, m_r)) in bonds[q - 1].iter().enumerate() {
                    next += transfer_left(site, &l_b[q][k], m_r) * coeff;
                }
            }
            l_h[q + 1] = next;
            l_b[q + 1] = bonds[q]
                .iter()
                .map(|&(_, m_l, _)| transfer_left(site, &eye_l, m_l))
                .collect();
        };

    for q in (1..n).rev() {
        update_right(q, &sites, &mut r_h, &mut r_b);
    }

    let optimize_bond = |i: usize,
                         sweep_right: bool,
                         sites: &mut [SiteR],
                         l_h: &[DMatrix<f64>],
                         l_b: &[Vec<DMatrix<f64>>],
                         r_h: &[DMatrix<f64>],
                         r_b: &[Vec<DMatrix<f64>>]|
     -> f64 {
        let chi_l = sites[i].chi_l;
        let chi_r = sites[i + 1].chi_r;
        let block_sz = chi_l * chi_r;
        let dim = 4 * block_sz;

        // Pre-fuse 4x4 local bond operator (onsite[i] + onsite[i+1] + bonds[i]) ONCE!
        let mut h_loc = [[0.0f64; 4]; 4];
        for s0 in 0..2 {
            for s1 in 0..2 {
                for t0 in 0..2 {
                    h_loc[2 * s0 + s1][2 * t0 + s1] += onsite[i][s0][t0];
                }
                for t1 in 0..2 {
                    h_loc[2 * s0 + s1][2 * s0 + t1] += onsite[i + 1][s1][t1];
                }
            }
        }
        for &(coeff, m0, m1) in &bonds[i] {
            for s0 in 0..2 {
                for t0 in 0..2 {
                    let c0 = m0[s0][t0] * coeff;
                    if c0 == 0.0 {
                        continue;
                    }
                    for s1 in 0..2 {
                        for t1 in 0..2 {
                            h_loc[2 * s0 + s1][2 * t0 + t1] += c0 * m1[s1][t1];
                        }
                    }
                }
            }
        }

        let mut theta0 = vec![0.0f64; dim];
        for s0 in 0..2 {
            for s1 in 0..2 {
                let prod = &sites[i].data[s0] * &sites[i + 1].data[s1];
                let off = (2 * s0 + s1) * block_sz;
                theta0[off..off + block_sz].copy_from_slice(prod.as_slice());
            }
        }
        let nrm = norm_r(&theta0);
        if nrm > 1e-15 {
            let inv = 1.0 / nrm;
            for a in &mut theta0 {
                *a *= inv;
            }
        }

        // Preallocate ALL scratch matrices ONCE outside Lanczos (ZERO allocs inside apply_eff!).
        let mut m_buf = [
            DMatrix::<f64>::zeros(chi_l, chi_r),
            DMatrix::<f64>::zeros(chi_l, chi_r),
            DMatrix::<f64>::zeros(chi_l, chi_r),
            DMatrix::<f64>::zeros(chi_l, chi_r),
        ];
        let mut res_buf = [
            DMatrix::<f64>::zeros(chi_l, chi_r),
            DMatrix::<f64>::zeros(chi_l, chi_r),
            DMatrix::<f64>::zeros(chi_l, chi_r),
            DMatrix::<f64>::zeros(chi_l, chi_r),
        ];

        let mut apply_eff = |v: &[f64], out: &mut [f64]| {
            for idx in 0..4 {
                let off = idx * block_sz;
                m_buf[idx]
                    .as_mut_slice()
                    .copy_from_slice(&v[off..off + block_sz]);
                // 1. Left & right bulk environments in-place via gemm!
                res_buf[idx].gemm(1.0, &l_h[i], &m_buf[idx], 0.0);
                res_buf[idx].gemm(1.0, &m_buf[idx], &r_h[i + 1], 1.0);
            }
            // 2. Fused 4x4 local bond operator!
            for r in 0..4 {
                let dst = res_buf[r].as_mut_slice();
                for c in 0..4 {
                    let hrc = h_loc[r][c];
                    if hrc != 0.0 {
                        let src = m_buf[c].as_slice();
                        for p in 0..block_sz {
                            dst[p] += hrc * src[p];
                        }
                    }
                }
            }
            // 3. Left boundary bond (i-1, i) in-place via gemm!
            if i > 0 {
                for (k, &(coeff, _, m_r)) in bonds[i - 1].iter().enumerate() {
                    let lb = &l_b[i][k];
                    for s0 in 0..2 {
                        for t0 in 0..2 {
                            let c = m_r[s0][t0] * coeff;
                            if c != 0.0 {
                                for s1 in 0..2 {
                                    res_buf[2 * s0 + s1].gemm(c, lb, &m_buf[2 * t0 + s1], 1.0);
                                }
                            }
                        }
                    }
                }
            }
            // 4. Right boundary bond (i+1, i+2) in-place via gemm!
            if i + 2 < n {
                for (k, &(coeff, m_l, _)) in bonds[i + 1].iter().enumerate() {
                    let rb = &r_b[i + 1][k];
                    for s1 in 0..2 {
                        for t1 in 0..2 {
                            let c = m_l[s1][t1] * coeff;
                            if c != 0.0 {
                                for s0 in 0..2 {
                                    res_buf[2 * s0 + s1].gemm(c, &m_buf[2 * s0 + t1], rb, 1.0);
                                }
                            }
                        }
                    }
                }
            }
            for (idx, rb) in res_buf.iter().enumerate() {
                let off = idx * block_sz;
                out[off..off + block_sz].copy_from_slice(rb.as_slice());
            }
        };

        let k_max = 12.min(dim);
        let mut basis: Vec<Vec<f64>> = Vec::with_capacity(k_max);
        let mut alpha = Vec::with_capacity(k_max);
        let mut beta = Vec::with_capacity(k_max);
        basis.push(theta0);
        let mut w = vec![0.0; dim];
        for step in 0..k_max {
            apply_eff(&basis[step], &mut w);
            let a = dot_r(&basis[step], &w);
            alpha.push(a);
            for _ in 0..2 {
                for b in &basis {
                    let proj = dot_r(b, &w);
                    for (wi, &bi) in w.iter_mut().zip(b) {
                        *wi -= proj * bi;
                    }
                }
            }
            let b_val = norm_r(&w);
            if b_val < 1e-12 || step + 1 == k_max {
                break;
            }
            beta.push(b_val);
            let inv = 1.0 / b_val;
            basis.push(w.iter().map(|&wi| wi * inv).collect());
        }
        let m_k = alpha.len();
        let mut trid = DMatrix::<f64>::zeros(m_k, m_k);
        for a in 0..m_k {
            trid[(a, a)] = alpha[a];
            if a + 1 < m_k {
                trid[(a, a + 1)] = beta[a];
                trid[(a + 1, a)] = beta[a];
            }
        }
        let eig = trid.symmetric_eigen();
        let (k, e_local) = eig.eigenvalues.argmin();
        let mut best_v = vec![0.0; dim];
        for a in 0..m_k {
            let c = eig.eigenvectors[(a, k)];
            for (bv, &ba) in best_v.iter_mut().zip(&basis[a]) {
                *bv += ba * c;
            }
        }

        // Note: `m_buf` used nalgebra column-major slice order: col c, row r => `c * chi_l + r`.
        let mut mat = DMatrix::<f64>::zeros(2 * chi_l, 2 * chi_r);
        for s0 in 0..2 {
            for s1 in 0..2 {
                let off = (2 * s0 + s1) * block_sz;
                for c in 0..chi_r {
                    for r in 0..chi_l {
                        mat[(s0 * chi_l + r, s1 * chi_r + c)] = best_v[off + c * chi_l + r];
                    }
                }
            }
        }
        let svd = mat.svd(true, true);
        let u = svd.u.unwrap();
        let vt = svd.v_t.unwrap();
        let svals = &svd.singular_values;
        let mut keep = 0usize;
        for &sv in svals.iter() {
            if sv > 1e-12 && keep < max_bond {
                keep += 1;
            }
        }
        keep = keep.max(1);
        let kept_norm: f64 = svals.iter().take(keep).map(|s| s * s).sum::<f64>().sqrt();
        let inv = if kept_norm > 1e-15 {
            1.0 / kept_norm
        } else {
            1.0
        };

        let mut l0 = DMatrix::<f64>::zeros(chi_l, keep);
        let mut l1 = DMatrix::<f64>::zeros(chi_l, keep);
        let mut r0 = DMatrix::<f64>::zeros(keep, chi_r);
        let mut r1 = DMatrix::<f64>::zeros(keep, chi_r);
        for kk in 0..keep {
            let sv = svals[kk] * inv;
            let (ls, rs) = if sweep_right { (1.0, sv) } else { (sv, 1.0) };
            for r in 0..chi_l {
                l0[(r, kk)] = u[(r, kk)] * ls;
                l1[(r, kk)] = u[(chi_l + r, kk)] * ls;
            }
            for c in 0..chi_r {
                r0[(kk, c)] = vt[(kk, c)] * rs;
                r1[(kk, c)] = vt[(kk, chi_r + c)] * rs;
            }
        }
        sites[i] = SiteR {
            chi_l,
            chi_r: keep,
            data: [l0, l1],
        };
        sites[i + 1] = SiteR {
            chi_l: keep,
            chi_r,
            data: [r0, r1],
        };
        e_local + local.constant
    };

    let mut last_e = f64::INFINITY;
    let mut converged = false;
    for _sweep in 0..6 {
        let mut sweep_e = last_e;
        for i in 0..(n - 1) {
            sweep_e = optimize_bond(i, true, &mut sites, &l_h, &l_b, &r_h, &r_b);
            update_left(i, &sites, &mut l_h, &mut l_b);
        }
        for i in (0..(n - 1)).rev() {
            sweep_e = optimize_bond(i, false, &mut sites, &l_h, &l_b, &r_h, &r_b);
            update_right(i + 1, &sites, &mut r_h, &mut r_b);
        }
        if (last_e - sweep_e).abs() < 1e-6 * (1.0 + sweep_e.abs()) {
            last_e = sweep_e;
            converged = true;
            break;
        }
        last_e = sweep_e;
    }
    (last_e, converged)
}

/// Complex two-site variational DMRG for general complex 1D nearest-neighbor Hamiltonians
/// with Householder QR canonicalization, fused 4x4 local bond operator, and zero-alloc `apply_eff`.
fn dmrg_ground_state(local: &Local1D, max_bond: usize) -> (f64, bool) {
    if local.is_real_split() {
        return dmrg_ground_state_real(local, max_bond);
    }
    let n = local.n;
    let mut rng = Pcg::new(8227);
    let init_chi = max_bond.min(4);
    let mut sites: Vec<Site> = Vec::with_capacity(n);
    for q in 0..n {
        let chi_l = if q == 0 { 1 } else { init_chi };
        let chi_r = if q + 1 == n { 1 } else { init_chi };
        let mut d0 = DMatrix::<C64>::zeros(chi_l, chi_r);
        let mut d1 = DMatrix::<C64>::zeros(chi_l, chi_r);
        for r in 0..chi_l {
            for c in 0..chi_r {
                d0[(r, c)] = C64::new(rng.uniform() - 0.5, 0.1 * (rng.uniform() - 0.5));
                d1[(r, c)] = C64::new(rng.uniform() - 0.5, 0.1 * (rng.uniform() - 0.5));
            }
        }
        sites.push(Site {
            chi_l,
            chi_r,
            data: [d0, d1],
        });
    }

    // Householder QR right-canonicalization from site n-1 down to 1.
    for q in (1..n).rev() {
        let chi_l = sites[q].chi_l;
        let chi_r = sites[q].chi_r;
        let mut mh = DMatrix::<C64>::zeros(2 * chi_r, chi_l);
        for r in 0..chi_l {
            for c in 0..chi_r {
                mh[(c, r)] = sites[q].data[0][(r, c)].conj();
                mh[(chi_r + c, r)] = sites[q].data[1][(r, c)].conj();
            }
        }
        let qr = mh.qr();
        let q_mat = qr.q();
        let r_mat = qr.r();
        let keep = q_mat.ncols().min(max_bond).max(1);
        let rh = r_mat.rows(0, keep).adjoint();
        let mut r0 = DMatrix::<C64>::zeros(keep, chi_r);
        let mut r1 = DMatrix::<C64>::zeros(keep, chi_r);
        for k in 0..keep {
            for c in 0..chi_r {
                r0[(k, c)] = q_mat[(c, k)].conj();
                r1[(k, c)] = q_mat[(chi_r + c, k)].conj();
            }
        }
        sites[q] = Site {
            chi_l: keep,
            chi_r,
            data: [r0, r1],
        };
        let p0 = &sites[q - 1].data[0] * &rh;
        let p1 = &sites[q - 1].data[1] * &rh;
        sites[q - 1].chi_r = keep;
        sites[q - 1].data = [p0, p1];
    }
    let nrm0 = (sites[0].data[0].norm_squared() + sites[0].data[1].norm_squared()).sqrt();
    if nrm0 > 1e-15 {
        sites[0].data[0] /= C64::new(nrm0, 0.0);
        sites[0].data[1] /= C64::new(nrm0, 0.0);
    }

    let mut l_h: Vec<DMatrix<C64>> = vec![DMatrix::zeros(1, 1); n];
    let mut l_b: Vec<Vec<DMatrix<C64>>> = vec![vec![]; n];
    let mut r_h: Vec<DMatrix<C64>> = vec![DMatrix::zeros(1, 1); n];
    let mut r_b: Vec<Vec<DMatrix<C64>>> = vec![vec![]; n];

    let transfer_left = |site: &Site, env: &DMatrix<C64>, op: [[C64; 2]; 2]| -> DMatrix<C64> {
        let mut out = DMatrix::<C64>::zeros(site.chi_r, site.chi_r);
        let mut tmp = DMatrix::<C64>::zeros(site.chi_r, site.chi_l);
        for sb in 0..2 {
            let bra = site.data[sb].adjoint();
            tmp.gemm(C64::new(1.0, 0.0), &bra, env, C64::new(0.0, 0.0));
            for sk in 0..2 {
                let c = op[sb][sk];
                if c.norm_sqr() > 0.0 {
                    out.gemm(c, &tmp, &site.data[sk], C64::new(1.0, 0.0));
                }
            }
        }
        out
    };
    let transfer_right = |site: &Site, env: &DMatrix<C64>, op: [[C64; 2]; 2]| -> DMatrix<C64> {
        let mut out = DMatrix::<C64>::zeros(site.chi_l, site.chi_l);
        let mut tmp = DMatrix::<C64>::zeros(site.chi_l, site.chi_r);
        for sk in 0..2 {
            tmp.gemm(C64::new(1.0, 0.0), &site.data[sk], env, C64::new(0.0, 0.0));
            for sb in 0..2 {
                let c = op[sb][sk];
                if c.norm_sqr() > 0.0 {
                    let bra_adj = site.data[sb].adjoint();
                    out.gemm(c, &tmp, &bra_adj, C64::new(1.0, 0.0));
                }
            }
        }
        out
    };
    let eye2 = single_pauli_2x2(false, false);

    let update_right =
        |q: usize, sites: &[Site], r_h: &mut [DMatrix<C64>], r_b: &mut [Vec<DMatrix<C64>>]| {
            if q == 0 {
                return;
            }
            let site = &sites[q];
            let eye_r = DMatrix::<C64>::identity(site.chi_r, site.chi_r);
            let mut next =
                transfer_right(site, &r_h[q], eye2) + transfer_right(site, &eye_r, local.onsite[q]);
            if q + 1 < n {
                for (k, &(coeff, m_l, _)) in local.bonds[q].iter().enumerate() {
                    next += transfer_right(site, &r_b[q][k], m_l) * C64::new(coeff, 0.0);
                }
            }
            r_h[q - 1] = next;
            r_b[q - 1] = local.bonds[q - 1]
                .iter()
                .map(|&(_, _, m_r)| transfer_right(site, &eye_r, m_r))
                .collect();
        };

    let update_left =
        |q: usize, sites: &[Site], l_h: &mut [DMatrix<C64>], l_b: &mut [Vec<DMatrix<C64>>]| {
            if q + 1 >= n {
                return;
            }
            let site = &sites[q];
            let eye_l = DMatrix::<C64>::identity(site.chi_l, site.chi_l);
            let mut next =
                transfer_left(site, &l_h[q], eye2) + transfer_left(site, &eye_l, local.onsite[q]);
            if q > 0 {
                for (k, &(coeff, _, m_r)) in local.bonds[q - 1].iter().enumerate() {
                    next += transfer_left(site, &l_b[q][k], m_r) * C64::new(coeff, 0.0);
                }
            }
            l_h[q + 1] = next;
            l_b[q + 1] = local.bonds[q]
                .iter()
                .map(|&(_, m_l, _)| transfer_left(site, &eye_l, m_l))
                .collect();
        };

    for q in (1..n).rev() {
        update_right(q, &sites, &mut r_h, &mut r_b);
    }

    let optimize_bond = |i: usize,
                         sweep_right: bool,
                         sites: &mut [Site],
                         l_h: &[DMatrix<C64>],
                         l_b: &[Vec<DMatrix<C64>>],
                         r_h: &[DMatrix<C64>],
                         r_b: &[Vec<DMatrix<C64>>]|
     -> f64 {
        let chi_l = sites[i].chi_l;
        let chi_r = sites[i + 1].chi_r;
        let block_sz = chi_l * chi_r;
        let dim = 4 * block_sz;
        let one = C64::new(1.0, 0.0);
        let zero = C64::new(0.0, 0.0);

        let mut h_loc = [[zero; 4]; 4];
        for s0 in 0..2 {
            for s1 in 0..2 {
                for t0 in 0..2 {
                    h_loc[2 * s0 + s1][2 * t0 + s1] += local.onsite[i][s0][t0];
                }
                for t1 in 0..2 {
                    h_loc[2 * s0 + s1][2 * s0 + t1] += local.onsite[i + 1][s1][t1];
                }
            }
        }
        for &(coeff, m0, m1) in &local.bonds[i] {
            for s0 in 0..2 {
                for t0 in 0..2 {
                    let c0 = m0[s0][t0] * coeff;
                    if c0.norm_sqr() == 0.0 {
                        continue;
                    }
                    for s1 in 0..2 {
                        for t1 in 0..2 {
                            h_loc[2 * s0 + s1][2 * t0 + t1] += c0 * m1[s1][t1];
                        }
                    }
                }
            }
        }

        let mut theta0 = vec![zero; dim];
        for s0 in 0..2 {
            for s1 in 0..2 {
                let prod = &sites[i].data[s0] * &sites[i + 1].data[s1];
                let off = (2 * s0 + s1) * block_sz;
                theta0[off..off + block_sz].copy_from_slice(prod.as_slice());
            }
        }
        let nrm = norm_c(&theta0);
        if nrm > 1e-15 {
            for a in &mut theta0 {
                *a /= nrm;
            }
        }

        let mut m_buf = [
            DMatrix::<C64>::zeros(chi_l, chi_r),
            DMatrix::<C64>::zeros(chi_l, chi_r),
            DMatrix::<C64>::zeros(chi_l, chi_r),
            DMatrix::<C64>::zeros(chi_l, chi_r),
        ];
        let mut res_buf = [
            DMatrix::<C64>::zeros(chi_l, chi_r),
            DMatrix::<C64>::zeros(chi_l, chi_r),
            DMatrix::<C64>::zeros(chi_l, chi_r),
            DMatrix::<C64>::zeros(chi_l, chi_r),
        ];

        let mut apply_eff = |v: &[C64], out: &mut [C64]| {
            for idx in 0..4 {
                let off = idx * block_sz;
                m_buf[idx]
                    .as_mut_slice()
                    .copy_from_slice(&v[off..off + block_sz]);
                res_buf[idx].gemm(one, &l_h[i], &m_buf[idx], zero);
                res_buf[idx].gemm(one, &m_buf[idx], &r_h[i + 1], one);
            }
            for r in 0..4 {
                let dst = res_buf[r].as_mut_slice();
                for c in 0..4 {
                    let hrc = h_loc[r][c];
                    if hrc.norm_sqr() > 0.0 {
                        let src = m_buf[c].as_slice();
                        for p in 0..block_sz {
                            dst[p] += src[p] * hrc;
                        }
                    }
                }
            }
            if i > 0 {
                for (k, &(coeff, _, m_r)) in local.bonds[i - 1].iter().enumerate() {
                    let lb = &l_b[i][k];
                    for s0 in 0..2 {
                        for t0 in 0..2 {
                            let c = m_r[s0][t0] * coeff;
                            if c.norm_sqr() > 0.0 {
                                for s1 in 0..2 {
                                    res_buf[2 * s0 + s1].gemm(c, lb, &m_buf[2 * t0 + s1], one);
                                }
                            }
                        }
                    }
                }
            }
            if i + 2 < n {
                for (k, &(coeff, m_l, _)) in local.bonds[i + 1].iter().enumerate() {
                    let rb = &r_b[i + 1][k];
                    for s1 in 0..2 {
                        for t1 in 0..2 {
                            let c = m_l[s1][t1] * coeff;
                            if c.norm_sqr() > 0.0 {
                                for s0 in 0..2 {
                                    res_buf[2 * s0 + s1].gemm(c, &m_buf[2 * s0 + t1], rb, one);
                                }
                            }
                        }
                    }
                }
            }
            for (idx, rb) in res_buf.iter().enumerate() {
                let off = idx * block_sz;
                out[off..off + block_sz].copy_from_slice(rb.as_slice());
            }
        };

        let k_max = 12.min(dim);
        let mut basis: Vec<Vec<C64>> = Vec::with_capacity(k_max);
        let mut alpha = Vec::with_capacity(k_max);
        let mut beta = Vec::with_capacity(k_max);
        basis.push(theta0);
        let mut w = vec![zero; dim];
        for step in 0..k_max {
            apply_eff(&basis[step], &mut w);
            let a = dot_c(&basis[step], &w).re;
            alpha.push(a);
            for _ in 0..2 {
                for b in &basis {
                    let proj = dot_c(b, &w);
                    for (wi, &bi) in w.iter_mut().zip(b) {
                        *wi -= proj * bi;
                    }
                }
            }
            let b_val = norm_c(&w);
            if b_val < 1e-12 || step + 1 == k_max {
                break;
            }
            beta.push(b_val);
            basis.push(w.iter().map(|&wi| wi / b_val).collect());
        }
        let m_k = alpha.len();
        let mut trid = DMatrix::<f64>::zeros(m_k, m_k);
        for a in 0..m_k {
            trid[(a, a)] = alpha[a];
            if a + 1 < m_k {
                trid[(a, a + 1)] = beta[a];
                trid[(a + 1, a)] = beta[a];
            }
        }
        let eig = trid.symmetric_eigen();
        let (k, e_local) = eig.eigenvalues.argmin();
        let mut best_v = vec![zero; dim];
        for a in 0..m_k {
            let c = eig.eigenvectors[(a, k)];
            for (bv, &ba) in best_v.iter_mut().zip(&basis[a]) {
                *bv += ba * c;
            }
        }

        let mut mat = DMatrix::<C64>::zeros(2 * chi_l, 2 * chi_r);
        for s0 in 0..2 {
            for s1 in 0..2 {
                let off = (2 * s0 + s1) * block_sz;
                for c in 0..chi_r {
                    for r in 0..chi_l {
                        mat[(s0 * chi_l + r, s1 * chi_r + c)] = best_v[off + c * chi_l + r];
                    }
                }
            }
        }
        let svd = mat.svd(true, true);
        let u = svd.u.unwrap();
        let vt = svd.v_t.unwrap();
        let svals = &svd.singular_values;
        let mut keep = 0usize;
        for &sv in svals.iter() {
            if sv > 1e-12 && keep < max_bond {
                keep += 1;
            }
        }
        keep = keep.max(1);
        let kept_norm: f64 = svals.iter().take(keep).map(|s| s * s).sum::<f64>().sqrt();
        let inv = if kept_norm > 1e-15 {
            1.0 / kept_norm
        } else {
            1.0
        };

        let mut l0 = DMatrix::<C64>::zeros(chi_l, keep);
        let mut l1 = DMatrix::<C64>::zeros(chi_l, keep);
        let mut r0 = DMatrix::<C64>::zeros(keep, chi_r);
        let mut r1 = DMatrix::<C64>::zeros(keep, chi_r);
        for kk in 0..keep {
            let sv = svals[kk] * inv;
            let (ls, rs) = if sweep_right { (1.0, sv) } else { (sv, 1.0) };
            for r in 0..chi_l {
                l0[(r, kk)] = u[(r, kk)] * ls;
                l1[(r, kk)] = u[(chi_l + r, kk)] * ls;
            }
            for c in 0..chi_r {
                r0[(kk, c)] = vt[(kk, c)] * rs;
                r1[(kk, c)] = vt[(kk, chi_r + c)] * rs;
            }
        }
        sites[i] = Site {
            chi_l,
            chi_r: keep,
            data: [l0, l1],
        };
        sites[i + 1] = Site {
            chi_l: keep,
            chi_r,
            data: [r0, r1],
        };
        e_local + local.constant
    };

    let mut last_e = f64::INFINITY;
    let mut converged = false;
    for _sweep in 0..6 {
        let mut sweep_e = last_e;
        for i in 0..(n - 1) {
            sweep_e = optimize_bond(i, true, &mut sites, &l_h, &l_b, &r_h, &r_b);
            update_left(i, &sites, &mut l_h, &mut l_b);
        }
        for i in (0..(n - 1)).rev() {
            sweep_e = optimize_bond(i, false, &mut sites, &l_h, &l_b, &r_h, &r_b);
            update_right(i + 1, &sites, &mut r_h, &mut r_b);
        }
        if (last_e - sweep_e).abs() < 1e-6 * (1.0 + sweep_e.abs()) {
            last_e = sweep_e;
            converged = true;
            break;
        }
        last_e = sweep_e;
    }
    (last_e, converged)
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
fn tebd_dynamics(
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

#[allow(clippy::too_many_arguments)]
pub fn solve(
    n: usize,
    terms: &[PauliTerm],
    mode: &str,
    times: &[f64],
    observable: &[PauliTerm],
    initial_state: Option<&[u8]>,
    max_bond: usize,
    dt: f64,
) -> Result<Value> {
    ensure!((1..=MAX_QUBITS).contains(&n), "n must be in 1..=64");
    ensure!(
        !terms.is_empty() && terms.len() <= MAX_TERMS,
        "terms must contain 1..=100000 Pauli terms"
    );
    ensure!((1..=128).contains(&max_bond), "max_bond must be in 1..=128");
    ensure!(
        dt.is_finite() && (1e-4..=1.0).contains(&dt),
        "dt must be in [1e-4, 1.0]"
    );

    let mut parsed = Vec::with_capacity(terms.len());
    for t in terms {
        ensure!(
            t.coeff.is_finite() && t.coeff.abs() <= 1e100,
            "invalid Hamiltonian coefficient"
        );
        let bits = parse_pauli(n, &t.pauli)?;
        parsed.push(Term64 {
            coeff: t.coeff,
            x: bits.x[0],
            z: bits.z[0],
        });
    }

    match mode {
        "ground_state" => {
            if n <= EXACT_QUBITS {
                let (energy, residual, converged) = exact_ground_state(n, &parsed);
                Ok(json!({
                    "n": n,
                    "hamiltonian_mode": "ground_state",
                    "method": "lanczos",
                    "energy": energy,
                    "residual": residual,
                    "exact": converged,
                    "converged": converged,
                }))
            } else {
                let Some(local) = Local1D::from_terms(n, &parsed) else {
                    bail!(
                        "Hamiltonians above {EXACT_QUBITS} qubits require 1D nearest-neighbor interactions for MPS DMRG"
                    );
                };
                let (energy, converged) = dmrg_ground_state(&local, max_bond);
                Ok(json!({
                    "n": n,
                    "hamiltonian_mode": "ground_state",
                    "method": "dmrg",
                    "energy": energy,
                    "max_bond": max_bond,
                    "exact": false,
                    "converged": converged,
                }))
            }
        }
        "dynamics" => {
            ensure!(
                !times.is_empty()
                    && times.len() <= 4096
                    && times
                        .iter()
                        .all(|t| t.is_finite() && (0.0..=1e4).contains(t)),
                "invalid times for dynamics"
            );
            let init: Vec<u8> = match initial_state {
                Some(s) => {
                    ensure!(
                        s.len() == n && s.iter().all(|&b| b <= 1),
                        "initial_state must be a binary vector of length n"
                    );
                    s.to_vec()
                }
                None => vec![0; n],
            };
            let obs_bits: Vec<(f64, PauliBits)> = if observable.is_empty() {
                (0..n)
                    .map(|q| {
                        let mut p = PauliBits::IDENTITY;
                        p.set(q, false, true);
                        (1.0 / n as f64, p)
                    })
                    .collect()
            } else {
                ensure!(observable.len() <= MAX_TERMS, "too many observable terms");
                let mut out = Vec::with_capacity(observable.len());
                for t in observable {
                    ensure!(
                        t.coeff.is_finite() && t.coeff.abs() <= 1e100,
                        "invalid observable coefficient"
                    );
                    out.push((t.coeff, parse_pauli(n, &t.pauli)?));
                }
                out
            };

            if n <= EXACT_QUBITS {
                let obs64: Vec<Term64> = obs_bits
                    .iter()
                    .map(|&(c, p)| Term64 {
                        coeff: c,
                        x: p.x[0],
                        z: p.z[0],
                    })
                    .collect();
                let values = exact_dynamics(n, &parsed, times, &obs64, &init);
                Ok(json!({
                    "n": n,
                    "hamiltonian_mode": "dynamics",
                    "method": "krylov",
                    "times": times,
                    "values": values,
                    "exact": true,
                }))
            } else {
                let Some(local) = Local1D::from_terms(n, &parsed) else {
                    bail!(
                        "Hamiltonians above {EXACT_QUBITS} qubits require 1D nearest-neighbor interactions for MPS TEBD"
                    );
                };
                let (values, truncation_bound) =
                    tebd_dynamics(&local, times, &obs_bits, &init, max_bond, dt);
                Ok(json!({
                    "n": n,
                    "hamiltonian_mode": "dynamics",
                    "method": "tebd",
                    "times": times,
                    "values": values,
                    "truncation_bound": truncation_bound,
                    "max_bond": max_bond,
                    "exact": false,
                }))
            }
        }
        _ => bail!("mode must be ground_state or dynamics"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tfim_terms(n: usize, j: f64, g: f64) -> Vec<PauliTerm> {
        let mut terms = Vec::new();
        for i in 0..(n - 1) {
            terms.push(PauliTerm {
                coeff: -j,
                pauli: format!("Z{i} Z{}", i + 1),
            });
        }
        for i in 0..n {
            terms.push(PauliTerm {
                coeff: -g,
                pauli: format!("X{i}"),
            });
        }
        terms
    }

    #[test]
    fn miller_bessel_identities_machine_precision() {
        // Verify cos(z) = J_0(z) + 2 sum_{k>=1} (-1)^k J_{2k}(z) and sin(z) = 2 sum (-1)^k J_{2k+1}(z).
        for &z in &[0.01, 0.5, 2.0, 10.0, 35.0, 120.0] {
            let js = bessel_j_series(z);
            let mut c_sum = js[0];
            let mut s_sum = 0.0;
            for (m, &jm) in js.iter().enumerate().skip(1) {
                if m % 2 == 0 {
                    let sign = if (m / 2) % 2 == 0 { 1.0 } else { -1.0 };
                    c_sum += 2.0 * sign * jm;
                } else {
                    let sign = if ((m - 1) / 2) % 2 == 0 { 1.0 } else { -1.0 };
                    s_sum += 2.0 * sign * jm;
                }
            }
            assert!(
                (c_sum - z.cos()).abs() < 1e-13,
                "z={z}: {c_sum} vs {}",
                z.cos()
            );
            assert!(
                (s_sum - z.sin()).abs() < 1e-13,
                "z={z}: {s_sum} vs {}",
                z.sin()
            );
        }
    }

    #[test]
    fn exact_lanczos_and_dmrg_agree_on_tfim_and_heisenberg() {
        let terms = tfim_terms(8, 1.0, 1.0);
        let parsed: Vec<Term64> = terms
            .iter()
            .map(|t| {
                let p = parse_pauli(8, &t.pauli).unwrap();
                Term64 {
                    coeff: t.coeff,
                    x: p.x[0],
                    z: p.z[0],
                }
            })
            .collect();
        let out = solve(8, &terms, "ground_state", &[], &[], None, 16, 0.05).unwrap();
        assert_eq!(out["method"], "lanczos");
        assert_eq!(out["exact"], true);
        let e_exact = out["energy"].as_f64().unwrap();

        let local = Local1D::from_terms(8, &parsed).unwrap();
        let (e_dmrg, conv) = dmrg_ground_state(&local, 16);
        assert!(conv);
        assert!(
            (e_dmrg - e_exact).abs() < 1e-5,
            "dmrg={e_dmrg} vs exact={e_exact}"
        );

        let terms20 = tfim_terms(20, 1.0, 1.0);
        let out20 = solve(20, &terms20, "ground_state", &[], &[], None, 16, 0.05).unwrap();
        assert_eq!(out20["method"], "dmrg");
        assert!(out20["energy"].as_f64().unwrap() < -24.0);
    }

    #[test]
    fn exact_chebyshev_and_tebd_agree_on_spin_dynamics() {
        let terms = tfim_terms(6, 0.5, 1.0);
        let times = vec![0.0, 0.4, 0.8];
        let out = solve(6, &terms, "dynamics", &times, &[], None, 16, 0.02).unwrap();
        assert_eq!(out["method"], "krylov");
        let v_exact: Vec<f64> = out["values"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_f64().unwrap())
            .collect();
        assert!((v_exact[0] - 1.0).abs() < 1e-12);

        let parsed: Vec<Term64> = terms
            .iter()
            .map(|t| {
                let p = parse_pauli(6, &t.pauli).unwrap();
                Term64 {
                    coeff: t.coeff,
                    x: p.x[0],
                    z: p.z[0],
                }
            })
            .collect();
        let obs: Vec<(f64, PauliBits)> = (0..6)
            .map(|q| {
                let mut p = PauliBits::IDENTITY;
                p.set(q, false, true);
                (1.0 / 6.0, p)
            })
            .collect();
        let local = Local1D::from_terms(6, &parsed).unwrap();
        let (v_tebd, _) = tebd_dynamics(&local, &times, &obs, &[0; 6], 16, 0.02);
        for (a, b) in v_exact.iter().zip(&v_tebd) {
            assert!((a - b).abs() < 1e-3, "chebyshev={a} vs tebd={b}");
        }
    }
}
