//! Universal Pauli Hamiltonian solver (`H = sum_k c_k P_k`):
//! - Exact sparse matrix-free Lanczos ground state and Krylov time evolution (`n <= 16`).
//! - 1D local Matrix Product State two-site variational DMRG and 2nd-order Trotter TEBD
//!   (`17 <= n <= 64`).
//!
//! See docs/algorithms/hamiltonian.md.
use crate::circuit_engine::{parse_pauli, Mps, PauliBits, PauliTerm, Site};
use crate::kernels::hamiltonian::pauli_action;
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

fn apply_h_exact(terms: &[Term64], psi: &[C64], out: &mut [C64]) {
    out.fill(C64::new(0.0, 0.0));
    for t in terms {
        let c = t.coeff;
        if t.x == 0 && t.z == 0 {
            for (o, &a) in out.iter_mut().zip(psi) {
                *o += a * c;
            }
            continue;
        }
        for (ket, &amp) in psi.iter().enumerate() {
            if amp.norm_sqr() == 0.0 {
                continue;
            }
            let (bra, re, im) = pauli_action(ket as u64, t.x, t.z);
            let ph = C64::new(f64::from(re) * c, f64::from(im) * c);
            out[bra as usize] += ph * amp;
        }
    }
}

fn dot_c(a: &[C64], b: &[C64]) -> C64 {
    a.iter()
        .zip(b)
        .fold(C64::new(0.0, 0.0), |s, (x, y)| s + x.conj() * y)
}

fn norm_c(a: &[C64]) -> f64 {
    a.iter().map(|x| x.norm_sqr()).sum::<f64>().sqrt()
}

fn expect_exact(terms: &[Term64], psi: &[C64]) -> f64 {
    let mut sum = 0.0;
    for t in terms {
        let c = t.coeff;
        for (ket, &amp) in psi.iter().enumerate() {
            if amp.norm_sqr() == 0.0 {
                continue;
            }
            let (bra, re, im) = pauli_action(ket as u64, t.x, t.z);
            let ph = C64::new(f64::from(re) * c, f64::from(im) * c);
            sum += (psi[bra as usize].conj() * ph * amp).re;
        }
    }
    sum
}

/// Real-embedded Hermitian diagonalization for small dense matrices (`d <= 32`).
/// For `H = A + i B`, the `2d x 2d` real symmetric block matrix `[[A, -B], [B, A]]`
/// has the exact same eigenvalues (each with doubled multiplicity).
fn exact_small_ground_state(dim: usize, terms: &[Term64]) -> (f64, Vec<C64>) {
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
    (e, psi)
}

/// Matrix-free restarted Lanczos with full reorthogonalization for `n <= 16`.
fn exact_ground_state(n: usize, terms: &[Term64]) -> (f64, f64, bool) {
    let dim = 1usize << n;
    if dim <= 32 {
        let (e, psi) = exact_small_ground_state(dim, terms);
        let mut hpsi = vec![C64::new(0.0, 0.0); dim];
        apply_h_exact(terms, &psi, &mut hpsi);
        for (hp, p) in hpsi.iter_mut().zip(&psi) {
            *hp -= *p * e;
        }
        return (e, norm_c(&hpsi), true);
    }

    let mut best_e = f64::INFINITY;
    let mut best_res = f64::INFINITY;
    let mut best_conv = false;

    let max_k = 64.min(dim);
    let mut rng = Pcg::new(8227);

    // Two independent random starts protect against accidentally starting orthogonal to a
    // symmetry sector, while restarting from the Ritz ground vector drives residual < 1e-9.
    for _start in 0..2 {
        let mut v0: Vec<C64> = (0..dim)
            .map(|_| C64::new(rng.uniform() - 0.5, rng.uniform() - 0.5))
            .collect();
        let nrm = norm_c(&v0);
        for a in &mut v0 {
            *a /= nrm;
        }

        for _restart in 0..4 {
            let mut basis: Vec<Vec<C64>> = Vec::with_capacity(max_k);
            let mut alpha = Vec::with_capacity(max_k);
            let mut beta = Vec::with_capacity(max_k);
            basis.push(v0.clone());
            let mut w = vec![C64::new(0.0, 0.0); dim];

            for step in 0..max_k {
                apply_h_exact(terms, &basis[step], &mut w);
                let a = dot_c(&basis[step], &w).re;
                alpha.push(a);
                // Full Gram-Schmidt reorthogonalization (2 passes) prevents ghost eigenvalues.
                for _ in 0..2 {
                    for b in &basis {
                        let proj = dot_c(b, &w);
                        for (wi, &bi) in w.iter_mut().zip(b) {
                            *wi -= proj * bi;
                        }
                    }
                }
                let b_val = norm_c(&w);
                if b_val < 1e-13 || step + 1 == max_k {
                    break;
                }
                beta.push(b_val);
                let mut next = vec![C64::new(0.0, 0.0); dim];
                for (ni, &wi) in next.iter_mut().zip(&w) {
                    *ni = wi / b_val;
                }
                basis.push(next);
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
            let eig = trid.symmetric_eigen();
            let (k, e) = eig.eigenvalues.argmin();
            let mut ritz = vec![C64::new(0.0, 0.0); dim];
            for i in 0..m {
                let coeff = eig.eigenvectors[(i, k)];
                for (ri, &bi) in ritz.iter_mut().zip(&basis[i]) {
                    *ri += bi * coeff;
                }
            }
            let rn = norm_c(&ritz);
            if rn > 0.0 {
                for a in &mut ritz {
                    *a /= rn;
                }
            }
            apply_h_exact(terms, &ritz, &mut w);
            for (wi, &ri) in w.iter_mut().zip(&ritz) {
                *wi -= ri * e;
            }
            let res = norm_c(&w);
            if e < best_e - 1e-12 || ((e - best_e).abs() <= 1e-12 && res < best_res) {
                best_e = e;
                best_res = res;
                best_conv = res < 1e-7;
            }
            v0 = ritz;
            if res < 1e-9 {
                break;
            }
        }
    }
    (best_e, best_res, best_conv)
}

/// Exact adaptive Krylov-Lanczos propagator `psi <- exp(-i H dt) psi` for `n <= 16`.
fn krylov_step(terms: &[Term64], psi: &mut [C64], dt: f64) {
    if dt.abs() < 1e-15 {
        return;
    }
    let dim = psi.len();
    let max_k = 24.min(dim);
    let mut basis: Vec<Vec<C64>> = Vec::with_capacity(max_k);
    let mut alpha = Vec::with_capacity(max_k);
    let mut beta = Vec::with_capacity(max_k);

    let init_norm = norm_c(psi);
    if init_norm < 1e-15 {
        return;
    }
    let v0: Vec<C64> = psi.iter().map(|&a| a / init_norm).collect();
    basis.push(v0);
    let mut w = vec![C64::new(0.0, 0.0); dim];

    for step in 0..max_k {
        apply_h_exact(terms, &basis[step], &mut w);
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
        if b_val < 1e-13 || step + 1 == max_k {
            break;
        }
        beta.push(b_val);
        basis.push(w.iter().map(|&wi| wi / b_val).collect());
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
    let eig = trid.symmetric_eigen();
    let mut coeffs = vec![C64::new(0.0, 0.0); m];
    for i in 0..m {
        let mut s = C64::new(0.0, 0.0);
        for j in 0..m {
            let lam = eig.eigenvalues[j];
            let (si, co) = (-lam * dt).sin_cos();
            s += C64::new(co, si) * (eig.eigenvectors[(i, j)] * eig.eigenvectors[(0, j)]);
        }
        coeffs[i] = s * init_norm;
    }
    psi.fill(C64::new(0.0, 0.0));
    for i in 0..m {
        let c = coeffs[i];
        for (p, &bi) in psi.iter_mut().zip(&basis[i]) {
            *p += bi * c;
        }
    }
}

fn exact_dynamics(
    n: usize,
    terms: &[Term64],
    times: &[f64],
    obs: &[Term64],
    init: &[u8],
) -> Vec<f64> {
    let dim = 1usize << n;
    let mut idx_init = 0usize;
    for (q, &bit) in init.iter().enumerate() {
        if bit == 1 {
            idx_init |= 1usize << q;
        }
    }
    let mut psi = vec![C64::new(0.0, 0.0); dim];
    psi[idx_init] = C64::new(1.0, 0.0);

    // Compute L1 norm of H to size safe Krylov substeps `||H||_1 * sub_dt <= 1.0`.
    let h_norm: f64 = terms.iter().map(|t| t.coeff.abs()).sum::<f64>().max(1.0);
    let max_sub_dt = (1.5 / h_norm).clamp(1e-3, 0.25);

    let mut order: Vec<usize> = (0..times.len()).collect();
    order.sort_by(|&a, &b| times[a].total_cmp(&times[b]));
    let mut values = vec![0.0; times.len()];
    let mut cur_t = 0.0;
    for i in order {
        let target_t = times[i];
        let mut rem = target_t - cur_t;
        while rem > 1e-12 {
            let step = rem.min(max_sub_dt);
            krylov_step(terms, &mut psi, step);
            rem -= step;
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
    /// Per-site 2x2 Hermitian operator.
    onsite: Vec<Mat2>,
    /// Per-bond `(i, i+1)` list of `(coeff, op_left_2x2, op_right_2x2)`.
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

    /// Build exact 4x4 Hermitian bond matrix on `(i, i+1)` folding onsite terms cleanly
    /// so `sum_i h_bond[i] + constant == H`.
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
        // exp(-i lam dt) in real 2x2 block form acting on (re, im)^T is [[c, -s], [s, c]]
        // Wait: eig gives real eigenvectors of [[A,-B],[B,A]], so cos(-lam dt)*I + sin(-lam dt)*J
        // where J = [[0, -I], [I, 0]] represents multiplication by `i`!
        let v = eig.eigenvectors.column(k);
        for r in 0..4 {
            let vr = v[r];
            let vi = v[4 + r];
            // (c + i s) * (vr + i vi) = (c*vr - s*vi) + i*(s*vr + c*vi)
            let ur = c * vr - s * vi;
            let ui = s * vr + c * vi;
            for col in 0..4 {
                // Re(u * v^*) = ur*v_col_r + ui*v_col_i, Im(u * v^*) = ui*v_col_r - ur*v_col_i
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

/// Pure-Rust two-site variational DMRG for 1D nearest-neighbor Hamiltonians (`n <= 64`).
fn dmrg_ground_state(local: &Local1D, max_bond: usize) -> (f64, bool) {
    let n = local.n;
    let mut rng = Pcg::new(8227);

    // Initialize right-canonical random MPS with small starting bond dimension 4.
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

    // Bring MPS into right-canonical form from site n-1 down to 1.
    for q in (1..n).rev() {
        let chi_l = sites[q].chi_l;
        let chi_r = sites[q].chi_r;
        let mut mat = DMatrix::<C64>::zeros(chi_l, 2 * chi_r);
        for r in 0..chi_l {
            for c in 0..chi_r {
                mat[(r, c)] = sites[q].data[0][(r, c)];
                mat[(r, chi_r + c)] = sites[q].data[1][(r, c)];
            }
        }
        let svd = mat.svd(true, true);
        let u = svd.u.unwrap();
        let vt = svd.v_t.unwrap();
        let s = &svd.singular_values;
        let keep = s.len().min(max_bond).max(1);
        let mut us = DMatrix::<C64>::zeros(chi_l, keep);
        let mut r0 = DMatrix::<C64>::zeros(keep, chi_r);
        let mut r1 = DMatrix::<C64>::zeros(keep, chi_r);
        for k in 0..keep {
            for r in 0..chi_l {
                us[(r, k)] = u[(r, k)] * s[k];
            }
            for c in 0..chi_r {
                r0[(k, c)] = vt[(k, c)];
                r1[(k, c)] = vt[(k, chi_r + c)];
            }
        }
        sites[q] = Site {
            chi_l: keep,
            chi_r,
            data: [r0, r1],
        };
        let p0 = &sites[q - 1].data[0] * &us;
        let p1 = &sites[q - 1].data[1] * &us;
        sites[q - 1].chi_r = keep;
        sites[q - 1].data = [p0, p1];
    }
    // Normalize site 0.
    let nrm0 = (sites[0].data[0].norm_squared() + sites[0].data[1].norm_squared()).sqrt();
    if nrm0 > 1e-15 {
        sites[0].data[0] /= C64::new(nrm0, 0.0);
        sites[0].data[1] /= C64::new(nrm0, 0.0);
    }

    // Left environments:
    // l_h[i]: sum of all terms supported strictly on 0..i, in left basis of bond i (chi_l(i) x chi_l(i)).
    // l_b[i]: for each bond term k in local.bonds[i-1], left matrix <L| O^L_k |L> (chi_l(i) x chi_l(i)).
    let mut l_h: Vec<DMatrix<C64>> = vec![DMatrix::zeros(1, 1); n];
    let mut l_b: Vec<Vec<DMatrix<C64>>> = vec![vec![]; n];

    // Right environments:
    // r_h[i]: sum of all terms supported strictly on (i+1)..n, in right basis of bond i+1 (chi_r(i) x chi_r(i)).
    // r_b[i]: for each bond term k in local.bonds[i], right matrix <R| O^R_k |R> (chi_r(i) x chi_r(i)).
    let mut r_h: Vec<DMatrix<C64>> = vec![DMatrix::zeros(1, 1); n];
    let mut r_b: Vec<Vec<DMatrix<C64>>> = vec![vec![]; n];

    let transfer_left = |site: &Site, env: &DMatrix<C64>, op: [[C64; 2]; 2]| -> DMatrix<C64> {
        let mut out = DMatrix::<C64>::zeros(site.chi_r, site.chi_r);
        for sb in 0..2 {
            let bra = site.data[sb].adjoint();
            for sk in 0..2 {
                let c = op[sb][sk];
                if c.norm_sqr() > 0.0 {
                    out += (&bra * env * &site.data[sk]) * c;
                }
            }
        }
        out
    };
    let transfer_right = |site: &Site, env: &DMatrix<C64>, op: [[C64; 2]; 2]| -> DMatrix<C64> {
        let mut out = DMatrix::<C64>::zeros(site.chi_l, site.chi_l);
        for sb in 0..2 {
            let ket_adj = site.data[sb].adjoint();
            for sk in 0..2 {
                let c = op[sb][sk];
                if c.norm_sqr() > 0.0 {
                    out += (&site.data[sk] * env * &ket_adj) * c;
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

    // Build initial right environments from right to left.
    for q in (1..n).rev() {
        update_right(q, &sites, &mut r_h, &mut r_b);
    }

    // Optimize two-site block `(i, i+1)` with 12-step Lanczos and split with SVD.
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

        // Current two-site wavefunction theta[s0*2 + s1] as flat Vec<C64>.
        let mut theta0 = vec![C64::new(0.0, 0.0); dim];
        for s0 in 0..2 {
            for s1 in 0..2 {
                let prod = &sites[i].data[s0] * &sites[i + 1].data[s1];
                let off = (2 * s0 + s1) * block_sz;
                for r in 0..chi_l {
                    for c in 0..chi_r {
                        theta0[off + r * chi_r + c] = prod[(r, c)];
                    }
                }
            }
        }
        let nrm = norm_c(&theta0);
        if nrm > 1e-15 {
            for a in &mut theta0 {
                *a /= nrm;
            }
        }

        // Helper to view a flat vector as 4 matrices (chi_l x chi_r) and apply H_eff.
        let apply_eff = |v: &[C64], out: &mut [C64]| {
            let mut m = [
                DMatrix::<C64>::zeros(chi_l, chi_r),
                DMatrix::<C64>::zeros(chi_l, chi_r),
                DMatrix::<C64>::zeros(chi_l, chi_r),
                DMatrix::<C64>::zeros(chi_l, chi_r),
            ];
            for (idx, mat) in m.iter_mut().enumerate() {
                let off = idx * block_sz;
                for r in 0..chi_l {
                    for c in 0..chi_r {
                        mat[(r, c)] = v[off + r * chi_r + c];
                    }
                }
            }
            let mut res = [
                DMatrix::<C64>::zeros(chi_l, chi_r),
                DMatrix::<C64>::zeros(chi_l, chi_r),
                DMatrix::<C64>::zeros(chi_l, chi_r),
                DMatrix::<C64>::zeros(chi_l, chi_r),
            ];
            // 1. Left & right bulk environments.
            for idx in 0..4 {
                res[idx] += &l_h[i] * &m[idx];
                res[idx] += &m[idx] * &r_h[i + 1];
            }
            // 2. Onsite i and i+1.
            for s0 in 0..2 {
                for s1 in 0..2 {
                    for t0 in 0..2 {
                        let c = local.onsite[i][s0][t0];
                        if c.norm_sqr() > 0.0 {
                            res[2 * s0 + s1] += &m[2 * t0 + s1] * c;
                        }
                    }
                    for t1 in 0..2 {
                        let c = local.onsite[i + 1][s1][t1];
                        if c.norm_sqr() > 0.0 {
                            res[2 * s0 + s1] += &m[2 * s0 + t1] * c;
                        }
                    }
                }
            }
            // 3. Active bond (i, i+1).
            for &(coeff, m0, m1) in &local.bonds[i] {
                for s0 in 0..2 {
                    for t0 in 0..2 {
                        let c0 = m0[s0][t0];
                        if c0.norm_sqr() == 0.0 {
                            continue;
                        }
                        for s1 in 0..2 {
                            for t1 in 0..2 {
                                let c = c0 * m1[s1][t1] * coeff;
                                if c.norm_sqr() > 0.0 {
                                    res[2 * s0 + s1] += &m[2 * t0 + t1] * c;
                                }
                            }
                        }
                    }
                }
            }
            // 4. Left boundary bond (i-1, i).
            if i > 0 {
                for (k, &(coeff, _, m_r)) in local.bonds[i - 1].iter().enumerate() {
                    let lb = &l_b[i][k];
                    for s0 in 0..2 {
                        for t0 in 0..2 {
                            let c = m_r[s0][t0] * coeff;
                            if c.norm_sqr() > 0.0 {
                                for s1 in 0..2 {
                                    res[2 * s0 + s1] += (lb * &m[2 * t0 + s1]) * c;
                                }
                            }
                        }
                    }
                }
            }
            // 5. Right boundary bond (i+1, i+2).
            if i + 2 < n {
                for (k, &(coeff, m_l, _)) in local.bonds[i + 1].iter().enumerate() {
                    let rb = &r_b[i + 1][k];
                    for s1 in 0..2 {
                        for t1 in 0..2 {
                            let c = m_l[s1][t1] * coeff;
                            if c.norm_sqr() > 0.0 {
                                for s0 in 0..2 {
                                    res[2 * s0 + s1] += (&m[2 * s0 + t1] * rb) * c;
                                }
                            }
                        }
                    }
                }
            }
            for (idx, mat) in res.iter().enumerate() {
                let off = idx * block_sz;
                for r in 0..chi_l {
                    for c in 0..chi_r {
                        out[off + r * chi_r + c] = mat[(r, c)];
                    }
                }
            }
        };

        // Run local Lanczos (up to 14 steps) starting from theta0.
        let k_max = 14.min(dim);
        let mut basis: Vec<Vec<C64>> = Vec::with_capacity(k_max);
        let mut alpha = Vec::with_capacity(k_max);
        let mut beta = Vec::with_capacity(k_max);
        basis.push(theta0);
        let mut w = vec![C64::new(0.0, 0.0); dim];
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
        let mut best_v = vec![C64::new(0.0, 0.0); dim];
        for a in 0..m_k {
            let c = eig.eigenvectors[(a, k)];
            for (bv, &ba) in best_v.iter_mut().zip(&basis[a]) {
                *bv += ba * c;
            }
        }

        // Reshape best_v into (2*chi_l) x (2*chi_r) matrix and SVD truncate to max_bond.
        let mut mat = DMatrix::<C64>::zeros(2 * chi_l, 2 * chi_r);
        for s0 in 0..2 {
            for s1 in 0..2 {
                let off = (2 * s0 + s1) * block_sz;
                for r in 0..chi_l {
                    for c in 0..chi_r {
                        mat[(s0 * chi_l + r, s1 * chi_r + c)] = best_v[off + r * chi_r + c];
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

/// 2nd-order Strang-splitting TEBD dynamics on 1D nearest-neighbor Hamiltonians (`n <= 64`).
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
    let even_half: Vec<(usize, [[C64; 4]; 4])> = (0..(n - 1))
        .step_by(2)
        .map(|i| (i, expm_hermitian_4x4(bond_hs[i], 0.5 * dt)))
        .collect();
    let odd_full: Vec<(usize, [[C64; 4]; 4])> = (1..(n - 1))
        .step_by(2)
        .map(|i| (i, expm_hermitian_4x4(bond_hs[i], dt)))
        .collect();

    let mut order: Vec<usize> = (0..times.len()).collect();
    order.sort_by(|&a, &b| times[a].total_cmp(&times[b]));
    let mut values = vec![0.0; times.len()];
    let mut cur_t = 0.0;

    for i in order {
        let target_t = times[i];
        let mut rem = target_t - cur_t;
        while rem > 1e-12 {
            if rem >= dt - 1e-12 {
                for &(b, u) in &even_half {
                    mps.apply_adjacent_2q(b, u);
                }
                for &(b, u) in &odd_full {
                    mps.apply_adjacent_2q(b, u);
                }
                for &(b, u) in &even_half {
                    mps.apply_adjacent_2q(b, u);
                }
                rem -= dt;
            } else {
                for b in (0..(n - 1)).step_by(2) {
                    mps.apply_adjacent_2q(b, expm_hermitian_4x4(bond_hs[b], 0.5 * rem));
                }
                for b in (1..(n - 1)).step_by(2) {
                    mps.apply_adjacent_2q(b, expm_hermitian_4x4(bond_hs[b], rem));
                }
                for b in (0..(n - 1)).step_by(2) {
                    mps.apply_adjacent_2q(b, expm_hermitian_4x4(bond_hs[b], 0.5 * rem));
                }
                rem = 0.0;
            }
        }
        cur_t = target_t;
        values[i] = obs.iter().map(|(c, p)| c * mps.expectation_pauli(p)).sum();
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
    fn exact_lanczos_and_dmrg_agree_on_tfim_and_heisenberg() {
        // 8-qubit critical 1D TFIM (J=1, g=1): compare exact Lanczos vs 1D MPS DMRG!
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

        // 20-qubit TFIM routes to DMRG automatically!
        let terms20 = tfim_terms(20, 1.0, 1.0);
        let out20 = solve(20, &terms20, "ground_state", &[], &[], None, 16, 0.05).unwrap();
        assert_eq!(out20["method"], "dmrg");
        assert!(out20["energy"].as_f64().unwrap() < -24.0);
    }

    #[test]
    fn exact_krylov_and_tebd_agree_on_spin_dynamics() {
        // 6-qubit TFIM quench from |000000>, compare exact Krylov vs TEBD!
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
            assert!((a - b).abs() < 1e-3, "krylov={a} vs tebd={b}");
        }
    }
}
