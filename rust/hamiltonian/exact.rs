//! Exact n <= 16 Pauli Hamiltonian solver: Fino-Algazi (1976) FWHT diagonal builder,
//! x_mask-coalesced Hermitian pair streaming, real even-Y & complex preallocated Lanczos,
//! Miller (1952) backward Bessel series, and Tal-Ezer & Kosloff (1984) 2-vector Chebyshev
//! quantum dynamics with Gershgorin/Lanczos norm-guard fallback.
//! See docs/algorithms/hamiltonian.md and https://github.com/Porismo/Perf-Canon.
use super::{Term64, C64};
use crate::circuit_engine::tql2;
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

enum XGroup {
    /// Single pure-X term (`z_mask == 0`, zero parity pops!).
    PureX {
        x_mask: usize,
        msb: usize,
        re: f64,
        im: f64,
    },
    /// Coalesced real 2-qubit `a X_u X_v + b Y_u Y_v` (`entries = {z=0, z=x_mask}`).
    /// When `c_same == 0` (isotropic Heisenberg `XX + YY`), touches only `dim / 4` states
    /// with zero branches and zero `count_ones()`.
    HeisenbergFlip {
        msb: usize,
        bit_lo: usize,
        c_diff: f64,
        c_same: f64,
    },
    /// Single term with non-zero `z_mask`, stride-blocked over `dim / 2` states.
    SingleZ {
        x_mask: usize,
        msb: usize,
        z_mask: usize,
        re: f64,
        im: f64,
    },
    /// General coalesced `x_mask` group, stride-blocked over `dim / 2` states.
    General {
        x_mask: usize,
        msb: usize,
        entries: Vec<OffEntry>,
    },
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
            let msb = 1usize << (63 - x_mask.leading_zeros());
            let mut entries = Vec::new();
            while i < off_raw.len() && off_raw[i].0 == x_mask {
                entries.push(off_raw[i].1);
                i += 1;
            }
            let x_u = x_mask as usize;
            let group = if entries.len() == 1 {
                let e = entries[0];
                if e.z_mask == 0 {
                    XGroup::PureX {
                        x_mask: x_u,
                        msb,
                        re: e.re,
                        im: e.im,
                    }
                } else {
                    XGroup::SingleZ {
                        x_mask: x_u,
                        msb,
                        z_mask: e.z_mask as usize,
                        re: e.re,
                        im: e.im,
                    }
                }
            } else if is_real
                && entries.len() == 2
                && x_mask.count_ones() == 2
                && ((entries[0].z_mask == 0 && entries[1].z_mask == x_mask)
                    || (entries[1].z_mask == 0 && entries[0].z_mask == x_mask))
            {
                let (c0, c1) = if entries[0].z_mask == 0 {
                    (entries[0].re, entries[1].re)
                } else {
                    (entries[1].re, entries[0].re)
                };
                let bit_lo = x_u ^ msb;
                XGroup::HeisenbergFlip {
                    msb,
                    bit_lo,
                    c_diff: c0 - c1,
                    c_same: c0 + c1,
                }
            } else {
                XGroup::General {
                    x_mask: x_u,
                    msb,
                    entries,
                }
            };
            groups.push(group);
        }

        Self {
            dim,
            is_real,
            h_l1: h_l1.max(1e-6),
            diag,
            groups,
        }
    }

    /// Real `f64` matrix-vector product (for even-Y real Hamiltonians: 2x less RAM, 4x fewer FLOPs)
    /// with branchless contiguous stride-blocked loops and `dim/4` Heisenberg `XX+YY` dispatch.
    fn apply_real(&self, psi: &[f64], out: &mut [f64]) {
        for ((o, &d), &p) in out.iter_mut().zip(&self.diag).zip(psi) {
            *o = d * p;
        }
        let dim = self.dim;
        for g in &self.groups {
            match g {
                &XGroup::PureX {
                    x_mask, msb, re, ..
                } => {
                    let step = msb << 1;
                    if x_mask == msb {
                        // Single-qubit X_q: contiguous slice pairs `(base..base+msb, base+msb..base+2*msb)`.
                        let mut base = 0;
                        while base < dim {
                            let (p_lo, p_hi) =
                                (&psi[base..base + msb], &psi[base + msb..base + step]);
                            let (o_lo, o_hi) = out[base..base + step].split_at_mut(msb);
                            for k in 0..msb {
                                o_hi[k] += re * p_lo[k];
                                o_lo[k] += re * p_hi[k];
                            }
                            base += step;
                        }
                    } else {
                        let mut base = 0;
                        while base < dim {
                            for ket in base..(base + msb) {
                                let bra = ket ^ x_mask;
                                out[bra] += re * psi[ket];
                                out[ket] += re * psi[bra];
                            }
                            base += step;
                        }
                    }
                }
                &XGroup::HeisenbergFlip {
                    msb,
                    bit_lo,
                    c_diff,
                    c_same,
                } => {
                    let hi_step = msb << 1;
                    let lo_step = bit_lo << 1;
                    if c_diff != 0.0 {
                        // `bit_hi == 0, bit_lo == 1` -> `bra = ket + msb - bit_lo`: touches ONLY `dim/4` states!
                        let mut hi_base = 0;
                        while hi_base < dim {
                            let mut lo_base = hi_base;
                            let hi_end = hi_base + msb;
                            while lo_base < hi_end {
                                let k0 = lo_base + bit_lo;
                                let b0 = lo_base + msb;
                                let p_k = &psi[k0..k0 + bit_lo];
                                let p_b = &psi[b0..b0 + bit_lo];
                                for off in 0..bit_lo {
                                    out[b0 + off] += c_diff * p_k[off];
                                    out[k0 + off] += c_diff * p_b[off];
                                }
                                lo_base += lo_step;
                            }
                            hi_base += hi_step;
                        }
                    }
                    if c_same != 0.0 {
                        // `bit_hi == 0, bit_lo == 0` -> `bra = ket + msb + bit_lo`.
                        let mut hi_base = 0;
                        while hi_base < dim {
                            let mut lo_base = hi_base;
                            let hi_end = hi_base + msb;
                            while lo_base < hi_end {
                                let k0 = lo_base;
                                let b0 = lo_base + msb + bit_lo;
                                let p_k = &psi[k0..k0 + bit_lo];
                                let p_b = &psi[b0..b0 + bit_lo];
                                for off in 0..bit_lo {
                                    out[b0 + off] += c_same * p_k[off];
                                    out[k0 + off] += c_same * p_b[off];
                                }
                                lo_base += lo_step;
                            }
                            hi_base += hi_step;
                        }
                    }
                }
                &XGroup::SingleZ {
                    x_mask,
                    msb,
                    z_mask,
                    re,
                    ..
                } => {
                    let step = msb << 1;
                    let mut base = 0;
                    while base < dim {
                        for ket in base..(base + msb) {
                            let bra = ket ^ x_mask;
                            let s = if (ket & z_mask).count_ones() & 1 == 0 {
                                re
                            } else {
                                -re
                            };
                            out[bra] += s * psi[ket];
                            out[ket] += s * psi[bra];
                        }
                        base += step;
                    }
                }
                XGroup::General {
                    x_mask,
                    msb,
                    entries,
                } => {
                    let x = *x_mask;
                    let m = *msb;
                    let step = m << 1;
                    let mut base = 0;
                    while base < dim {
                        for ket in base..(base + m) {
                            let bra = ket ^ x;
                            let mut s = 0.0;
                            for e in entries {
                                if (ket & e.z_mask as usize).count_ones() & 1 == 0 {
                                    s += e.re;
                                } else {
                                    s -= e.re;
                                }
                            }
                            out[bra] += s * psi[ket];
                            out[ket] += s * psi[bra];
                        }
                        base += step;
                    }
                }
            }
        }
    }

    /// Complex `C64` matrix-vector product using stride-blocked `x_mask`-coalesced Hermitian pairing.
    fn apply_complex(&self, psi: &[C64], out: &mut [C64]) {
        for ((o, &d), &p) in out.iter_mut().zip(&self.diag).zip(psi) {
            *o = p * d;
        }
        let dim = self.dim;
        if self.is_real {
            for g in &self.groups {
                match g {
                    &XGroup::PureX {
                        x_mask, msb, re, ..
                    } => {
                        let step = msb << 1;
                        let mut base = 0;
                        while base < dim {
                            for ket in base..(base + msb) {
                                let bra = ket ^ x_mask;
                                out[bra] += psi[ket] * re;
                                out[ket] += psi[bra] * re;
                            }
                            base += step;
                        }
                    }
                    &XGroup::HeisenbergFlip {
                        msb,
                        bit_lo,
                        c_diff,
                        c_same,
                    } => {
                        let hi_step = msb << 1;
                        let lo_step = bit_lo << 1;
                        if c_diff != 0.0 {
                            let mut hi_base = 0;
                            while hi_base < dim {
                                let mut lo_base = hi_base;
                                let hi_end = hi_base + msb;
                                while lo_base < hi_end {
                                    let k0 = lo_base + bit_lo;
                                    let b0 = lo_base + msb;
                                    for off in 0..bit_lo {
                                        out[b0 + off] += psi[k0 + off] * c_diff;
                                        out[k0 + off] += psi[b0 + off] * c_diff;
                                    }
                                    lo_base += lo_step;
                                }
                                hi_base += hi_step;
                            }
                        }
                        if c_same != 0.0 {
                            let mut hi_base = 0;
                            while hi_base < dim {
                                let mut lo_base = hi_base;
                                let hi_end = hi_base + msb;
                                while lo_base < hi_end {
                                    let k0 = lo_base;
                                    let b0 = lo_base + msb + bit_lo;
                                    for off in 0..bit_lo {
                                        out[b0 + off] += psi[k0 + off] * c_same;
                                        out[k0 + off] += psi[b0 + off] * c_same;
                                    }
                                    lo_base += lo_step;
                                }
                                hi_base += hi_step;
                            }
                        }
                    }
                    &XGroup::SingleZ {
                        x_mask,
                        msb,
                        z_mask,
                        re,
                        ..
                    } => {
                        let step = msb << 1;
                        let mut base = 0;
                        while base < dim {
                            for ket in base..(base + msb) {
                                let bra = ket ^ x_mask;
                                let s = if (ket & z_mask).count_ones() & 1 == 0 {
                                    re
                                } else {
                                    -re
                                };
                                out[bra] += psi[ket] * s;
                                out[ket] += psi[bra] * s;
                            }
                            base += step;
                        }
                    }
                    XGroup::General {
                        x_mask,
                        msb,
                        entries,
                    } => {
                        let x = *x_mask;
                        let m = *msb;
                        let step = m << 1;
                        let mut base = 0;
                        while base < dim {
                            for ket in base..(base + m) {
                                let bra = ket ^ x;
                                let mut s = 0.0;
                                for e in entries {
                                    if (ket & e.z_mask as usize).count_ones() & 1 == 0 {
                                        s += e.re;
                                    } else {
                                        s -= e.re;
                                    }
                                }
                                out[bra] += psi[ket] * s;
                                out[ket] += psi[bra] * s;
                            }
                            base += step;
                        }
                    }
                }
            }
            return;
        }
        for g in &self.groups {
            match g {
                &XGroup::PureX {
                    x_mask,
                    msb,
                    re,
                    im,
                } => {
                    let step = msb << 1;
                    let mut base = 0;
                    while base < dim {
                        for ket in base..(base + msb) {
                            let bra = ket ^ x_mask;
                            let pk = psi[ket];
                            let pb = psi[bra];
                            out[bra] += C64::new(re * pk.re - im * pk.im, re * pk.im + im * pk.re);
                            out[ket] += C64::new(re * pb.re + im * pb.im, re * pb.im - im * pb.re);
                        }
                        base += step;
                    }
                }
                &XGroup::SingleZ {
                    x_mask,
                    msb,
                    z_mask,
                    re,
                    im,
                } => {
                    let step = msb << 1;
                    let mut base = 0;
                    while base < dim {
                        for ket in base..(base + msb) {
                            let bra = ket ^ x_mask;
                            let (sr, si) = if (ket & z_mask).count_ones() & 1 == 0 {
                                (re, im)
                            } else {
                                (-re, -im)
                            };
                            let pk = psi[ket];
                            let pb = psi[bra];
                            out[bra] += C64::new(sr * pk.re - si * pk.im, sr * pk.im + si * pk.re);
                            out[ket] += C64::new(sr * pb.re + si * pb.im, sr * pb.im - si * pb.re);
                        }
                        base += step;
                    }
                }
                XGroup::General {
                    x_mask,
                    msb,
                    entries,
                } => {
                    let x = *x_mask;
                    let m = *msb;
                    let step = m << 1;
                    let mut base = 0;
                    while base < dim {
                        for ket in base..(base + m) {
                            let bra = ket ^ x;
                            let mut sr = 0.0;
                            let mut si = 0.0;
                            for e in entries {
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
                        base += step;
                    }
                }
                XGroup::HeisenbergFlip { .. } => unreachable!(),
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
        let mut col = vec![0.0; dim];
        let mut img = vec![0.0; dim];
        for ket in 0..dim {
            col[ket] = 1.0;
            ham.apply_real(&col, &mut img);
            col[ket] = 0.0;
            for bra in 0..dim {
                mat[(bra, ket)] = img[bra];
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

    let max_k = 80.min(dim);
    let mut rng = Pcg::new(8227);
    let mut best_e = f64::INFINITY;
    let mut best_res = f64::INFINITY;
    let mut best_conv = false;

    if ham.is_real {
        // Lazy Krylov basis + 3-term Lanczos + Simon (1984) Partial Reorthogonalization
        // + direct `tql2` Paige exact residual early exit (zero dense tridiagonal allocs!).
        let mut basis: Vec<Vec<f64>> = Vec::with_capacity(max_k);
        let mut w = vec![0.0; dim];
        let mut ritz = vec![0.0; dim];
        let mut v0 = vec![0.0; dim];
        let mut alpha = Vec::with_capacity(max_k);
        let mut beta = Vec::with_capacity(max_k);
        let mut omega_prev = vec![0.0f64; max_k];
        let mut omega_curr = vec![0.0f64; max_k];
        let mut omega_next = vec![0.0f64; max_k];
        let mut t_d = vec![0.0f64; max_k];
        let mut t_e = vec![0.0f64; max_k];
        let mut t_z = vec![0.0f64; max_k * max_k];
        let eps = f64::EPSILON;
        let pro_thresh = eps.sqrt();

        let e_min_diag = ham.diag.iter().copied().fold(f64::INFINITY, f64::min);
        for start in 0..2 {
            if start == 0 {
                // Physics-informed low-energy trial state (`1 / (1 + E_diag - E_min)`) with small
                // deterministic symmetry-breaking perturbation: high overlap with ground manifold
                // across TFIM/Heisenberg/Ising models while preserving nonzero overlap in all sectors.
                for (x, &d) in v0.iter_mut().zip(&ham.diag) {
                    *x = 1.0 / (1.0 + (d - e_min_diag)) + 0.05 * (rng.uniform() - 0.5);
                }
            } else {
                for x in &mut v0 {
                    *x = rng.uniform() - 0.5;
                }
            }
            let nrm = norm_r(&v0);
            for x in &mut v0 {
                *x /= nrm;
            }
            let mut converged_here = false;
            for _restart in 0..4 {
                alpha.clear();
                beta.clear();
                omega_prev.fill(0.0);
                omega_curr.fill(0.0);
                omega_curr[0] = 1.0;
                let mut reorth_next = false;
                if basis.is_empty() {
                    basis.push(vec![0.0; dim]);
                }
                basis[0].copy_from_slice(&v0);
                let mut m = 0usize;

                for step in 0..max_k {
                    ham.apply_real(&basis[step], &mut w);
                    let a = dot_r(&basis[step], &w);
                    alpha.push(a);

                    // Exact 3-term Lanczos recurrence BEFORE orthogonalization check.
                    if step == 0 {
                        for (wi, &qi) in w.iter_mut().zip(&basis[0]) {
                            *wi -= a * qi;
                        }
                    } else {
                        let bp = beta[step - 1];
                        let q_curr = &basis[step];
                        let q_prev = &basis[step - 1];
                        for ((wi, &qc), &qp) in w.iter_mut().zip(q_curr).zip(q_prev) {
                            *wi -= a * qc + bp * qp;
                        }
                    }
                    let mut b_val2 = dot_r(&w, &w);
                    let mut b_val = b_val2.sqrt();

                    // Simon (1984) Partial Reorthogonalization scalar recurrence:
                    // only pay O(step * dim) MGS on the ~15% of steps where max |omega| > sqrt(eps)!
                    let mut need_reorth = reorth_next;
                    reorth_next = false;
                    if step > 0 && b_val > 1e-13 {
                        let inv_b = 1.0 / b_val;
                        let mut max_om = 0.0f64;
                        let bp = beta[step - 1];
                        for k in 0..step {
                            let term_prev = if k > 0 {
                                beta[k - 1] * omega_curr[k - 1]
                            } else {
                                0.0
                            };
                            let term_next = if k + 1 < step {
                                beta[k] * omega_curr[k + 1]
                            } else {
                                beta[k]
                            };
                            let raw: f64 = term_next + (alpha[k] - a) * omega_curr[k] + term_prev
                                - bp * omega_prev[k];
                            let om = (raw.abs() + eps * (beta[k] + b_val)) * inv_b;
                            omega_next[k] = om;
                            if om > max_om {
                                max_om = om;
                            }
                        }
                        omega_next[step] = eps * (dim as f64).sqrt();
                        if max_om > pro_thresh {
                            need_reorth = true;
                            reorth_next = true;
                        }
                    }
                    if need_reorth && b_val > 1e-13 {
                        let norm_before2 = b_val2;
                        for b in &basis[..=step] {
                            let proj = dot_r(b, &w);
                            for (wi, &bi) in w.iter_mut().zip(b) {
                                *wi -= proj * bi;
                            }
                        }
                        b_val2 = dot_r(&w, &w);
                        if b_val2 < 0.5 * norm_before2 {
                            for b in &basis[..=step] {
                                let proj = dot_r(b, &w);
                                for (wi, &bi) in w.iter_mut().zip(b) {
                                    *wi -= proj * bi;
                                }
                            }
                            b_val2 = dot_r(&w, &w);
                        }
                        b_val = b_val2.sqrt();
                        for slot in omega_next.iter_mut().take(step + 1) {
                            *slot = eps;
                        }
                    }

                    m = step + 1;
                    if b_val < 1e-13 || m == max_k {
                        break;
                    }
                    // Paige's exact Lanczos residual check via direct `tql2` (zero dense allocs!).
                    if m >= 12 && (m & 3) == 0 {
                        t_d[..m].copy_from_slice(&alpha[..m]);
                        t_e[..m - 1].copy_from_slice(&beta[..m - 1]);
                        t_e[m - 1] = 0.0;
                        tql2(m, &mut t_d[..m], &mut t_e[..m], &mut t_z[..m * m]);
                        let mut best_k = 0usize;
                        let mut best_lam = t_d[0];
                        for (i, &lam) in t_d.iter().enumerate().take(m).skip(1) {
                            if lam < best_lam {
                                best_lam = lam;
                                best_k = i;
                            }
                        }
                        if b_val * t_z[best_k * m + (m - 1)].abs() < 5e-10 {
                            break;
                        }
                    }
                    beta.push(b_val);
                    let inv = 1.0 / b_val;
                    if step + 1 == basis.len() {
                        basis.push(vec![0.0; dim]);
                    }
                    for (ni, &wi) in basis[step + 1].iter_mut().zip(&w) {
                        *ni = wi * inv;
                    }
                    std::mem::swap(&mut omega_prev, &mut omega_curr);
                    std::mem::swap(&mut omega_curr, &mut omega_next);
                    omega_curr[step + 1] = 1.0;
                }

                t_d[..m].copy_from_slice(&alpha[..m]);
                t_e[..m - 1].copy_from_slice(&beta[..m - 1]);
                t_e[m - 1] = 0.0;
                tql2(m, &mut t_d[..m], &mut t_e[..m], &mut t_z[..m * m]);
                let mut k = 0usize;
                let mut e = t_d[0];
                for (i, &lam) in t_d.iter().enumerate().take(m).skip(1) {
                    if lam < e {
                        e = lam;
                        k = i;
                    }
                }
                ritz.fill(0.0);
                let z_off = k * m;
                for i in 0..m {
                    let c = t_z[z_off + i];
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

/// Tier 0 single-pass real multi-time Chebyshev propagator for real Hamiltonians starting
/// from a computational basis state `|idx_init>`: every `T_m(H_tilde)|init>` is 100% real `f64`,
/// halving bandwidth and amortizing Bessel tail overhead across all requested times in one pass!
fn chebyshev_real_batch_try(
    ham: &ExactHam,
    idx_init: usize,
    times: &[f64],
    e_bar: f64,
    delta_e: f64,
    obs: &[Term64],
) -> Option<Vec<f64>> {
    let dim = ham.dim;
    let k_times = times.len();
    let bessels: Vec<Vec<f64>> = times
        .iter()
        .map(|&t| bessel_j_series(delta_e * t.abs()))
        .collect();
    let signs: Vec<f64> = times
        .iter()
        .map(|&t| if t >= 0.0 { 1.0 } else { -1.0 })
        .collect();
    let max_m = bessels.iter().map(Vec::len).max().unwrap_or(1);
    let inv_de = 1.0 / delta_e;

    let mut phi_prev = vec![0.0f64; dim];
    let mut phi_curr = vec![0.0f64; dim];
    let mut phi_next = vec![0.0f64; dim];
    let mut acc_re: Vec<Vec<f64>> = (0..k_times).map(|_| vec![0.0f64; dim]).collect();
    let mut acc_im: Vec<Vec<f64>> = (0..k_times).map(|_| vec![0.0f64; dim]).collect();

    // m = 0: phi_prev = |idx_init>
    phi_prev[idx_init] = 1.0;
    for j in 0..k_times {
        acc_re[j][idx_init] = bessels[j][0];
    }

    if max_m > 1 {
        // m = 1: phi_curr = (H - e_bar I) |idx_init> / delta_e
        ham.apply_real(&phi_prev, &mut phi_curr);
        for (c, &p) in phi_curr.iter_mut().zip(&phi_prev) {
            *c = (*c - p * e_bar) * inv_de;
        }
        for j in 0..k_times {
            if bessels[j].len() > 1 {
                let w1 = -2.0 * signs[j] * bessels[j][1];
                for (ai, &c) in acc_im[j].iter_mut().zip(&phi_curr) {
                    *ai += c * w1;
                }
            }
        }
    }

    for m in 2..max_m {
        ham.apply_real(&phi_curr, &mut phi_next);
        let mut nrm2 = 0.0;
        let two_inv_de = 2.0 * inv_de;
        let neg_two_eb_inv = -2.0 * e_bar * inv_de;
        for ((nxt, &cur), &prv) in phi_next.iter_mut().zip(&phi_curr).zip(&phi_prev) {
            let val = (*nxt) * two_inv_de + cur * neg_two_eb_inv - prv;
            *nxt = val;
            nrm2 += val * val;
        }
        if nrm2 > 16.0 {
            return None;
        }
        let m_mod = m & 3;
        if (m & 1) == 0 {
            let sgn = if m_mod == 0 { 2.0 } else { -2.0 };
            for j in 0..k_times {
                if m < bessels[j].len() {
                    let w = sgn * bessels[j][m];
                    for (ar, &nxt) in acc_re[j].iter_mut().zip(&phi_next) {
                        *ar += nxt * w;
                    }
                }
            }
        } else {
            let sgn = if m_mod == 1 { -2.0 } else { 2.0 };
            for j in 0..k_times {
                if m < bessels[j].len() {
                    let w = sgn * signs[j] * bessels[j][m];
                    for (ai, &nxt) in acc_im[j].iter_mut().zip(&phi_next) {
                        *ai += nxt * w;
                    }
                }
            }
        }
        std::mem::swap(&mut phi_prev, &mut phi_curr);
        std::mem::swap(&mut phi_curr, &mut phi_next);
    }

    // Global phase e^{-i e_bar t} cancels identically in `<psi(t) | O | psi(t)>`!
    let mut psi = vec![C64::new(0.0, 0.0); dim];
    let mut out = Vec::with_capacity(k_times);
    for j in 0..k_times {
        for ((dst, &r), &im) in psi.iter_mut().zip(&acc_re[j]).zip(&acc_im[j]) {
            *dst = C64::new(r, im);
        }
        out.push(expect_exact(obs, &psi));
    }
    Some(out)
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

    let (lo, hi) = estimate_spectrum_bounds(&ham);
    let mut e_bar = 0.5 * (lo + hi);
    let mut delta_e = (0.5 * (hi - lo)).max(1e-6);

    // Tier 0 single-pass real multi-time Chebyshev path for real even-Y Hamiltonians!
    // Batch up to 8 times per pass (<= 16 MiB at n=16) when time span is compact enough
    // that single-pass beats incremental stepping.
    if ham.is_real && !times.is_empty() {
        let mut max_abs_t = 0.0f64;
        for &t in times {
            max_abs_t = max_abs_t.max(t.abs());
        }
        if times.len() <= 8 || max_abs_t * delta_e <= 2500.0 {
            let mut values = Vec::with_capacity(times.len());
            for chunk in times.chunks(8) {
                let res = chebyshev_real_batch_try(&ham, idx_init, chunk, e_bar, delta_e, obs)
                    .unwrap_or_else(|| {
                        e_bar = 0.0;
                        delta_e = ham.h_l1 * 1.02;
                        chebyshev_real_batch_try(&ham, idx_init, chunk, e_bar, delta_e, obs)
                            .expect("Gershgorin interval is guaranteed stable")
                    });
                values.extend(res);
            }
            return values;
        }
    }

    let mut psi = vec![C64::new(0.0, 0.0); dim];
    psi[idx_init] = C64::new(1.0, 0.0);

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
