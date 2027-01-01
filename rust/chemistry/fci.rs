//! Knowles-Handy (1984) / Olsen et al. (1988) alpha-beta string-factorized
//! matrix-free Direct FCI solver.
//! See docs/algorithms/chemistry.md and https://github.com/Porismo/Perf-Canon.
use super::davidson::{davidson_solve, DavidsonOpts};
use super::general::{Det, Hamiltonian};
use crate::kernels::chemistry::{double_phase, single_phase};
use anyhow::Result;
use nalgebra::DMatrix;
use std::collections::HashMap;

// ===== KNOWLES-HANDY (1984) / OLSEN (1988) STRING-FACTORIZED DIRECT FCI =====

struct SparseSpinOp {
    ptr: Vec<usize>,
    col: Vec<u32>,
    val: Vec<f64>,
}

fn build_same_spin_op(ham: &Hamiltonian, strs: &[u64]) -> SparseSpinOp {
    let n_str = strs.len();
    let norb = ham.norb;
    let mut str_idx: HashMap<u64, u32> = HashMap::with_capacity(n_str * 2);
    for (i, &s) in strs.iter().enumerate() {
        str_idx.insert(s, i as u32);
    }
    let mut ptr = Vec::with_capacity(n_str + 1);
    let mut col = Vec::new();
    let mut val = Vec::new();
    ptr.push(0);

    let mut occ = [0usize; 64];
    for &si in strs {
        let mut n_occ = 0usize;
        let mut bits = si;
        while bits != 0 {
            occ[n_occ] = bits.trailing_zeros() as usize;
            n_occ += 1;
            bits &= bits - 1;
        }
        // Single excitations (pure same-spin 1-body + same-spin 2-body)
        for &i in &occ[..n_occ] {
            let base = si ^ (1u64 << i);
            for a in 0..norb {
                if (si >> a) & 1 != 0 {
                    continue;
                }
                let sj = base | (1u64 << a);
                if let Some(&j_idx) = str_idx.get(&sj) {
                    let mut hval = ham.h(a, i);
                    for &r in &occ[..n_occ] {
                        if r != i {
                            hval += ham.v(a, i, r, r) - ham.v(a, r, r, i);
                        }
                    }
                    if hval.abs() > 1e-13 {
                        let ph = single_phase(si, i as u32, a as u32) as f64;
                        col.push(j_idx);
                        val.push(ph * hval);
                    }
                }
            }
        }
        // Same-spin double excitations
        for x in 0..n_occ {
            let i1 = occ[x];
            for &i2 in &occ[(x + 1)..n_occ] {
                let base = si ^ (1u64 << i1) ^ (1u64 << i2);
                for a1 in 0..norb {
                    if (si >> a1) & 1 != 0 {
                        continue;
                    }
                    for a2 in (a1 + 1)..norb {
                        if (si >> a2) & 1 != 0 {
                            continue;
                        }
                        let g = ham.v(a1, i1, a2, i2) - ham.v(a1, i2, a2, i1);
                        if g.abs() <= 1e-13 {
                            continue;
                        }
                        let sj = base | (1u64 << a1) | (1u64 << a2);
                        if let Some(&j_idx) = str_idx.get(&sj) {
                            let ph =
                                double_phase(si, i1 as u32, i2 as u32, a1 as u32, a2 as u32) as f64;
                            col.push(j_idx);
                            val.push(ph * g);
                        }
                    }
                }
            }
        }
        ptr.push(col.len());
    }
    SparseSpinOp { ptr, col, val }
}

fn build_single_links(norb: usize, strs: &[u64]) -> Vec<Vec<(u32, u32, i8)>> {
    let mut str_idx: HashMap<u64, u32> = HashMap::with_capacity(strs.len() * 2);
    for (i, &s) in strs.iter().enumerate() {
        str_idx.insert(s, i as u32);
    }
    let mut links = vec![Vec::new(); norb * norb];
    for (ia, &si) in strs.iter().enumerate() {
        let mut bits = si;
        while bits != 0 {
            let i = bits.trailing_zeros() as usize;
            bits &= bits - 1;
            let base = si ^ (1u64 << i);
            for a in 0..norb {
                if (si >> a) & 1 == 0 {
                    let sj = base | (1u64 << a);
                    if let Some(&ja) = str_idx.get(&sj) {
                        let ph = single_phase(si, i as u32, a as u32);
                        links[a * norb + i].push((ia as u32, ja, ph));
                    }
                }
            }
        }
    }
    links
}

/// Matrix-free Knowles-Handy / Olsen alpha-beta string-factorized Direct FCI solver.
pub(super) fn solve_fci_direct(
    ham: &Hamiltonian,
    a_strs: &[u64],
    b_strs: &[u64],
) -> Result<(f64, Vec<f64>, bool)> {
    let na_str = a_strs.len();
    let nb_str = b_strs.len();
    let dim = na_str * nb_str;
    let norb = ham.norb;

    if dim == 1 {
        let d = Det {
            alpha: a_strs[0],
            beta: b_strs[0],
        };
        return Ok((ham.diag(d), vec![1.0], true));
    }
    if dim <= 64 {
        let mut dets = Vec::with_capacity(dim);
        for &a in a_strs {
            for &b in b_strs {
                dets.push(Det { alpha: a, beta: b });
            }
        }
        let mut mat = DMatrix::zeros(dim, dim);
        for i in 0..dim {
            mat[(i, i)] = ham.diag(dets[i]);
            for j in (i + 1)..dim {
                let h = ham.element(dets[i], dets[j]);
                if h.abs() > 1e-14 {
                    mat[(i, j)] = h;
                    mat[(j, i)] = h;
                }
            }
        }
        let eig = mat.symmetric_eigen();
        let (k, e) = eig.eigenvalues.argmin();
        let v: Vec<f64> = (0..dim).map(|i| eig.eigenvectors[(i, k)]).collect();
        return Ok((e, v, true));
    }

    // Factorized diagonal construction: O(dim * n_alpha) instead of O(dim * n_e^2).
    let mut e_a = vec![0.0; na_str];
    for (ia, &sa) in a_strs.iter().enumerate() {
        let mut s = 0.0;
        let mut bits = sa;
        while bits != 0 {
            let p = bits.trailing_zeros() as usize;
            bits &= bits - 1;
            s += ham.h(p, p);
            let mut b2 = bits;
            while b2 != 0 {
                let q = b2.trailing_zeros() as usize;
                b2 &= b2 - 1;
                s += ham.v(p, p, q, q) - ham.v(p, q, q, p);
            }
        }
        e_a[ia] = s;
    }
    let mut e_b = vec![0.0; nb_str];
    for (ib, &sb) in b_strs.iter().enumerate() {
        let mut s = 0.0;
        let mut bits = sb;
        while bits != 0 {
            let p = bits.trailing_zeros() as usize;
            bits &= bits - 1;
            s += ham.h(p, p);
            let mut b2 = bits;
            while b2 != 0 {
                let q = b2.trailing_zeros() as usize;
                b2 &= b2 - 1;
                s += ham.v(p, p, q, q) - ham.v(p, q, q, p);
            }
        }
        e_b[ib] = s;
    }
    // Precompute J_b[p * nb_str + ib] = sum_{q in b_strs[ib]} v(p, p, q, q)
    let mut j_b = vec![0.0; norb * nb_str];
    for p in 0..norb {
        for (ib, &sb) in b_strs.iter().enumerate() {
            let mut s = 0.0;
            let mut bits = sb;
            while bits != 0 {
                let q = bits.trailing_zeros() as usize;
                bits &= bits - 1;
                s += ham.v(p, p, q, q);
            }
            j_b[p * nb_str + ib] = s;
        }
    }
    let mut diag = vec![0.0; dim];
    for (ia, &sa) in a_strs.iter().enumerate() {
        let base_e = ham.core + e_a[ia];
        let row = &mut diag[ia * nb_str..(ia + 1) * nb_str];
        for ib in 0..nb_str {
            row[ib] = base_e + e_b[ib];
        }
        let mut bits = sa;
        while bits != 0 {
            let p = bits.trailing_zeros() as usize;
            bits &= bits - 1;
            let jb_row = &j_b[p * nb_str..(p + 1) * nb_str];
            for ib in 0..nb_str {
                row[ib] += jb_row[ib];
            }
        }
    }

    let h_aa = build_same_spin_op(ham, a_strs);
    let h_bb = build_same_spin_op(ham, b_strs);
    let a_links = build_single_links(norb, a_strs);
    let b_links = build_single_links(norb, b_strs);
    let mut b_occ = vec![Vec::<u32>::new(); norb];
    for (ib, &sb) in b_strs.iter().enumerate() {
        let mut bits = sb;
        while bits != 0 {
            let p = bits.trailing_zeros() as usize;
            bits &= bits - 1;
            b_occ[p].push(ib as u32);
        }
    }

    // Precompute nonzero (ai | rr) and (ai | bj) integral lists per spatial pair (a != i).
    let mut pair_diag = vec![Vec::<(usize, f64)>::new(); norb * norb];
    let mut pair_off = vec![Vec::<(usize, usize, f64)>::new(); norb * norb];
    for a in 0..norb {
        for i in 0..norb {
            if a == i {
                continue;
            }
            let pid = a * norb + i;
            for r in 0..norb {
                let v = ham.v(a, i, r, r);
                if v.abs() > 1e-13 {
                    pair_diag[pid].push((r, v));
                }
            }
            for b in 0..norb {
                for j in 0..norb {
                    if b == j {
                        continue;
                    }
                    let v = ham.v(a, i, b, j);
                    if v.abs() > 1e-13 {
                        pair_off[pid].push((b, j, v));
                    }
                }
            }
        }
    }

    let max_k = a_links.iter().map(Vec::len).max().unwrap_or(1);
    let mut x_buf = vec![0.0; nb_str * max_k];
    let mut y_buf = vec![0.0; nb_str * max_k];
    let mut shift_a = vec![0.0; na_str];

    let (e, coeffs, conv) =
        davidson_solve(dim, &diag, None, DavidsonOpts::default(), |c_vec, sigma| {
            // 1. Diagonal
            for i in 0..dim {
                sigma[i] = diag[i] * c_vec[i];
            }
            // 2. Pure alpha-alpha (1-body + aa doubles): contiguous nb_str-wide AXPY
            for ia in 0..na_str {
                let s_row = &mut sigma[ia * nb_str..(ia + 1) * nb_str];
                for p in h_aa.ptr[ia]..h_aa.ptr[ia + 1] {
                    let ja = h_aa.col[p] as usize;
                    let hval = h_aa.val[p];
                    let c_row = &c_vec[ja * nb_str..(ja + 1) * nb_str];
                    for ib in 0..nb_str {
                        s_row[ib] += hval * c_row[ib];
                    }
                }
            }
            // 3. Pure beta-beta (1-body + bb doubles)
            for ia in 0..na_str {
                let off = ia * nb_str;
                for ib in 0..nb_str {
                    let mut acc = 0.0;
                    for p in h_bb.ptr[ib]..h_bb.ptr[ib + 1] {
                        acc += h_bb.val[p] * c_vec[off + h_bb.col[p] as usize];
                    }
                    sigma[off + ib] += acc;
                }
            }
            // 4. Beta-single alpha-Coulomb coupling: sum_{r in ia} v(b, j, r, r)
            for b in 0..norb {
                for j in 0..norb {
                    if b == j {
                        continue;
                    }
                    let pid = b * norb + j;
                    let bl = &b_links[pid];
                    let pd = &pair_diag[pid];
                    if bl.is_empty() || pd.is_empty() {
                        continue;
                    }
                    for (ia, &sa) in a_strs.iter().enumerate() {
                        let mut sh = 0.0;
                        for &(r, v) in pd {
                            if (sa >> r) & 1 != 0 {
                                sh += v;
                            }
                        }
                        shift_a[ia] = sh;
                    }
                    for (ia, &sh) in shift_a.iter().enumerate().take(na_str) {
                        if sh.abs() <= 1e-14 {
                            continue;
                        }
                        let off = ia * nb_str;
                        for &(ib, jb, ph_b) in bl {
                            sigma[off + ib as usize] +=
                                (sh * f64::from(ph_b)) * c_vec[off + jb as usize];
                        }
                    }
                }
            }
            // 5. Olsen (1988) fused alpha-single beta-Coulomb + alpha-beta double pass.
            // Transpose gathered active alpha block to shape (nb_str x k) so inner AXPYs are unit-stride!
            for a in 0..norb {
                for i in 0..norb {
                    if a == i {
                        continue;
                    }
                    let pid = a * norb + i;
                    let al = &a_links[pid];
                    let k_len = al.len();
                    if k_len == 0 {
                        continue;
                    }
                    let pd = &pair_diag[pid];
                    let po = &pair_off[pid];
                    if pd.is_empty() && po.is_empty() {
                        continue;
                    }
                    // Gather X[jb * k_len + k] = ph_a * C[ja * nb_str + jb]
                    for (k, &(_, ja, ph_a)) in al.iter().enumerate() {
                        let ph = f64::from(ph_a);
                        let c_row = &c_vec[ja as usize * nb_str..(ja as usize + 1) * nb_str];
                        for jb in 0..nb_str {
                            x_buf[jb * k_len + k] = ph * c_row[jb];
                        }
                    }
                    y_buf[..nb_str * k_len].fill(0.0);
                    // Alpha-single beta-Coulomb
                    for &(r, v) in pd {
                        for &ib_u in &b_occ[r] {
                            let off = ib_u as usize * k_len;
                            for k in 0..k_len {
                                y_buf[off + k] += v * x_buf[off + k];
                            }
                        }
                    }
                    // Opposite-spin alpha-beta doubles
                    for &(b, j, v) in po {
                        for &(ib_u, jb_u, ph_b) in &b_links[b * norb + j] {
                            let s = v * f64::from(ph_b);
                            let y_off = ib_u as usize * k_len;
                            let x_off = jb_u as usize * k_len;
                            for k in 0..k_len {
                                y_buf[y_off + k] += s * x_buf[x_off + k];
                            }
                        }
                    }
                    // Scatter sigma[ia * nb_str + ib] += Y[ib * k_len + k]
                    for (k, &(ia, _, _)) in al.iter().enumerate() {
                        let s_row = &mut sigma[ia as usize * nb_str..(ia as usize + 1) * nb_str];
                        for ib in 0..nb_str {
                            s_row[ib] += y_buf[ib * k_len + k];
                        }
                    }
                }
            }
        });
    Ok((e, coeffs, conv))
}
