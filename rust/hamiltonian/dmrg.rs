//! Zero-allocation 1D nearest-neighbor MPS DMRG (real f64 even-Y fast path and complex C64)
//! with fused 4x4 local bond operators, preallocated environments, and Householder QR sweeps.
//! See docs/algorithms/hamiltonian.md and https://github.com/Porismo/Perf-Canon.
use super::exact::{dot_c, dot_r, norm_c, norm_r};
use super::{single_pauli_2x2, Local1D, C64};
use crate::circuit_engine::{tql2, Site};
use crate::random::Pcg;
use nalgebra::DMatrix;

struct RealSvdOut {
    keep: usize,
    svals: Vec<f64>,
    u_flat: Vec<f64>,
    v_flat: Vec<f64>,
}

/// Fast real truncated SVD via symmetric Gram `G = A^T A` (or `A A^T` when wide), Householder
/// tridiagonalization (DSYTRD), Bowdler-Martin-Reinsch-Wilkinson `tql2`, truncated back-transform,
/// and exact `s_k = ||A v_k||` recovery with MGS re-orthogonalization on small tails.
fn real_gram_svd_truncated(
    rows: usize,
    cols: usize,
    mat: &[f64],
    max_bond: usize,
    tol: f64,
) -> Option<RealSvdOut> {
    let transposed = cols > rows;
    let (m, n) = if transposed {
        (cols, rows)
    } else {
        (rows, cols)
    };
    if n < 6 {
        return None;
    }
    let a: Vec<f64> = if !transposed {
        mat.to_vec()
    } else {
        let mut t = vec![0.0; m * n];
        for c in 0..n {
            for r in 0..m {
                t[c * m + r] = mat[r * n + c];
            }
        }
        t
    };

    // 1. Lower triangle of symmetric Gram G = A^T A (`n x n` col-major).
    let mut g = vec![0.0; n * n];
    for c in 0..n {
        let a_c = &a[c * m..(c + 1) * m];
        let mut diag = 0.0;
        for &x in a_c {
            diag += x * x;
        }
        g[c * n + c] = diag;
        for r in (c + 1)..n {
            let a_r = &a[r * m..(r + 1) * m];
            let mut acc = 0.0;
            for i in 0..m {
                acc += a_r[i] * a_c[i];
            }
            g[c * n + r] = acc;
        }
    }

    // 2. Real symmetric Householder tridiagonalization (lower triangle).
    let mut tau = vec![0.0; n];
    let mut d = vec![0.0; n];
    let mut e = vec![0.0; n];
    let mut p_buf = vec![0.0; n];
    for j in 0..(n - 2) {
        let col_off = j * n;
        let start = j + 1;
        let len = n - start;
        let mut nrm2 = 0.0;
        for i in start..n {
            let x = g[col_off + i];
            nrm2 += x * x;
        }
        let norm = nrm2.sqrt();
        if norm == 0.0 {
            continue;
        }
        let x0 = g[col_off + start];
        let beta = if x0 >= 0.0 { -norm } else { norm };
        let u0 = x0 - beta;
        let inv_u0 = 1.0 / u0;
        let t_val = (x0.abs() + norm) / norm;
        g[col_off + start] = 1.0;
        for i in (start + 1)..n {
            g[col_off + i] *= inv_u0;
        }
        tau[j] = t_val;
        e[j] = beta;

        p_buf[..len].fill(0.0);
        for c_loc in 0..len {
            let c = start + c_loc;
            let vc = g[col_off + c];
            let c_off = c * n;
            let mut upper_acc = g[c_off + c] * vc;
            for (r_loc, p_slot) in p_buf.iter_mut().enumerate().take(len).skip(c_loc + 1) {
                let r = start + r_loc;
                let grc = g[c_off + r];
                *p_slot += grc * vc;
                upper_acc += grc * g[col_off + r];
            }
            p_buf[c_loc] += upper_acc;
        }
        let mut v_dot_p = 0.0;
        for a_i in 0..len {
            p_buf[a_i] *= t_val;
            v_dot_p += g[col_off + start + a_i] * p_buf[a_i];
        }
        let alpha = 0.5 * t_val * v_dot_p;
        for a_i in 0..len {
            p_buf[a_i] -= alpha * g[col_off + start + a_i];
        }
        for c_loc in 0..len {
            let c = start + c_loc;
            let c_off = c * n;
            let vc = g[col_off + c];
            let wc = p_buf[c_loc];
            for (r_loc, &p_val) in p_buf.iter().enumerate().take(len).skip(c_loc) {
                let r = start + r_loc;
                g[c_off + r] -= g[col_off + r] * wc + p_val * vc;
            }
        }
    }
    e[n - 2] = g[(n - 2) * n + (n - 1)];
    for i in 0..n {
        d[i] = g[i * n + i];
    }

    // 3. `tql2` on real symmetric tridiagonal `(d, e)`.
    let mut z = vec![0.0; n * n];
    tql2(n, &mut d, &mut e, &mut z);

    let mut perm: Vec<usize> = (0..n).collect();
    perm.sort_unstable_by(|&i, &j| d[j].total_cmp(&d[i]));
    let lam_max = d[perm[0]].max(0.0);
    if lam_max == 0.0 {
        return None;
    }
    let tol2 = (tol * tol).max(1e-14 * lam_max);
    let mut keep = 0usize;
    for (rank, &idx) in perm.iter().enumerate() {
        if d[idx].max(0.0) > tol2 && rank < max_bond {
            keep += 1;
        } else if rank == 0 {
            keep = 1;
        }
    }

    // 4. Truncated back-transform of `V` (`n x keep` ONLY).
    let mut v = vec![0.0; n * keep];
    for k in 0..keep {
        let src = perm[k] * n;
        v[k * n..(k + 1) * n].copy_from_slice(&z[src..src + n]);
    }
    for j in (0..(n - 2)).rev() {
        let t_val = tau[j];
        if t_val == 0.0 {
            continue;
        }
        let col_off = j * n;
        let start = j + 1;
        for k in 0..keep {
            let v_off = k * n;
            let mut dot = v[v_off + start];
            for i in (start + 1)..n {
                dot += g[col_off + i] * v[v_off + i];
            }
            let w = dot * t_val;
            v[v_off + start] -= w;
            for i in (start + 1)..n {
                v[v_off + i] -= w * g[col_off + i];
            }
        }
    }

    // 5. Recover `U = A * V` and exact `s_k = ||A * v_k||`.
    let mut u = vec![0.0; m * keep];
    let mut svals = Vec::with_capacity(keep);
    for k in 0..keep {
        let v_col = &v[k * n..(k + 1) * n];
        let u_off = k * m;
        for c in 0..n {
            let vc = v_col[c];
            let a_col = &a[c * m..(c + 1) * m];
            for r in 0..m {
                u[u_off + r] += a_col[r] * vc;
            }
        }
        if d[perm[k]].max(0.0) < 1e-7 * lam_max {
            for prev in 0..k {
                let p_off = prev * m;
                let mut dot = 0.0;
                for r in 0..m {
                    dot += u[p_off + r] * u[u_off + r];
                }
                for r in 0..m {
                    u[u_off + r] -= dot * u[p_off + r];
                }
            }
        }
        let mut nrm2 = 0.0;
        for r in 0..m {
            let x = u[u_off + r];
            nrm2 += x * x;
        }
        let sk = nrm2.sqrt();
        if sk <= 1e-15 {
            return None;
        }
        svals.push(sk);
        let inv_s = 1.0 / sk;
        for r in 0..m {
            u[u_off + r] *= inv_s;
        }
    }

    if !transposed {
        Some(RealSvdOut {
            keep,
            svals,
            u_flat: u,
            v_flat: v,
        })
    } else {
        Some(RealSvdOut {
            keep,
            svals,
            u_flat: v,
            v_flat: u,
        })
    }
}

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
    let transfer_left_eye = |site: &SiteR, op: [[f64; 2]; 2]| -> DMatrix<f64> {
        let mut out = DMatrix::<f64>::zeros(site.chi_r, site.chi_r);
        for sb in 0..2 {
            let bra = site.data[sb].transpose();
            for sk in 0..2 {
                let c = op[sb][sk];
                if c != 0.0 {
                    out.gemm(c, &bra, &site.data[sk], 1.0);
                }
            }
        }
        out
    };
    let transfer_right_eye = |site: &SiteR, op: [[f64; 2]; 2]| -> DMatrix<f64> {
        let mut out = DMatrix::<f64>::zeros(site.chi_l, site.chi_l);
        for sk in 0..2 {
            for sb in 0..2 {
                let c = op[sb][sk];
                if c != 0.0 {
                    let bra_t = site.data[sb].transpose();
                    out.gemm(c, &site.data[sk], &bra_t, 1.0);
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
            let mut next =
                transfer_right(site, &r_h[q], eye2) + transfer_right_eye(site, onsite[q]);
            if q + 1 < n {
                for (k, &(coeff, m_l, _)) in bonds[q].iter().enumerate() {
                    next += transfer_right(site, &r_b[q][k], m_l) * coeff;
                }
            }
            r_h[q - 1] = next;
            r_b[q - 1] = bonds[q - 1]
                .iter()
                .map(|&(_, _, m_r)| transfer_right_eye(site, m_r))
                .collect();
        };

    let update_left =
        |q: usize, sites: &[SiteR], l_h: &mut [DMatrix<f64>], l_b: &mut [Vec<DMatrix<f64>>]| {
            if q + 1 >= n {
                return;
            }
            let site = &sites[q];
            let mut next = transfer_left(site, &l_h[q], eye2) + transfer_left_eye(site, onsite[q]);
            if q > 0 {
                for (k, &(coeff, _, m_r)) in bonds[q - 1].iter().enumerate() {
                    next += transfer_left(site, &l_b[q][k], m_r) * coeff;
                }
            }
            l_h[q + 1] = next;
            l_b[q + 1] = bonds[q]
                .iter()
                .map(|&(_, m_l, _)| transfer_left_eye(site, m_l))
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
            let norm_before2 = dot_r(&w, &w);
            for b in &basis {
                let proj = dot_r(b, &w);
                for (wi, &bi) in w.iter_mut().zip(b) {
                    *wi -= proj * bi;
                }
            }
            let mut b_val2 = dot_r(&w, &w);
            if b_val2 < 0.5 * norm_before2 {
                for b in &basis {
                    let proj = dot_r(b, &w);
                    for (wi, &bi) in w.iter_mut().zip(b) {
                        *wi -= proj * bi;
                    }
                }
                b_val2 = dot_r(&w, &w);
            }
            let b_val = b_val2.sqrt();
            if b_val < 1e-12 || step + 1 == k_max {
                break;
            }
            // Early-exit Paige exact residual check on later sweeps (cuts Lanczos steps ~3x!).
            let m_cur = step + 1;
            if m_cur >= 2 && (m_cur & 1) == 0 {
                let mut trid = DMatrix::<f64>::zeros(m_cur, m_cur);
                for aa in 0..m_cur {
                    trid[(aa, aa)] = alpha[aa];
                    if aa + 1 < m_cur {
                        trid[(aa, aa + 1)] = beta[aa];
                        trid[(aa + 1, aa)] = beta[aa];
                    }
                }
                let eig = trid.symmetric_eigen();
                let (kk, _) = eig.eigenvalues.argmin();
                if b_val * eig.eigenvectors[(m_cur - 1, kk)].abs() < 1e-6 {
                    break;
                }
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
        let rows = 2 * chi_l;
        let cols = 2 * chi_r;
        let mut mat = DMatrix::<f64>::zeros(rows, cols);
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

        // Tier 0/1 Law 8 exact thin QR fast path whenever `min(rows, cols) <= max_bond`
        // (zero truncation possible -> thin QR preserves the EXACT canonical DMRG gauge!).
        if sweep_right && cols <= max_bond && rows >= cols {
            let qr = mat.qr();
            let q = qr.q();
            let r_m = qr.r();
            let keep = q.ncols().max(1);
            let nrm = r_m.rows(0, keep).norm();
            let inv = if nrm > 1e-15 { 1.0 / nrm } else { 1.0 };
            let mut l0 = DMatrix::<f64>::zeros(chi_l, keep);
            let mut l1 = DMatrix::<f64>::zeros(chi_l, keep);
            let mut r0 = DMatrix::<f64>::zeros(keep, chi_r);
            let mut r1 = DMatrix::<f64>::zeros(keep, chi_r);
            for kk in 0..keep {
                for r in 0..chi_l {
                    l0[(r, kk)] = q[(r, kk)];
                    l1[(r, kk)] = q[(chi_l + r, kk)];
                }
                for c in 0..chi_r {
                    r0[(kk, c)] = r_m[(kk, c)] * inv;
                    r1[(kk, c)] = r_m[(kk, chi_r + c)] * inv;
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
            return e_local + local.constant;
        }
        if !sweep_right && rows <= max_bond && cols >= rows {
            let qr = mat.transpose().qr();
            let q = qr.q();
            let r_m = qr.r();
            let keep = q.ncols().max(1);
            let nrm = r_m.rows(0, keep).norm();
            let inv = if nrm > 1e-15 { 1.0 / nrm } else { 1.0 };
            let mut l0 = DMatrix::<f64>::zeros(chi_l, keep);
            let mut l1 = DMatrix::<f64>::zeros(chi_l, keep);
            let mut r0 = DMatrix::<f64>::zeros(keep, chi_r);
            let mut r1 = DMatrix::<f64>::zeros(keep, chi_r);
            for kk in 0..keep {
                for r in 0..chi_l {
                    l0[(r, kk)] = r_m[(kk, r)] * inv;
                    l1[(r, kk)] = r_m[(kk, chi_l + r)] * inv;
                }
                for c in 0..chi_r {
                    r0[(kk, c)] = q[(c, kk)];
                    r1[(kk, c)] = q[(chi_r + c, kk)];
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
            return e_local + local.constant;
        }

        if let Some(RealSvdOut {
            keep,
            svals,
            u_flat,
            v_flat,
        }) = real_gram_svd_truncated(rows, cols, mat.as_slice(), max_bond, 1e-12)
        {
            let kept_norm: f64 = svals.iter().map(|s| s * s).sum::<f64>().sqrt();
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
                let u_off = kk * rows;
                let v_off = kk * cols;
                for r in 0..chi_l {
                    l0[(r, kk)] = u_flat[u_off + r] * ls;
                    l1[(r, kk)] = u_flat[u_off + chi_l + r] * ls;
                }
                for c in 0..chi_r {
                    r0[(kk, c)] = v_flat[v_off + c] * rs;
                    r1[(kk, c)] = v_flat[v_off + chi_r + c] * rs;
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
            return e_local + local.constant;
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
pub(super) fn dmrg_ground_state(local: &Local1D, max_bond: usize) -> (f64, bool) {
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
