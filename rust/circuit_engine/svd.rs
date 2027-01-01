//! Zero-allocation complex SVD with Chan (1982) R-SVD pre-QR, complex Householder
//! bidiagonalization to real upper bidiagonal form, real Golub-Kahan implicit-shift QR,
//! and truncated back-transformation (applying Householder reflectors only to the `keep`
//! retained singular vectors).
//!
//! Pure safe Rust (`#![forbid(unsafe_code)]`), no SIMD, no external solver dependencies.
//! See https://github.com/Porismo/Perf-Canon (Tier 1 / Tier 2, Law 8).

use super::C64;

const ZERO: C64 = C64::new(0.0, 0.0);
const ONE: C64 = C64::new(1.0, 0.0);

/// Reusable workspace for zero-allocation truncated complex SVD of `m x n` matrices.
pub(crate) struct SvdWorkspace {
    /// Working matrix `A` (column-major, `m x n` with `m >= n`).
    a: Vec<C64>,
    /// Square core matrix for Chan R-SVD (`n x n`).
    r_core: Vec<C64>,
    /// Right Householder vectors (`n x n`, column `j` holds reflector for row `j`).
    r_vecs: Vec<C64>,
    tau_qr: Vec<f64>,
    tau_u: Vec<f64>,
    tau_v: Vec<f64>,
    phase_u: Vec<C64>,
    phase_v: Vec<C64>,
    /// Scratch row/column vectors for Householder updates.
    work_c: Vec<C64>,
    /// Real bidiagonal diagonal `d` and superdiagonal `e`.
    d: Vec<f64>,
    e: Vec<f64>,
    /// Real orthogonal factors `U_r` and `V_r` (`k x k`, column-major).
    u_r: Vec<f64>,
    v_r: Vec<f64>,
    /// Descending singular-value permutation.
    perm: Vec<usize>,
    /// Retained singular values (`len >= keep`).
    pub(crate) svals: Vec<f64>,
    /// Output left singular vectors `U` (`rows x keep`, column-major).
    pub(crate) u: Vec<C64>,
    /// Output right singular vectors `V^H` (`keep x cols`, column-major: `vh[c * keep + k]`).
    pub(crate) vh: Vec<C64>,
    /// Split SoA scratch buffers for unit-stride auto-vectorizable Hermitian Gram SVD (`A`, `G`, `p`, `V`, `U`).
    ar: Vec<f64>,
    ai: Vec<f64>,
    gr: Vec<f64>,
    gi: Vec<f64>,
    pr: Vec<f64>,
    pi: Vec<f64>,
    vr_c: Vec<f64>,
    vi_c: Vec<f64>,
    ur_c: Vec<f64>,
    ui_c: Vec<f64>,
    /// Scratch matrix for `V` (`n x keep`, column-major) before conjugate-transposing to `vh`.
    v_tmp: Vec<C64>,
}

impl SvdWorkspace {
    pub(crate) fn new(max_dim: usize) -> Self {
        let cap = max_dim.max(4);
        Self {
            a: Vec::with_capacity(cap * cap),
            r_core: Vec::with_capacity(cap * cap),
            r_vecs: Vec::with_capacity(cap * cap),
            tau_qr: Vec::with_capacity(cap),
            tau_u: Vec::with_capacity(cap),
            tau_v: Vec::with_capacity(cap),
            phase_u: Vec::with_capacity(cap),
            phase_v: Vec::with_capacity(cap),
            work_c: Vec::with_capacity(cap),
            d: Vec::with_capacity(cap),
            e: Vec::with_capacity(cap),
            u_r: Vec::with_capacity(cap * cap),
            v_r: Vec::with_capacity(cap * cap),
            perm: Vec::with_capacity(cap),
            svals: Vec::with_capacity(cap),
            u: Vec::with_capacity(cap * cap),
            vh: Vec::with_capacity(cap * cap),
            ar: Vec::with_capacity(cap * cap),
            ai: Vec::with_capacity(cap * cap),
            gr: Vec::with_capacity(cap * cap),
            gi: Vec::with_capacity(cap * cap),
            pr: Vec::with_capacity(cap),
            pi: Vec::with_capacity(cap),
            vr_c: Vec::with_capacity(cap * cap),
            vi_c: Vec::with_capacity(cap * cap),
            ur_c: Vec::with_capacity(cap * cap),
            ui_c: Vec::with_capacity(cap * cap),
            v_tmp: Vec::with_capacity(cap * cap),
        }
    }

    /// Compute the truncated SVD of `rows x cols` column-major matrix `input`, retaining up to
    /// `max_bond` singular values strictly above `tol` (always keeping at least 1).
    ///
    /// Populates `self.svals[..keep]`, `self.u` (`rows x keep`, col-major), and
    /// `self.vh` (`keep x cols`, col-major: entry `(k, c)` at `c * keep + k`).
    /// Returns `(keep, discarded_weight)`.
    pub(crate) fn compute_truncated(
        &mut self,
        rows: usize,
        cols: usize,
        input: &[C64],
        max_bond: usize,
        tol: f64,
    ) -> (usize, f64) {
        debug_assert_eq!(input.len(), rows * cols);
        let transposed = cols > rows;
        let (m, n) = if transposed {
            (cols, rows)
        } else {
            (rows, cols)
        };

        // Load `self.a` (`m x n`, col-major) with `input` or `input^H` so always `m >= n`.
        self.a.resize(m * n, ZERO);
        if !transposed {
            self.a[..m * n].copy_from_slice(input);
        } else {
            // A_work(r, c) = input(c, r).conj(), where r in 0..cols, c in 0..rows.
            for c in 0..n {
                let src_off = c * m; // wait: input is rows x cols -> input(c, r) = input[r * rows + c]
                let _ = src_off;
                let dst_off = c * m;
                for r in 0..m {
                    self.a[dst_off + r] = input[r * n + c].conj();
                }
            }
        }

        // Fast path for rank-1 (`n == 1`): single column norm, zero iterations.
        if n == 1 {
            let mut nrm2 = 0.0;
            for &x in &self.a[..m] {
                nrm2 += x.norm_sqr();
            }
            let s0 = nrm2.sqrt();
            self.svals.clear();
            self.svals.push(s0);
            let keep = 1;
            if !transposed {
                self.u.resize(m, ZERO);
                self.vh.resize(1, ZERO);
                if s0 > 1e-15 {
                    let inv = 1.0 / s0;
                    for r in 0..m {
                        self.u[r] = self.a[r] * inv;
                    }
                } else {
                    self.u.fill(ZERO);
                    self.u[0] = ONE;
                }
                self.vh[0] = ONE;
            } else {
                // rows = 1, cols = m: U is 1x1 = [1], Vh is 1xm = (u_work)^H.
                self.u.resize(1, ZERO);
                self.vh.resize(m, ZERO);
                self.u[0] = ONE;
                if s0 > 1e-15 {
                    let inv = 1.0 / s0;
                    for c in 0..m {
                        self.vh[c] = self.a[c].conj() * inv;
                    }
                } else {
                    self.vh.fill(ZERO);
                    self.vh[0] = ONE;
                }
            }
            return (keep, 0.0);
        }

        // Chan (1982) R-SVD: when tall-skinny (`m > 1.25 * n`), thin QR compresses m x n -> n x n.
        let use_chan = m > n + (n >> 2);
        // Fast path: Hermitian Gram A^H A + ZHETRD + real tql2 (works cleanly for any n >= 6;
        // falls back to exact bidiagonal SVD only if precision guard requires full tail).
        let (keep, disc) = if n >= 6 {
            if let Some(res) = self.compute_hermitian_gram(m, n, max_bond, tol) {
                res
            } else if use_chan {
                self.compute_chan_rsvd(m, n, max_bond, tol)
            } else {
                self.compute_core_bidiag(m, n, max_bond, tol, false)
            }
        } else if use_chan {
            self.compute_chan_rsvd(m, n, max_bond, tol)
        } else {
            self.compute_core_bidiag(m, n, max_bond, tol, false)
        };

        // `u` currently holds `m x keep` (col-major) and `v_tmp` holds `n x keep` (col-major)
        // such that `A_work ≈ u * diag(svals) * v_tmp^H`.
        if !transposed {
            // U_out = u (rows x keep), Vh_out(k, c) = v_tmp(c, k).conj() (keep x cols).
            self.vh.resize(keep * cols, ZERO);
            for c in 0..cols {
                let dst = c * keep;
                for k in 0..keep {
                    self.vh[dst + k] = self.v_tmp[k * cols + c].conj();
                }
            }
        } else {
            // A = A_work^H ≈ v_tmp * diag(svals) * u^H.
            // U_out = v_tmp (rows x keep), Vh_out(k, c) = u(c, k).conj() (keep x cols).
            self.vh.resize(keep * cols, ZERO);
            for c in 0..cols {
                let dst = c * keep;
                for k in 0..keep {
                    self.vh[dst + k] = self.u[k * cols + c].conj();
                }
            }
            std::mem::swap(&mut self.u, &mut self.v_tmp);
        }
        (keep, disc)
    }

    /// Split-SoA Hermitian Gram SVD (`G = A^H A`, ZHETRD lower-triangle Householder
    /// tridiagonalization, Bowdler-Martin-Reinsch-Wilkinson `tql2`, truncated `V` back-transform,
    /// and `U = A V S^{-1}`). Storing real and imaginary parts in separate contiguous `f64`
    /// arrays eliminates stride-2 AoS shuffles across `G = A^H A`, `ZHETRD`, and `U = A V`.
    fn compute_hermitian_gram(
        &mut self,
        m: usize,
        n: usize,
        max_bond: usize,
        tol: f64,
    ) -> Option<(usize, f64)> {
        // 0. Deinterleave `self.a` (`m x n`) into contiguous SoA `(ar, ai)` once (`O(m*n)`).
        let mn = m * n;
        self.ar.resize(mn, 0.0);
        self.ai.resize(mn, 0.0);
        for i in 0..mn {
            let x = self.a[i];
            self.ar[i] = x.re;
            self.ai[i] = x.im;
        }

        // 1. Build lower triangle of Hermitian `G = A^H A` (`n x n` col-major) in SoA `(gr, gi)`.
        let nn = n * n;
        self.gr.resize(nn, 0.0);
        self.gi.resize(nn, 0.0);
        for c in 0..n {
            let acr = &self.ar[c * m..(c + 1) * m];
            let aci = &self.ai[c * m..(c + 1) * m];
            let mut diag = 0.0;
            for i in 0..m {
                diag += acr[i] * acr[i] + aci[i] * aci[i];
            }
            self.gr[c * n + c] = diag;
            self.gi[c * n + c] = 0.0;
            for r in (c + 1)..n {
                let arr = &self.ar[r * m..(r + 1) * m];
                let ari = &self.ai[r * m..(r + 1) * m];
                let mut re = 0.0;
                let mut im = 0.0;
                for i in 0..m {
                    re += arr[i] * acr[i] + ari[i] * aci[i];
                    im += arr[i] * aci[i] - ari[i] * acr[i];
                }
                self.gr[c * n + r] = re;
                self.gi[c * n + r] = im;
            }
        }

        // 2. Complex Hermitian Householder tridiagonalization (ZHETRD on SoA lower triangle).
        self.tau_v.resize(n, 0.0);
        self.phase_v.resize(n, ONE);
        self.phase_v[0] = ONE;
        self.d.resize(n, 0.0);
        self.e.resize(n, 0.0);
        self.e[..n].fill(0.0);
        self.pr.resize(n, 0.0);
        self.pi.resize(n, 0.0);

        for j in 0..(n - 1) {
            let col_off = j * n;
            let start = j + 1;
            let len = n - start;
            let mut nrm2 = 0.0;
            for i in start..n {
                let xr = self.gr[col_off + i];
                let xi = self.gi[col_off + i];
                nrm2 += xr * xr + xi * xi;
            }
            let norm = nrm2.sqrt();
            if norm == 0.0 {
                self.e[j] = 0.0;
                self.tau_v[j] = 0.0;
                self.phase_v[start] = ONE;
                continue;
            }
            let x0 = C64::new(self.gr[col_off + start], self.gi[col_off + start]);
            let r0 = x0.norm();
            let ph = if r0 > 0.0 { x0 / r0 } else { ONE };
            let q_v = -ph;
            let u0 = x0 - q_v * norm;
            let inv_u0 = ONE / u0;
            let tau = (r0 + norm) / norm;
            self.gr[col_off + start] = 1.0;
            self.gi[col_off + start] = 0.0;
            let ir = inv_u0.re;
            let ii = inv_u0.im;
            for i in (start + 1)..n {
                let xr = self.gr[col_off + i];
                let xi = self.gi[col_off + i];
                self.gr[col_off + i] = xr * ir - xi * ii;
                self.gi[col_off + i] = xr * ii + xi * ir;
            }
            self.tau_v[j] = tau;
            self.e[j] = norm;
            self.phase_v[start] = q_v;

            // `p = tau * G_sub * v` in unit-stride SoA `(pr, pi)`.
            self.pr[..len].fill(0.0);
            self.pi[..len].fill(0.0);
            for c_loc in 0..len {
                let c = start + c_loc;
                let vcr = self.gr[col_off + c];
                let vci = self.gi[col_off + c];
                let c_off = c * n;
                let d_cc = self.gr[c_off + c];
                let mut ur = d_cc * vcr;
                let mut ui = d_cc * vci;
                let gcr = &self.gr[c_off + c + 1..c_off + n];
                let gci = &self.gi[c_off + c + 1..c_off + n];
                let vrr = &self.gr[col_off + c + 1..col_off + n];
                let vri = &self.gi[col_off + c + 1..col_off + n];
                let pr_s = &mut self.pr[c_loc + 1..len];
                let pi_s = &mut self.pi[c_loc + 1..len];
                for t in 0..pr_s.len() {
                    let grt = gcr[t];
                    let git = gci[t];
                    pr_s[t] += grt * vcr - git * vci;
                    pi_s[t] += grt * vci + git * vcr;
                    ur += grt * vrr[t] + git * vri[t];
                    ui += grt * vri[t] - git * vrr[t];
                }
                self.pr[c_loc] += ur;
                self.pi[c_loc] += ui;
            }
            let mut v_dot_p = 0.0;
            for a_i in 0..len {
                self.pr[a_i] *= tau;
                self.pi[a_i] *= tau;
                v_dot_p += self.gr[col_off + start + a_i] * self.pr[a_i]
                    + self.gi[col_off + start + a_i] * self.pi[a_i];
            }
            let alpha = 0.5 * tau * v_dot_p;
            for a_i in 0..len {
                self.pr[a_i] -= self.gr[col_off + start + a_i] * alpha;
                self.pi[a_i] -= self.gi[col_off + start + a_i] * alpha;
            }
            // Hermitian rank-2 update on unit-stride SoA lower triangle: G -= v w^H + w v^H.
            for c_loc in 0..len {
                let c = start + c_loc;
                let c_off = c * n;
                let vcr = self.gr[col_off + c];
                let vci = self.gi[col_off + c];
                let wcr = self.pr[c_loc];
                let wci = self.pi[c_loc];
                let rem = len - c_loc;
                let (v_slice_r, g_slice_r) = {
                    let (left, right) = self.gr.split_at_mut(c_off + c);
                    (&left[col_off + c..col_off + n], &mut right[..rem])
                };
                let (v_slice_i, g_slice_i) = {
                    let (left, right) = self.gi.split_at_mut(c_off + c);
                    (&left[col_off + c..col_off + n], &mut right[..rem])
                };
                let w_slice_r = &self.pr[c_loc..len];
                let w_slice_i = &self.pi[c_loc..len];
                for t in 0..rem {
                    let vr = v_slice_r[t];
                    let vi = v_slice_i[t];
                    let wr = w_slice_r[t];
                    let wi = w_slice_i[t];
                    g_slice_r[t] -= vr * wcr + vi * wci + wr * vcr + wi * vci;
                    g_slice_i[t] -= vi * wcr - vr * wci + wi * vcr - wr * vci;
                }
                g_slice_i[0] = 0.0;
            }
            // Absorb diagonal unitary `D_{start}` onto column `start` strictly below diagonal.
            let s_off = start * n;
            let qr = q_v.re;
            let qi = q_v.im;
            for r in (start + 1)..n {
                let xr = self.gr[s_off + r];
                let xi = self.gi[s_off + r];
                self.gr[s_off + r] = xr * qr - xi * qi;
                self.gi[s_off + r] = xr * qi + xi * qr;
            }
        }
        for i in 0..n {
            self.d[i] = self.gr[i * n + i];
        }

        // 3. Real symmetric tridiagonal eigensolver `tql2` (ONLY ONE real factor `v_r`!).
        self.v_r.resize(nn, 0.0);
        tql2(n, &mut self.d[..n], &mut self.e[..n], &mut self.v_r);

        // Sort eigenvalues descending.
        self.perm.clear();
        self.perm.extend(0..n);
        let d_ref = &self.d;
        self.perm
            .sort_unstable_by(|&i, &j| d_ref[j].total_cmp(&d_ref[i]));

        let lam_max = self.d[self.perm[0]].max(0.0);
        if lam_max == 0.0 {
            return None;
        }
        let tol2 = (tol * tol).max(1e-14 * lam_max);
        let mut keep = 0usize;
        let mut disc = 0.0f64;
        for (rank, &idx) in self.perm.iter().enumerate() {
            let lam = self.d[idx].max(0.0);
            if lam > tol2 && rank < max_bond {
                keep += 1;
            } else if rank == 0 {
                keep = 1;
            } else {
                disc += lam;
            }
        }
        let lam_min_kept = self.d[self.perm[keep - 1]].max(0.0);
        if lam_min_kept < 1e-14 * lam_max {
            return None;
        }
        if max_bond >= n && keep < n && self.d[self.perm[keep]].max(0.0) > tol * tol {
            return None;
        }

        // 4. Truncated SoA back-transform of `V` (`n x keep` ONLY!).
        let nk = n * keep;
        self.vr_c.resize(nk, 0.0);
        self.vi_c.resize(nk, 0.0);
        for k in 0..keep {
            let src_off = self.perm[k] * n;
            let dst_off = k * n;
            for r in 0..n {
                let z = self.v_r[src_off + r];
                self.vr_c[dst_off + r] = self.phase_v[r].re * z;
                self.vi_c[dst_off + r] = self.phase_v[r].im * z;
            }
        }
        for j in (0..(n - 1)).rev() {
            let tau = self.tau_v[j];
            if tau == 0.0 {
                continue;
            }
            let col_off = j * n;
            let start = j + 1;
            let hr = &self.gr[col_off + start + 1..col_off + n];
            let hi = &self.gi[col_off + start + 1..col_off + n];
            for k in 0..keep {
                let v_off = k * n;
                let (head_r, vkr) = self.vr_c[v_off + start..v_off + n].split_at_mut(1);
                let (head_i, vki) = self.vi_c[v_off + start..v_off + n].split_at_mut(1);
                let mut dr = head_r[0];
                let mut di = head_i[0];
                for t in 0..hr.len() {
                    dr += hr[t] * vkr[t] + hi[t] * vki[t];
                    di += hr[t] * vki[t] - hi[t] * vkr[t];
                }
                let wr = dr * tau;
                let wi = di * tau;
                head_r[0] -= wr;
                head_i[0] -= wi;
                for t in 0..hr.len() {
                    vkr[t] -= wr * hr[t] - wi * hi[t];
                    vki[t] -= wr * hi[t] + wi * hr[t];
                }
            }
        }

        // Pack `v_tmp` from SoA `(vr_c, vi_c)`.
        self.v_tmp.resize(nk, ZERO);
        for i in 0..nk {
            self.v_tmp[i] = C64::new(self.vr_c[i], self.vi_c[i]);
        }

        // 5. Unit-stride SoA `U[:, k] = A * V[:, k]` + exact `s_k = ||A * V[:, k]||`.
        let mk = m * keep;
        self.ur_c.resize(mk, 0.0);
        self.ui_c.resize(mk, 0.0);
        self.svals.clear();
        for k in 0..keep {
            let v_off = k * n;
            let u_off = k * m;
            self.ur_c[u_off..u_off + m].fill(0.0);
            self.ui_c[u_off..u_off + m].fill(0.0);
            for c in 0..n {
                let vcr = self.vr_c[v_off + c];
                let vci = self.vi_c[v_off + c];
                let acr = &self.ar[c * m..(c + 1) * m];
                let aci = &self.ai[c * m..(c + 1) * m];
                let dr = &mut self.ur_c[u_off..u_off + m];
                let di = &mut self.ui_c[u_off..u_off + m];
                for r in 0..m {
                    dr[r] += acr[r] * vcr - aci[r] * vci;
                    di[r] += acr[r] * vci + aci[r] * vcr;
                }
            }
            if self.d[self.perm[k]].max(0.0) < 1e-7 * lam_max {
                for prev in 0..k {
                    let p_off = prev * m;
                    let mut dr = 0.0;
                    let mut di = 0.0;
                    for r in 0..m {
                        let pr = self.ur_c[p_off + r];
                        let pi = self.ui_c[p_off + r];
                        let cr = self.ur_c[u_off + r];
                        let ci = self.ui_c[u_off + r];
                        dr += pr * cr + pi * ci;
                        di += pr * ci - pi * cr;
                    }
                    for r in 0..m {
                        let pr = self.ur_c[p_off + r];
                        let pi = self.ui_c[p_off + r];
                        self.ur_c[u_off + r] -= pr * dr - pi * di;
                        self.ui_c[u_off + r] -= pr * di + pi * dr;
                    }
                }
            }
            let mut nrm2 = 0.0;
            for r in 0..m {
                let xr = self.ur_c[u_off + r];
                let xi = self.ui_c[u_off + r];
                nrm2 += xr * xr + xi * xi;
            }
            let sk = nrm2.sqrt();
            if sk <= 1e-15 {
                return None;
            }
            self.svals.push(sk);
            let inv_s = 1.0 / sk;
            for r in 0..m {
                self.ur_c[u_off + r] *= inv_s;
                self.ui_c[u_off + r] *= inv_s;
            }
        }
        self.u.resize(mk, ZERO);
        for i in 0..mk {
            self.u[i] = C64::new(self.ur_c[i], self.ui_c[i]);
        }
        Some((keep, disc))
    }

    /// Chan (1982) R-SVD: thin Householder QR `A = Q R`, core SVD on `n x n` `R`, then
    /// back-transform ONLY the `keep` columns of `U` through `Q`.
    fn compute_chan_rsvd(&mut self, m: usize, n: usize, max_bond: usize, tol: f64) -> (usize, f64) {
        self.tau_qr.resize(n, 0.0);
        // In-place Householder QR on `self.a` (`m x n`).
        for j in 0..n {
            let col_off = j * m;
            let mut nrm2 = 0.0;
            for i in j..m {
                nrm2 += self.a[col_off + i].norm_sqr();
            }
            let norm = nrm2.sqrt();
            if norm == 0.0 {
                self.tau_qr[j] = 0.0;
                continue;
            }
            let x0 = self.a[col_off + j];
            let r0 = x0.norm();
            let ph = if r0 > 0.0 { x0 / r0 } else { ONE };
            let beta = -ph * norm;
            let u0 = x0 - beta;
            let inv_u0 = ONE / u0;
            let tau = (r0 + norm) / norm;
            self.a[col_off + j] = beta;
            for i in (j + 1)..m {
                self.a[col_off + i] *= inv_u0;
            }
            self.tau_qr[j] = tau;

            // Apply H_j = I - tau * v * v^H to trailing columns c = j+1..n.
            for c in (j + 1)..n {
                let c_off = c * m;
                let mut dot = self.a[c_off + j];
                for i in (j + 1)..m {
                    dot += self.a[col_off + i].conj() * self.a[c_off + i];
                }
                let w = dot * tau;
                self.a[c_off + j] -= w;
                for i in (j + 1)..m {
                    let v = self.a[col_off + i];
                    self.a[c_off + i] -= w * v;
                }
            }
        }

        // Copy `n x n` upper triangle `R` into `self.r_core`.
        self.r_core.resize(n * n, ZERO);
        self.r_core[..n * n].fill(ZERO);
        for c in 0..n {
            let src_off = c * m;
            let dst_off = c * n;
            self.r_core[dst_off..dst_off + c + 1]
                .copy_from_slice(&self.a[src_off..src_off + c + 1]);
        }

        let (keep, disc) = self.compute_core_bidiag(n, n, max_bond, tol, true);

        // Embed `n x keep` `U_R` (currently in `self.u[..n * keep]`) into `m x keep` `U`,
        // then apply QR reflectors `Q = H_0 ... H_{n-1}` backwards onto `keep` columns only!
        // Expand in-place from back to front so we need zero extra buffer!
        self.u.resize(m * keep, ZERO);
        for k in (0..keep).rev() {
            let src = k * n;
            let dst = k * m;
            // Move rows 0..n (dst >= src since m > n), then zero rows n..m.
            for r in (0..n).rev() {
                self.u[dst + r] = self.u[src + r];
            }
            for r in n..m {
                self.u[dst + r] = ZERO;
            }
        }
        for j in (0..n).rev() {
            let tau = self.tau_qr[j];
            if tau == 0.0 {
                continue;
            }
            let col_off = j * m;
            for k in 0..keep {
                let u_off = k * m;
                let mut dot = self.u[u_off + j];
                for i in (j + 1)..m {
                    dot += self.a[col_off + i].conj() * self.u[u_off + i];
                }
                let w = dot * tau;
                self.u[u_off + j] -= w;
                for i in (j + 1)..m {
                    let v = self.a[col_off + i];
                    self.u[u_off + i] -= w * v;
                }
            }
        }
        (keep, disc)
    }

    /// Core complex Householder bidiagonalization + real Golub-Kahan SVD + truncated back-transform.
    /// Reads working matrix from `self.r_core` if `use_r_core`, else `self.a`.
    /// Writes `m x keep` `self.u` and `n x keep` `self.v_tmp` (both col-major).
    fn compute_core_bidiag(
        &mut self,
        m: usize,
        n: usize,
        max_bond: usize,
        tol: f64,
        use_r_core: bool,
    ) -> (usize, f64) {
        self.tau_u.resize(n, 0.0);
        self.tau_v.resize(n, 0.0);
        self.phase_u.resize(n, ONE);
        self.phase_v.resize(n, ONE);
        self.phase_v[0] = ONE;
        self.r_vecs.resize(n * n, ZERO);
        self.work_c.resize(m.max(n), ZERO);
        self.d.resize(n, 0.0);
        self.e.resize(n, 0.0);
        self.e[..n].fill(0.0);

        let mat: &mut [C64] = if use_r_core {
            &mut self.r_core[..m * n]
        } else {
            &mut self.a[..m * n]
        };

        // Step 1: Complex Householder bidiagonalization to real non-negative (d, e).
        for j in 0..n {
            // Left Householder on column j, rows j..m.
            let col_off = j * m;
            let mut nrm2 = 0.0;
            for i in j..m {
                nrm2 += mat[col_off + i].norm_sqr();
            }
            let norm = nrm2.sqrt();
            if norm == 0.0 {
                self.d[j] = 0.0;
                self.tau_u[j] = 0.0;
                self.phase_u[j] = ONE;
            } else {
                let x0 = mat[col_off + j];
                let r0 = x0.norm();
                let ph = if r0 > 0.0 { x0 / r0 } else { ONE };
                let p_u = -ph;
                let u0 = x0 - p_u * norm;
                let inv_u0 = ONE / u0;
                let tau = (r0 + norm) / norm;
                for i in (j + 1)..m {
                    mat[col_off + i] *= inv_u0;
                }
                self.tau_u[j] = tau;
                self.d[j] = norm;
                self.phase_u[j] = p_u;

                let p_u_conj = p_u.conj();
                for c in (j + 1)..n {
                    let c_off = c * m;
                    let mut dot = mat[c_off + j];
                    for i in (j + 1)..m {
                        dot += mat[col_off + i].conj() * mat[c_off + i];
                    }
                    let w = dot * tau;
                    mat[c_off + j] = (mat[c_off + j] - w) * p_u_conj;
                    for i in (j + 1)..m {
                        let v = mat[col_off + i];
                        mat[c_off + i] -= w * v;
                    }
                }
            }

            // Right Householder on row j, columns j+1..n.
            if j + 1 < n {
                let r_off = j * n;
                let len = n - j - 1;
                let mut nrm2 = 0.0;
                for t in 0..len {
                    let x = mat[(j + 1 + t) * m + j].conj();
                    self.r_vecs[r_off + t] = x;
                    nrm2 += x.norm_sqr();
                }
                let norm = nrm2.sqrt();
                if norm == 0.0 {
                    self.e[j] = 0.0;
                    self.tau_v[j] = 0.0;
                    self.phase_v[j + 1] = ONE;
                } else {
                    let x0 = self.r_vecs[r_off];
                    let r0 = x0.norm();
                    let ph = if r0 > 0.0 { x0 / r0 } else { ONE };
                    let q_v = -ph;
                    let u0 = x0 - q_v * norm;
                    let inv_u0 = ONE / u0;
                    let tau = (r0 + norm) / norm;
                    self.r_vecs[r_off] = ONE;
                    for t in 1..len {
                        self.r_vecs[r_off + t] *= inv_u0;
                    }
                    self.tau_v[j] = tau;
                    self.e[j] = norm;
                    self.phase_v[j + 1] = q_v;

                    if j + 1 < m {
                        // w[r] = sum_{t=0..len} mat[r, j+1+t] * v_r[t]
                        for r in (j + 1)..m {
                            self.work_c[r] = mat[(j + 1) * m + r];
                        }
                        for t in 1..len {
                            let vt = self.r_vecs[r_off + t];
                            let c_off = (j + 1 + t) * m;
                            for r in (j + 1)..m {
                                self.work_c[r] += mat[c_off + r] * vt;
                            }
                        }
                        // Update column j+1 with phase absorption `q_v`, and columns j+2..n.
                        let c0_off = (j + 1) * m;
                        for r in (j + 1)..m {
                            mat[c0_off + r] = (mat[c0_off + r] - self.work_c[r] * tau) * q_v;
                        }
                        for t in 1..len {
                            let scale = self.r_vecs[r_off + t].conj() * tau;
                            let c_off = (j + 1 + t) * m;
                            for r in (j + 1)..m {
                                mat[c_off + r] -= self.work_c[r] * scale;
                            }
                        }
                    }
                }
            }
        }

        // Step 2: Real Golub-Kahan implicit-shift QR SVD on bidiagonal (d, e).
        self.u_r.resize(n * n, 0.0);
        self.v_r.resize(n * n, 0.0);
        bidiag_svd_real(
            n,
            &mut self.d[..n],
            &mut self.e[..n],
            &mut self.u_r,
            &mut self.v_r,
        );

        // Sort singular values descending and compute truncation.
        self.perm.clear();
        self.perm.extend(0..n);
        let d_ref = &self.d;
        self.perm
            .sort_unstable_by(|&i, &j| d_ref[j].total_cmp(&d_ref[i]));

        self.svals.clear();
        let mut keep = 0usize;
        let mut disc = 0.0f64;
        for (rank, &idx) in self.perm.iter().enumerate() {
            let sv = self.d[idx];
            if sv > tol && rank < max_bond {
                self.svals.push(sv);
                keep += 1;
            } else if rank == 0 {
                self.svals.push(sv);
                keep = 1;
            } else {
                disc += sv * sv;
            }
        }

        // Step 3a: Truncated back-transform of left singular vectors `U` (`m x keep` ONLY!).
        self.u.resize(m * keep, ZERO);
        for k in 0..keep {
            let col_idx = self.perm[k];
            let src_off = col_idx * n;
            let dst_off = k * m;
            for r in 0..n {
                self.u[dst_off + r] = self.phase_u[r] * self.u_r[src_off + r];
            }
            for r in n..m {
                self.u[dst_off + r] = ZERO;
            }
        }
        let mat_ref: &[C64] = if use_r_core {
            &self.r_core[..m * n]
        } else {
            &self.a[..m * n]
        };
        for j in (0..n).rev() {
            let tau = self.tau_u[j];
            if tau == 0.0 {
                continue;
            }
            let col_off = j * m;
            for k in 0..keep {
                let u_off = k * m;
                let mut dot = self.u[u_off + j];
                for i in (j + 1)..m {
                    dot += mat_ref[col_off + i].conj() * self.u[u_off + i];
                }
                let w = dot * tau;
                self.u[u_off + j] -= w;
                for i in (j + 1)..m {
                    let v = mat_ref[col_off + i];
                    self.u[u_off + i] -= w * v;
                }
            }
        }

        // Step 3b: Truncated back-transform of right singular vectors `V` (`n x keep` ONLY!).
        self.v_tmp.resize(n * keep, ZERO);
        for k in 0..keep {
            let col_idx = self.perm[k];
            let src_off = col_idx * n;
            let dst_off = k * n;
            for r in 0..n {
                self.v_tmp[dst_off + r] = self.phase_v[r] * self.v_r[src_off + r];
            }
        }
        for j in (0..n.saturating_sub(1)).rev() {
            let tau = self.tau_v[j];
            if tau == 0.0 {
                continue;
            }
            let r_off = j * n;
            let len = n - j - 1;
            let start = j + 1;
            for k in 0..keep {
                let v_off = k * n;
                let mut dot = self.v_tmp[v_off + start];
                for t in 1..len {
                    dot += self.r_vecs[r_off + t].conj() * self.v_tmp[v_off + start + t];
                }
                let w = dot * tau;
                self.v_tmp[v_off + start] -= w;
                for t in 1..len {
                    let vr = self.r_vecs[r_off + t];
                    self.v_tmp[v_off + start + t] -= w * vr;
                }
            }
        }

        (keep, disc)
    }
}

#[inline]
fn givens(a: f64, b: f64) -> (f64, f64, f64) {
    if b == 0.0 {
        (1.0, 0.0, a)
    } else if a == 0.0 {
        (0.0, b.signum(), b.abs())
    } else if b.abs() > a.abs() {
        let t = a / b;
        let u = (1.0 + t * t).sqrt().copysign(b);
        let s = 1.0 / u;
        let c = s * t;
        (c, s, b * u)
    } else {
        let t = b / a;
        let u = (1.0 + t * t).sqrt().copysign(a);
        let c = 1.0 / u;
        let s = c * t;
        (c, s, a * u)
    }
}

#[inline]
fn rot_cols(mat: &mut [f64], n: usize, c1: usize, c2: usize, cs: f64, sn: f64) {
    let o1 = c1 * n;
    let o2 = c2 * n;
    for r in 0..n {
        let a = mat[o1 + r];
        let b = mat[o2 + r];
        mat[o1 + r] = cs * a + sn * b;
        mat[o2 + r] = -sn * a + cs * b;
    }
}

/// Bowdler-Martin-Reinsch-Wilkinson (1968) implicit QL algorithm `tql2` for real symmetric
/// tridiagonal `(d[0..n], e[0..n-1])` accumulating orthogonal eigenvectors `z` (`n x n` col-major).
pub(crate) fn tql2(n: usize, d: &mut [f64], e: &mut [f64], z: &mut [f64]) {
    z[..n * n].fill(0.0);
    for i in 0..n {
        z[i * n + i] = 1.0;
    }
    if n <= 1 {
        return;
    }
    e[n - 1] = 0.0;
    let eps = 1e-15;
    let mut f = 0.0f64;
    let mut tst1 = 0.0f64;

    for l in 0..n {
        tst1 = tst1.max(d[l].abs() + e[l].abs());
        let mut m = l;
        while m < n - 1 {
            if e[m].abs() <= eps * tst1 {
                break;
            }
            m += 1;
        }
        if m == l {
            d[l] += f;
            continue;
        }
        let mut iter = 0usize;
        while e[l].abs() > eps * tst1 && iter < 60 {
            iter += 1;
            let mut g = d[l];
            let mut p = (d[l + 1] - g) / (2.0 * e[l]);
            let r = p.hypot(1.0);
            let pr = if p < 0.0 { p - r } else { p + r };
            d[l] = e[l] / pr;
            d[l + 1] = e[l] * pr;
            let dl1 = d[l + 1];
            let h = g - d[l];
            for di in d.iter_mut().take(n).skip(l + 2) {
                *di -= h;
            }
            f += h;

            p = d[m];
            let mut c = 1.0;
            let mut c2 = 1.0;
            let mut c3 = 1.0;
            let el1 = e[l + 1];
            let mut s = 0.0;
            let mut s2 = 0.0;

            for i in (l..m).rev() {
                c3 = c2;
                c2 = c;
                s2 = s;
                g = c * e[i];
                let h_step = c * p;
                let r_step = p.hypot(e[i]);
                e[i + 1] = s * r_step;
                s = e[i] / r_step;
                c = p / r_step;
                p = c * d[i] - s * g;
                d[i + 1] = h_step + s * (c * g + s * d[i]);

                // Accumulate eigenvectors into columns (i, i+1) of z.
                let o0 = i * n;
                let o1 = (i + 1) * n;
                for k in 0..n {
                    let h_z = z[o1 + k];
                    let z0 = z[o0 + k];
                    z[o1 + k] = s * z0 + c * h_z;
                    z[o0 + k] = c * z0 - s * h_z;
                }
            }
            p = -s * s2 * c3 * el1 * e[l] / dl1;
            e[l] = s * p;
            d[l] = c * p;
        }
        d[l] += f;
        e[l] = 0.0;
    }
}

/// Real upper-bidiagonal SVD (`B = U * diag(d) * V^T`) using Golub-Kahan implicit
/// Wilkinson-shift QR iteration, operating 100% in real `f64` with scale normalization.
fn bidiag_svd_real(n: usize, d: &mut [f64], e: &mut [f64], u: &mut [f64], v: &mut [f64]) {
    u[..n * n].fill(0.0);
    v[..n * n].fill(0.0);
    for i in 0..n {
        u[i * n + i] = 1.0;
        v[i * n + i] = 1.0;
    }
    if n <= 1 {
        if n == 1 && d[0] < 0.0 {
            d[0] = -d[0];
            u[0] = -1.0;
        }
        return;
    }

    // Scale normalization prevents overflow/underflow in `d*d + e*e` shift arithmetic.
    let mut scale = 0.0f64;
    for i in 0..n {
        scale = scale.max(d[i].abs());
        if i + 1 < n {
            scale = scale.max(e[i].abs());
        }
    }
    if scale == 0.0 {
        return;
    }
    let inv_scale = 1.0 / scale;
    for i in 0..n {
        d[i] *= inv_scale;
        if i + 1 < n {
            e[i] *= inv_scale;
        }
    }

    let eps = 1e-15;
    let max_iter = 60 * n;
    let mut q = n - 1;
    let mut iter = 0usize;

    while q > 0 && iter < max_iter {
        iter += 1;
        // Deflate trailing converged superdiagonals.
        while q > 0 && e[q - 1].abs() <= eps * (d[q - 1].abs() + d[q].abs() + eps) {
            e[q - 1] = 0.0;
            q -= 1;
        }
        if q == 0 {
            break;
        }

        // Find start `l` of unreduced bottom block `l..=q`.
        let mut l = q;
        while l > 0 && e[l - 1].abs() > eps * (d[l - 1].abs() + d[l].abs() + eps) {
            l -= 1;
        }
        if l > 0 {
            e[l - 1] = 0.0;
        }

        // Check for a negligible diagonal `d[k]` inside `l..q`; if found, chase `e[k]` out.
        let mut split_zero = None;
        for (k, dk) in d.iter_mut().enumerate().take(q).skip(l) {
            if dk.abs() <= eps {
                *dk = 0.0;
                split_zero = Some(k);
                break;
            }
        }
        if let Some(k) = split_zero {
            let mut f = e[k];
            e[k] = 0.0;
            for i in (k + 1)..=q {
                let (cs, sn, r) = givens(d[i], f);
                d[i] = r;
                // Left rotation on rows (k, i) -> U columns (k, i):
                // [ c  -s ] [ 0   f  ] = [ -s*d[i] + c*f ... ] -> wait: we zero f at (k, i) against d[i] at (i, i):
                // [ c  s ] [ d[i] ] = [ r ] and [ -s  c ] [ f ] = [ 0 ] -> applied to rows (i, k)!
                // Wait: rot_cols(u, n, i, k, cs, sn) applies [cs, -sn; sn, cs] on right of U = [cs, sn; -sn, cs] on rows (i, k)!
                rot_cols(u, n, i, k, cs, sn);
                if i < q {
                    f = -sn * e[i];
                    e[i] *= cs;
                }
            }
            continue;
        }

        // Wilkinson shift from trailing 2x2 of B^T B.
        let dm = d[q - 1];
        let dn = d[q];
        let em1 = e[q - 1];
        let em2 = if q >= 2 { e[q - 2] } else { 0.0 };
        let t11 = dm * dm + em2 * em2;
        let t22 = dn * dn + em1 * em1;
        let t12 = dm * em1;
        let diff = 0.5 * (t11 - t22);
        let mu = t22
            - (t12 * t12)
                / (diff
                    + diff
                        .hypot(t12)
                        .copysign(if diff == 0.0 { 1.0 } else { diff }));

        // Implicit Golub-Kahan bulge chase from l to q.
        let mut f = d[l] * d[l] - mu;
        let mut g = d[l] * e[l];
        for k in l..q {
            // Right Givens on columns (k, k+1) to zero g.
            let (cs, sn, _) = givens(f, g);
            if k > l {
                e[k - 1] = cs * f + sn * g;
            }
            let dk = d[k];
            let ek = e[k];
            let dk1 = d[k + 1];
            f = cs * dk + sn * ek;
            e[k] = -sn * dk + cs * ek;
            g = sn * dk1;
            d[k + 1] = cs * dk1;
            rot_cols(v, n, k, k + 1, cs, sn);

            // Left Givens on rows (k, k+1) to zero subdiagonal bulge `g`.
            let (cs, sn, r) = givens(f, g);
            d[k] = r;
            let ek_new = e[k];
            let dk1_new = d[k + 1];
            f = cs * ek_new + sn * dk1_new;
            d[k + 1] = -sn * ek_new + cs * dk1_new;
            if k + 1 < q {
                let ek1 = e[k + 1];
                g = sn * ek1;
                e[k + 1] = cs * ek1;
            }
            rot_cols(u, n, k, k + 1, cs, sn);
        }
        e[q - 1] = f;
    }

    // Rescale singular values and ensure non-negativity.
    for (k, dk) in d.iter_mut().enumerate().take(n) {
        if *dk < 0.0 {
            *dk = -*dk;
            let off = k * n;
            for r in 0..n {
                u[off + r] = -u[off + r];
            }
        }
        *dk *= scale;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::random::Pcg;
    use nalgebra::DMatrix;

    fn verify_case(rows: usize, cols: usize, seed: u64, rank_cap: Option<usize>) {
        let mut rng = Pcg::new(seed);
        let mut mat = DMatrix::<C64>::zeros(rows, cols);
        if let Some(rk) = rank_cap {
            let mut a = DMatrix::<C64>::zeros(rows, rk);
            let mut b = DMatrix::<C64>::zeros(rk, cols);
            for x in a.as_mut_slice() {
                *x = C64::new(rng.uniform() - 0.5, rng.uniform() - 0.5);
            }
            for x in b.as_mut_slice() {
                *x = C64::new(rng.uniform() - 0.5, rng.uniform() - 0.5);
            }
            mat = &a * &b;
        } else {
            for x in mat.as_mut_slice() {
                *x = C64::new(rng.uniform() - 0.5, rng.uniform() - 0.5);
            }
        }

        let mut ws = SvdWorkspace::new(rows.max(cols));
        let (keep, disc) = ws.compute_truncated(rows, cols, mat.as_slice(), rows.min(cols), 1e-13);

        // Compare against nalgebra SVD.
        let ref_svd = mat.clone().svd(true, true);
        let ref_s = &ref_svd.singular_values;
        for k in 0..keep {
            assert!(
                (ws.svals[k] - ref_s[k]).abs() < 1e-11 * (1.0 + ref_s[0]),
                "shape {rows}x{cols} s[{k}]: got {} vs {}",
                ws.svals[k],
                ref_s[k]
            );
        }
        assert!(disc < 1e-22, "unexpected disc {disc} for full keep");

        // Reconstruct U * S * V^H and verify exactness + unitarity.
        let mut max_err = 0.0f64;
        for c in 0..cols {
            for r in 0..rows {
                let mut sum = ZERO;
                for k in 0..keep {
                    sum += ws.u[k * rows + r] * ws.svals[k] * ws.vh[c * keep + k];
                }
                max_err = max_err.max((sum - mat[(r, c)]).norm());
            }
        }
        assert!(
            max_err < 1e-11 * (1.0 + ref_s[0]),
            "shape {rows}x{cols} reconstruction max_err={max_err}"
        );

        // Verify U^H U = I_keep and V^H V = I_keep.
        for i in 0..keep {
            for j in 0..keep {
                let mut du = ZERO;
                for r in 0..rows {
                    du += ws.u[i * rows + r].conj() * ws.u[j * rows + r];
                }
                let expected = if i == j { ONE } else { ZERO };
                assert!((du - expected).norm() < 1e-11, "U not unitary at ({i},{j})");

                let mut dv = ZERO;
                for c in 0..cols {
                    dv += ws.vh[c * keep + i] * ws.vh[c * keep + j].conj();
                }
                assert!(
                    (dv - expected).norm() < 1e-11,
                    "Vh not unitary at ({i},{j})"
                );
            }
        }
    }

    #[test]
    fn svd_matches_nalgebra_across_shapes() {
        for &(r, c, seed, rk) in &[
            (1, 1, 1, None),
            (2, 1, 2, None),
            (1, 6, 3, None),
            (2, 2, 4, None),
            (4, 4, 5, None),
            (8, 2, 6, None),
            (2, 10, 7, None),
            (40, 8, 8, None),
            (8, 40, 9, None),
            (24, 24, 10, None),
            (40, 40, 11, None),
            (48, 48, 12, None),
            (16, 16, 13, Some(4)),
            (20, 12, 14, Some(3)),
            (12, 20, 15, Some(5)),
        ] {
            verify_case(r, c, seed, rk);
        }
    }

    #[test]
    fn svd_truncation_matches_nalgebra() {
        let mut rng = Pcg::new(99);
        let mut mat = DMatrix::<C64>::zeros(40, 40);
        for x in mat.as_mut_slice() {
            *x = C64::new(rng.uniform() - 0.5, rng.uniform() - 0.5);
        }
        let ref_svd = mat.clone().svd(true, true);
        let ref_disc: f64 = ref_svd.singular_values.iter().skip(20).map(|s| s * s).sum();

        let mut ws = SvdWorkspace::new(40);
        let (keep, disc) = ws.compute_truncated(40, 40, mat.as_slice(), 20, 1e-13);
        assert_eq!(keep, 20);
        assert!((disc - ref_disc).abs() < 1e-11, "disc {disc} vs {ref_disc}");
    }
}
