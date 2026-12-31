//! Tier 4 1D Matrix Product State simulator: qubit-to-site permutation tracking,
//! direct 2-site theta construction, Householder QR right-canonicalization,
//! O(chi) Born sampling, and truncated Pauli contractions.
//! See docs/algorithms/circuit.md and https://github.com/Porismo/Perf-Canon.
use super::statevector::{gate_1q_matrix, gate_2q_matrix};
use super::svd::SvdWorkspace;
use super::{Circuit, Op, PauliBits, C64, MAX_MPS_QUBITS};
use crate::random::Pcg;
use anyhow::{ensure, Result};
use nalgebra::DMatrix;
use serde_json::{json, Value};
use std::collections::BTreeMap;

// ===== TIER 4: 1D MATRIX PRODUCT STATE (PERMUTATION-TRACKED + DIRECT THETA) =====

#[derive(Clone)]
pub(crate) struct Site {
    pub(crate) chi_l: usize,
    pub(crate) chi_r: usize,
    /// Two matrices `[s=0, s=1]`, each `chi_l x chi_r`.
    pub(crate) data: [DMatrix<C64>; 2],
}

pub(crate) struct Mps {
    pub(crate) sites: Vec<Site>,
    pub(crate) max_bond: usize,
    pub(crate) discarded_weight: f64,
    /// Logical qubit `q` currently resides at physical MPS site `q2s[q]`.
    q2s: Vec<usize>,
    /// Physical MPS site `s` currently holds logical qubit `s2q[s]`.
    s2q: Vec<usize>,
    /// Reusable zero-allocation scratch buffers for 2-qubit contraction & SVD.
    raw_buf: Vec<C64>,
    theta_buf: Vec<C64>,
    svd: SvdWorkspace,
}

#[inline]
fn gemm_col_major(m: usize, k: usize, n: usize, a: &[C64], b: &[C64], out: &mut [C64]) {
    let zero = C64::new(0.0, 0.0);
    out[..m * n].fill(zero);
    for c in 0..n {
        let b_col = &b[c * k..(c + 1) * k];
        let o_col = &mut out[c * m..(c + 1) * m];
        for p in 0..k {
            let bp = b_col[p];
            let br = bp.re;
            let bi = bp.im;
            if br == 0.0 && bi == 0.0 {
                continue;
            }
            let a_col = &a[p * m..(p + 1) * m];
            for r in 0..m {
                let x = a_col[r];
                o_col[r].re += x.re * br - x.im * bi;
                o_col[r].im += x.re * bi + x.im * br;
            }
        }
    }
}

impl Mps {
    pub(crate) fn product_zero(n: usize, max_bond: usize) -> Self {
        let mut sites = Vec::with_capacity(n);
        for _ in 0..n {
            sites.push(Site {
                chi_l: 1,
                chi_r: 1,
                data: [
                    DMatrix::from_element(1, 1, C64::new(1.0, 0.0)),
                    DMatrix::from_element(1, 1, C64::new(0.0, 0.0)),
                ],
            });
        }
        let max_theta = (2 * max_bond).max(4);
        Self {
            sites,
            max_bond,
            discarded_weight: 0.0,
            q2s: (0..n).collect(),
            s2q: (0..n).collect(),
            raw_buf: Vec::with_capacity(4 * max_bond * max_bond),
            theta_buf: Vec::with_capacity(max_theta * max_theta),
            svd: SvdWorkspace::new(max_theta),
        }
    }

    pub(crate) fn apply_1q(&mut self, q: usize, u: [[C64; 2]; 2]) {
        let site_idx = self.q2s[q];
        let [ref mut d0, ref mut d1] = self.sites[site_idx].data;
        let s0 = d0.as_mut_slice();
        let s1 = d1.as_mut_slice();
        let u00 = u[0][0];
        let u01 = u[0][1];
        let u10 = u[1][0];
        let u11 = u[1][1];
        for (a0, a1) in s0.iter_mut().zip(s1.iter_mut()) {
            let x0 = *a0;
            let x1 = *a1;
            *a0 = x0 * u00 + x1 * u01;
            *a1 = x0 * u10 + x1 * u11;
        }
    }

    /// Apply a 2-qubit unitary `u` to adjacent physical sites `(i, i+1)` and SVD-truncate
    /// using zero-allocation flat GEMM + Chan R-SVD / truncated-backtransform complex SVD.
    pub(crate) fn apply_adjacent_2q(&mut self, i: usize, u: [[C64; 4]; 4]) {
        let chi_l = self.sites[i].chi_l;
        let chi_m = self.sites[i].chi_r;
        let chi_r = self.sites[i + 1].chi_r;
        let blk = chi_l * chi_r;
        let zero = C64::new(0.0, 0.0);

        self.raw_buf.resize(4 * blk, zero);
        {
            let a0 = self.sites[i].data[0].as_slice();
            let a1 = self.sites[i].data[1].as_slice();
            let b0 = self.sites[i + 1].data[0].as_slice();
            let b1 = self.sites[i + 1].data[1].as_slice();
            gemm_col_major(chi_l, chi_m, chi_r, a0, b0, &mut self.raw_buf[0..blk]);
            gemm_col_major(chi_l, chi_m, chi_r, a0, b1, &mut self.raw_buf[blk..2 * blk]);
            gemm_col_major(
                chi_l,
                chi_m,
                chi_r,
                a1,
                b0,
                &mut self.raw_buf[2 * blk..3 * blk],
            );
            gemm_col_major(
                chi_l,
                chi_m,
                chi_r,
                a1,
                b1,
                &mut self.raw_buf[3 * blk..4 * blk],
            );
        }

        let rows = 2 * chi_l;
        let cols = 2 * chi_r;
        self.theta_buf.resize(rows * cols, zero);
        self.theta_buf[..rows * cols].fill(zero);

        for (out_idx, row) in u.iter().enumerate() {
            let s0 = out_idx >> 1;
            let s1 = out_idx & 1;
            let r_off = s0 * chi_l;
            let c_off = s1 * chi_r;
            for (in_idx, &coeff) in row.iter().enumerate() {
                if coeff.norm_sqr() > 0.0 {
                    let src = &self.raw_buf[in_idx * blk..(in_idx + 1) * blk];
                    for c in 0..chi_r {
                        let dst_col = (c_off + c) * rows + r_off;
                        let src_col = c * chi_l;
                        for r in 0..chi_l {
                            self.theta_buf[dst_col + r] += src[src_col + r] * coeff;
                        }
                    }
                }
            }
        }

        let (keep, disc) = self.svd.compute_truncated(
            rows,
            cols,
            &self.theta_buf[..rows * cols],
            self.max_bond,
            1e-13,
        );
        self.discarded_weight += disc;

        let kept_norm: f64 = self.svd.svals[..keep]
            .iter()
            .map(|s| s * s)
            .sum::<f64>()
            .sqrt();
        let inv_norm = if kept_norm > 1e-15 {
            1.0 / kept_norm
        } else {
            1.0
        };

        // Reuse existing site buffers in-place whenever bond dimension is unchanged!
        if self.sites[i].chi_r != keep {
            self.sites[i].chi_r = keep;
            self.sites[i].data = [
                DMatrix::<C64>::zeros(chi_l, keep),
                DMatrix::<C64>::zeros(chi_l, keep),
            ];
        }
        if self.sites[i + 1].chi_l != keep {
            self.sites[i + 1].chi_l = keep;
            self.sites[i + 1].data = [
                DMatrix::<C64>::zeros(keep, chi_r),
                DMatrix::<C64>::zeros(keep, chi_r),
            ];
        }

        let [ref mut l0_m, ref mut l1_m] = self.sites[i].data;
        let l0 = l0_m.as_mut_slice();
        let l1 = l1_m.as_mut_slice();
        for k in 0..keep {
            let sq = (self.svd.svals[k] * inv_norm).sqrt();
            let u_col = k * rows;
            let l_col = k * chi_l;
            for r in 0..chi_l {
                l0[l_col + r] = self.svd.u[u_col + r] * sq;
                l1[l_col + r] = self.svd.u[u_col + chi_l + r] * sq;
            }
        }

        let [ref mut r0_m, ref mut r1_m] = self.sites[i + 1].data;
        let r0 = r0_m.as_mut_slice();
        let r1 = r1_m.as_mut_slice();
        for c in 0..chi_r {
            let dst = c * keep;
            let vh0 = c * keep;
            let vh1 = (chi_r + c) * keep;
            for k in 0..keep {
                let sq = (self.svd.svals[k] * inv_norm).sqrt();
                r0[dst + k] = self.svd.vh[vh0 + k] * sq;
                r1[dst + k] = self.svd.vh[vh1 + k] * sq;
            }
        }
    }

    fn swap_physical(&mut self, i: usize, swap_m: [[C64; 4]; 4]) {
        self.apply_adjacent_2q(i, swap_m);
        let qa = self.s2q[i];
        let qb = self.s2q[i + 1];
        self.s2q.swap(i, i + 1);
        self.q2s[qa] = i + 1;
        self.q2s[qb] = i;
    }

    /// Apply 2-qubit gate on logical qubits `(a, b)` using permutation tracking: moves the
    /// two qubits adjacent WITHOUT swapping back (halving O(chi^3) SWAP SVDs!).
    pub(crate) fn apply_2q(&mut self, a: usize, b: usize, u: [[C64; 4]; 4]) {
        let sa = self.q2s[a];
        let sb = self.q2s[b];
        let (lo, hi, swapped) = if sa < sb {
            (sa, sb, false)
        } else {
            (sb, sa, true)
        };
        let eff_u = if swapped {
            let perm = [0, 2, 1, 3];
            let mut m = [[C64::new(0.0, 0.0); 4]; 4];
            for r in 0..4 {
                for c in 0..4 {
                    m[perm[r]][perm[c]] = u[r][c];
                }
            }
            m
        } else {
            u
        };
        if hi > lo + 1 {
            let (_, _, swap_m) = gate_2q_matrix(Op::Swap(0, 1)).unwrap();
            // Meet in the middle to minimize total bond swaps.
            let mid = (lo + hi) / 2;
            for k in lo..mid {
                self.swap_physical(k, swap_m);
            }
            for k in (mid + 1..hi).rev() {
                self.swap_physical(k, swap_m);
            }
            self.apply_adjacent_2q(mid, eff_u);
        } else {
            self.apply_adjacent_2q(lo, eff_u);
        }
    }

    /// Bring the MPS into exact right-canonical form via Householder QR from right to left
    /// and normalize site 0. Afterwards every site `q >= 1` satisfies
    /// `sum_s B_q[s] B_q[s]^dagger = I`, so sampling uses `O(chi)` norm checks (`v.norm_squared()`)
    /// and local Pauli expectations truncate at `last_active_site`.
    pub(crate) fn right_canonicalize(&mut self) {
        let n = self.sites.len();
        for q in (1..n).rev() {
            let chi_l = self.sites[q].chi_l;
            let chi_r = self.sites[q].chi_r;
            let mut mh = DMatrix::<C64>::zeros(2 * chi_r, chi_l);
            for r in 0..chi_l {
                for c in 0..chi_r {
                    mh[(c, r)] = self.sites[q].data[0][(r, c)].conj();
                    mh[(chi_r + c, r)] = self.sites[q].data[1][(r, c)].conj();
                }
            }
            let qr = mh.qr();
            let q_mat = qr.q();
            let r_mat = qr.r();
            let keep = q_mat.ncols().min(self.max_bond).max(1);
            let rh = r_mat.rows(0, keep).adjoint();
            let mut r0 = DMatrix::<C64>::zeros(keep, chi_r);
            let mut r1 = DMatrix::<C64>::zeros(keep, chi_r);
            for k in 0..keep {
                for c in 0..chi_r {
                    r0[(k, c)] = q_mat[(c, k)].conj();
                    r1[(k, c)] = q_mat[(chi_r + c, k)].conj();
                }
            }
            self.sites[q] = Site {
                chi_l: keep,
                chi_r,
                data: [r0, r1],
            };
            let p0 = &self.sites[q - 1].data[0] * &rh;
            let p1 = &self.sites[q - 1].data[1] * &rh;
            self.sites[q - 1].chi_r = keep;
            self.sites[q - 1].data = [p0, p1];
        }
        let nrm0 =
            (self.sites[0].data[0].norm_squared() + self.sites[0].data[1].norm_squared()).sqrt();
        if nrm0 > 1e-15 {
            self.sites[0].data[0] /= C64::new(nrm0, 0.0);
            self.sites[0].data[1] /= C64::new(nrm0, 0.0);
        }
    }

    /// Evaluate `<psi | P | psi>` on a right-canonical normalized MPS, stopping at the
    /// rightmost active physical site (all trailing sites contract to `I`!) using reusable
    /// flat scratch buffers with zero per-site `DMatrix` allocations.
    fn expectation_pauli_rc(&self, p: &PauliBits) -> f64 {
        let mut last_active = None;
        for site_idx in (0..self.sites.len()).rev() {
            let (px, pz) = p.get(self.s2q[site_idx]);
            if px || pz {
                last_active = Some(site_idx);
                break;
            }
        }
        let Some(end) = last_active else {
            return 1.0;
        };
        let zero = C64::new(0.0, 0.0);
        let cap = (self.max_bond * self.max_bond).max(1);
        let mut env = Vec::with_capacity(cap);
        let mut tmp = Vec::with_capacity(cap);
        let mut next_env = Vec::with_capacity(cap);
        env.push(C64::new(1.0, 0.0));
        let mut env_dim = 1usize;

        // Accumulate `next += coeff * bra^H * env * ket` where bra/ket are `chi_l x chi_r` col-major.
        let accum_transfer = |chi_l: usize,
                              chi_r: usize,
                              env_buf: &[C64],
                              bra: &[C64],
                              ket: &[C64],
                              coeff: C64,
                              tmp_buf: &mut Vec<C64>,
                              dst: &mut [C64]| {
            // tmp = env * ket (chi_l x chi_r)
            tmp_buf.resize(chi_l * chi_r, zero);
            gemm_col_major(chi_l, chi_l, chi_r, env_buf, ket, tmp_buf);
            // dst[c2 * chi_r + c1] += coeff * sum_r bra[c1 * chi_l + r].conj() * tmp[c2 * chi_l + r]
            for c2 in 0..chi_r {
                let t_col = &tmp_buf[c2 * chi_l..(c2 + 1) * chi_l];
                let d_col = &mut dst[c2 * chi_r..(c2 + 1) * chi_r];
                for c1 in 0..chi_r {
                    let b_col = &bra[c1 * chi_l..(c1 + 1) * chi_l];
                    let mut acc = zero;
                    for r in 0..chi_l {
                        acc += b_col[r].conj() * t_col[r];
                    }
                    d_col[c1] += acc * coeff;
                }
            }
        };

        for site_idx in 0..=end {
            let site = &self.sites[site_idx];
            let chi_l = site.chi_l;
            let chi_r = site.chi_r;
            debug_assert_eq!(env_dim, chi_l);
            let d0 = site.data[0].as_slice();
            let d1 = site.data[1].as_slice();
            next_env.resize(chi_r * chi_r, zero);
            next_env[..chi_r * chi_r].fill(zero);
            let (px, pz) = p.get(self.s2q[site_idx]);
            match (px, pz) {
                (false, false) => {
                    accum_transfer(
                        chi_l,
                        chi_r,
                        &env,
                        d0,
                        d0,
                        C64::new(1.0, 0.0),
                        &mut tmp,
                        &mut next_env,
                    );
                    accum_transfer(
                        chi_l,
                        chi_r,
                        &env,
                        d1,
                        d1,
                        C64::new(1.0, 0.0),
                        &mut tmp,
                        &mut next_env,
                    );
                }
                (false, true) => {
                    accum_transfer(
                        chi_l,
                        chi_r,
                        &env,
                        d0,
                        d0,
                        C64::new(1.0, 0.0),
                        &mut tmp,
                        &mut next_env,
                    );
                    accum_transfer(
                        chi_l,
                        chi_r,
                        &env,
                        d1,
                        d1,
                        C64::new(-1.0, 0.0),
                        &mut tmp,
                        &mut next_env,
                    );
                }
                (true, false) => {
                    accum_transfer(
                        chi_l,
                        chi_r,
                        &env,
                        d0,
                        d1,
                        C64::new(1.0, 0.0),
                        &mut tmp,
                        &mut next_env,
                    );
                    accum_transfer(
                        chi_l,
                        chi_r,
                        &env,
                        d1,
                        d0,
                        C64::new(1.0, 0.0),
                        &mut tmp,
                        &mut next_env,
                    );
                }
                (true, true) => {
                    accum_transfer(
                        chi_l,
                        chi_r,
                        &env,
                        d0,
                        d1,
                        C64::new(0.0, -1.0),
                        &mut tmp,
                        &mut next_env,
                    );
                    accum_transfer(
                        chi_l,
                        chi_r,
                        &env,
                        d1,
                        d0,
                        C64::new(0.0, 1.0),
                        &mut tmp,
                        &mut next_env,
                    );
                }
            }
            std::mem::swap(&mut env, &mut next_env);
            env_dim = chi_r;
        }
        // Remaining sites `end+1..n` are right-canonical, so their right environment is `I`: trace(env)!
        let mut tr = 0.0;
        for k in 0..env_dim {
            tr += env[k * env_dim + k].re;
        }
        tr
    }

    /// Evaluate a sum of Pauli observables after right-canonicalizing once.
    pub(crate) fn expectation_sum(&mut self, terms: &[(f64, PauliBits)]) -> f64 {
        self.right_canonicalize();
        terms
            .iter()
            .map(|(c, p)| c * self.expectation_pauli_rc(p))
            .sum()
    }

    /// Exact conditional left-to-right Z-basis Born sampling on a right-canonical MPS
    /// (`O(chi^2)` per site per shot using preallocated L1-resident scratch buffers, zero
    /// per-shot or per-site heap allocations!).
    fn sample_shots_rc(&self, shots: usize, seed: u64) -> BTreeMap<String, usize> {
        let n = self.sites.len();
        let mut rng = Pcg::new(seed);
        let mut counts: BTreeMap<String, usize> = BTreeMap::new();
        let mut logical_bits = vec![b'0'; n];
        let cap = self.max_bond.max(1);
        let zero = C64::new(0.0, 0.0);
        let mut left = vec![zero; cap];
        let mut v0 = vec![zero; cap];
        let mut v1 = vec![zero; cap];

        for _ in 0..shots {
            left[0] = C64::new(1.0, 0.0);
            for site_idx in 0..n {
                let s = &self.sites[site_idx];
                let chi_l = s.chi_l;
                let chi_r = s.chi_r;
                let d0 = s.data[0].as_slice();
                let d1 = s.data[1].as_slice();
                let mut p0 = 0.0f64;
                let mut p1 = 0.0f64;
                for c in 0..chi_r {
                    let off = c * chi_l;
                    let mut a0 = zero;
                    let mut a1 = zero;
                    for r in 0..chi_l {
                        let lr = left[r];
                        a0 += lr * d0[off + r];
                        a1 += lr * d1[off + r];
                    }
                    v0[c] = a0;
                    v1[c] = a1;
                    p0 += a0.norm_sqr();
                    p1 += a1.norm_sqr();
                }
                let tot = p0 + p1;
                let logical_q = self.s2q[site_idx];
                if tot > 0.0 && rng.uniform() * tot < p0 {
                    logical_bits[logical_q] = b'0';
                    let inv = 1.0 / p0.sqrt().max(1e-15);
                    for c in 0..chi_r {
                        left[c] = v0[c] * inv;
                    }
                } else {
                    logical_bits[logical_q] = b'1';
                    let inv = 1.0 / p1.sqrt().max(1e-15);
                    for c in 0..chi_r {
                        left[c] = v1[c] * inv;
                    }
                }
            }
            let s = std::str::from_utf8(&logical_bits).unwrap();
            if let Some(cnt) = counts.get_mut(s) {
                *cnt += 1;
            } else {
                counts.insert(s.to_owned(), 1);
            }
        }
        counts
    }
}

pub(super) fn run_mps(
    circuit: &Circuit,
    obs: Option<&[(f64, PauliBits)]>,
    shots: usize,
    seed: u64,
    max_bond: usize,
) -> Result<Value> {
    ensure!(
        circuit.n <= MAX_MPS_QUBITS,
        "mps backend supports at most {MAX_MPS_QUBITS} qubits"
    );
    let mut mps = Mps::product_zero(circuit.n, max_bond);
    for &op in &circuit.ops {
        if let Some((q, u)) = gate_1q_matrix(op) {
            mps.apply_1q(q, u);
        } else if let Some((a, b, u)) = gate_2q_matrix(op) {
            mps.apply_2q(a, b, u);
        }
    }
    mps.right_canonicalize();
    let expectation = obs.map(|terms| {
        terms
            .iter()
            .map(|(c, p)| c * mps.expectation_pauli_rc(p))
            .sum::<f64>()
    });
    let counts = mps.sample_shots_rc(shots, seed);
    let l1_obs = obs
        .map(|t| t.iter().map(|(c, _)| c.abs()).sum::<f64>())
        .unwrap_or(1.0);
    let err = 2.0 * l1_obs * mps.discarded_weight.sqrt();

    Ok(json!({
        "n": circuit.n,
        "gates": circuit.ops.len(),
        "method": "mps",
        "expectation": expectation,
        "error_bound": err,
        "max_bond": max_bond,
        "counts": counts,
    }))
}
