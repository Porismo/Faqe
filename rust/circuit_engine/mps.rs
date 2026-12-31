//! Tier 4 1D Matrix Product State simulator: qubit-to-site permutation tracking,
//! direct 2-site theta construction, Householder QR right-canonicalization,
//! O(chi) Born sampling, and truncated Pauli contractions.
//! See docs/algorithms/circuit.md and docs/performance-doctrine.md.
use super::statevector::{gate_1q_matrix, gate_2q_matrix};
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
        Self {
            sites,
            max_bond,
            discarded_weight: 0.0,
            q2s: (0..n).collect(),
            s2q: (0..n).collect(),
        }
    }

    pub(crate) fn apply_1q(&mut self, q: usize, u: [[C64; 2]; 2]) {
        let site_idx = self.q2s[q];
        let s = &mut self.sites[site_idx];
        let a0 = &s.data[0];
        let a1 = &s.data[1];
        let b0 = a0 * u[0][0] + a1 * u[0][1];
        let b1 = a0 * u[1][0] + a1 * u[1][1];
        s.data = [b0, b1];
    }

    /// Apply a 2-qubit unitary `u` to adjacent physical sites `(i, i+1)` and SVD-truncate.
    /// Accumulates directly into `theta` (eliminating 4 intermediate `DMatrix` allocations).
    pub(crate) fn apply_adjacent_2q(&mut self, i: usize, u: [[C64; 4]; 4]) {
        let chi_l = self.sites[i].chi_l;
        let chi_r = self.sites[i + 1].chi_r;

        let t00 = &self.sites[i].data[0] * &self.sites[i + 1].data[0];
        let t01 = &self.sites[i].data[0] * &self.sites[i + 1].data[1];
        let t10 = &self.sites[i].data[1] * &self.sites[i + 1].data[0];
        let t11 = &self.sites[i].data[1] * &self.sites[i + 1].data[1];
        let raw = [&t00, &t01, &t10, &t11];

        let mut theta = DMatrix::<C64>::zeros(2 * chi_l, 2 * chi_r);
        for (out_idx, row) in u.iter().enumerate() {
            let s0 = out_idx >> 1;
            let s1 = out_idx & 1;
            let r_off = s0 * chi_l;
            let c_off = s1 * chi_r;
            for (in_idx, &coeff) in row.iter().enumerate() {
                if coeff.norm_sqr() > 0.0 {
                    let src = raw[in_idx];
                    for c in 0..chi_r {
                        for r in 0..chi_l {
                            theta[(r_off + r, c_off + c)] += src[(r, c)] * coeff;
                        }
                    }
                }
            }
        }

        let svd = theta.svd(true, true);
        let u_mat = svd.u.expect("SVD computes U");
        let vt_mat = svd.v_t.expect("SVD computes V^T");
        let svals = &svd.singular_values;

        let mut keep = 0usize;
        for &sv in svals.iter() {
            if sv > 1e-13 && keep < self.max_bond {
                keep += 1;
            }
        }
        keep = keep.max(1);
        for &sv in svals.iter().skip(keep) {
            self.discarded_weight += sv * sv;
        }
        let kept_norm: f64 = svals.iter().take(keep).map(|s| s * s).sum::<f64>().sqrt();
        let inv_norm = if kept_norm > 1e-15 {
            1.0 / kept_norm
        } else {
            1.0
        };

        let mut l0 = DMatrix::<C64>::zeros(chi_l, keep);
        let mut l1 = DMatrix::<C64>::zeros(chi_l, keep);
        let mut r0 = DMatrix::<C64>::zeros(keep, chi_r);
        let mut r1 = DMatrix::<C64>::zeros(keep, chi_r);
        for k in 0..keep {
            let sq = (svals[k] * inv_norm).sqrt();
            for r in 0..chi_l {
                l0[(r, k)] = u_mat[(r, k)] * sq;
                l1[(r, k)] = u_mat[(chi_l + r, k)] * sq;
            }
            for c in 0..chi_r {
                r0[(k, c)] = vt_mat[(k, c)] * sq;
                r1[(k, c)] = vt_mat[(k, chi_r + c)] * sq;
            }
        }
        self.sites[i] = Site {
            chi_l,
            chi_r: keep,
            data: [l0, l1],
        };
        self.sites[i + 1] = Site {
            chi_l: keep,
            chi_r,
            data: [r0, r1],
        };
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
    /// rightmost active physical site (all trailing sites contract to `I`!).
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
        let mut env = DMatrix::from_element(1, 1, C64::new(1.0, 0.0));
        for site_idx in 0..=end {
            let site = &self.sites[site_idx];
            let (px, pz) = p.get(self.s2q[site_idx]);
            let mut next_env = DMatrix::<C64>::zeros(site.chi_r, site.chi_r);
            match (px, pz) {
                (false, false) => {
                    next_env += site.data[0].adjoint() * &env * &site.data[0];
                    next_env += site.data[1].adjoint() * &env * &site.data[1];
                }
                (false, true) => {
                    next_env += site.data[0].adjoint() * &env * &site.data[0];
                    next_env -= site.data[1].adjoint() * &env * &site.data[1];
                }
                (true, false) => {
                    next_env += site.data[0].adjoint() * &env * &site.data[1];
                    next_env += site.data[1].adjoint() * &env * &site.data[0];
                }
                (true, true) => {
                    next_env +=
                        (site.data[0].adjoint() * &env * &site.data[1]) * C64::new(0.0, -1.0);
                    next_env +=
                        (site.data[1].adjoint() * &env * &site.data[0]) * C64::new(0.0, 1.0);
                }
            }
            env = next_env;
        }
        // Remaining sites `end+1..n` are right-canonical, so their right environment is `I`: trace(env)!
        let mut tr = 0.0;
        for k in 0..env.nrows() {
            tr += env[(k, k)].re;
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
    /// (`O(chi)` per site per shot since every right environment is `I`!).
    fn sample_shots_rc(&self, shots: usize, seed: u64) -> BTreeMap<String, usize> {
        let n = self.sites.len();
        let mut rng = Pcg::new(seed);
        let mut counts: BTreeMap<String, usize> = BTreeMap::new();
        let mut logical_bits = vec![b'0'; n];
        for _ in 0..shots {
            let mut left = DMatrix::from_element(1, 1, C64::new(1.0, 0.0));
            for site_idx in 0..n {
                let s = &self.sites[site_idx];
                let v0 = &left * &s.data[0];
                let v1 = &left * &s.data[1];
                let p0 = v0.norm_squared();
                let p1 = v1.norm_squared();
                let tot = p0 + p1;
                let logical_q = self.s2q[site_idx];
                if tot > 0.0 && rng.uniform() * tot < p0 {
                    logical_bits[logical_q] = b'0';
                    left = v0 / C64::new(p0.sqrt().max(1e-15), 0.0);
                } else {
                    logical_bits[logical_q] = b'1';
                    left = v1 / C64::new(p1.sqrt().max(1e-15), 0.0);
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
