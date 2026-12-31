//! Sparse O(nnz(ERI)) signed Heat-Bath lookup tables, incremental (n-1)-mask
//! excitation-indexed SoA CSR Selected CI (HCI), and candidate generator.
//! See docs/algorithms/chemistry.md and https://github.com/Porismo/Perf-Canon.
use super::davidson::{davidson_solve, DavidsonOpts};
use super::general::{Det, FxHashMap, Hamiltonian};
use crate::kernels::chemistry::{double_phase, single_phase};
use nalgebra::DMatrix;

// ===== SPARSE O(nnz(ERI)) SIGNED HEAT-BATH TABLES (WHITTEN / HOLMES) =====

/// Precomputed Heat-Bath double-excitation lookup tables storing **signed** couplings `g`,
/// sorted by decreasing `|g|`, built in `O(nnz(ERI))` from recorded nonzero integrals.
pub(super) struct HeatBathTables {
    /// For ordered `(i, j)` with `i < j`: `(a, b, signed g)` with `a < b`, sorted by `|g|` desc.
    same: Vec<Vec<(u8, u8, f64)>>,
    /// For `(i, j)`: `(a, b, signed g)` sorted by `|g|` desc.
    opp: Vec<Vec<(u8, u8, f64)>>,
    /// Sparse list of target orbitals `a != i` with any nonzero 1-body or diagonal-coupled 2-body
    /// single-excitation integral to `i` (eliminates O(norb) zero-coupling scans!).
    single_adj: Vec<Vec<u8>>,
    norb: usize,
}

impl HeatBathTables {
    pub(super) fn build(ham: &Hamiltonian) -> Self {
        let n = ham.norb;
        let mut opp: Vec<Vec<(u8, u8, f64)>> = vec![Vec::new(); n * n];
        let mut same: Vec<Vec<(u8, u8, f64)>> = vec![Vec::new(); n * n];
        let mut single_mask = vec![0u64; n];
        for (i, slot) in single_mask.iter_mut().enumerate().take(n) {
            for a in 0..n {
                if a != i && ham.h(a, i).abs() > 1e-13 {
                    *slot |= 1u64 << a;
                }
            }
        }

        // Scatter all 8 chemist-notation symmetry images of each nonzero ERI `(p, q | r, s)`
        // into `opp[i*n + j]` for `(a, i | b, j)` with `a != i` and `b != j`, and mark single
        // excitation targets `(a, i | r, r)` or `(a, r | r, i)`.
        for &(p, q, r, s) in &ham.nonzero_keys {
            let val = ham.v(p as usize, q as usize, r as usize, s as usize);
            if val.abs() <= 1e-13 {
                continue;
            }
            let keep_double = val.abs() > 1e-10;
            let imgs = [
                (p, q, r, s),
                (q, p, r, s),
                (p, q, s, r),
                (q, p, s, r),
                (r, s, p, q),
                (s, r, p, q),
                (r, s, q, p),
                (s, r, q, p),
            ];
            for &(a, i, b, j) in &imgs {
                if keep_double && a != i && b != j {
                    opp[i as usize * n + j as usize].push((a, b, val));
                }
                if a != i && b == j {
                    single_mask[i as usize] |= 1u64 << a;
                }
                if a != j && i == b {
                    single_mask[j as usize] |= 1u64 << a;
                }
            }
        }
        let mut single_adj: Vec<Vec<u8>> = vec![Vec::new(); n];
        for i in 0..n {
            let mut m = single_mask[i] & !(1u64 << i);
            while m != 0 {
                let a = m.trailing_zeros() as u8;
                single_adj[i].push(a);
                m &= m - 1;
            }
        }

        // Deduplicate & sort `opp`, then construct `same[i*n + j]` (i < j) from active `(a, b)`
        // pairs appearing in `opp[i*n + j]` or `opp[j*n + i]`.
        for list in &mut opp {
            if list.is_empty() {
                continue;
            }
            list.sort_unstable_by(|x, y| x.0.cmp(&y.0).then_with(|| x.1.cmp(&y.1)));
            list.dedup_by(|x, y| x.0 == y.0 && x.1 == y.1);
            list.sort_unstable_by(|x, y| y.2.abs().total_cmp(&x.2.abs()));
        }

        let mut cand_pairs: Vec<(u8, u8)> = Vec::new();
        for i in 0..n {
            for j in (i + 1)..n {
                cand_pairs.clear();
                for &(a, b, _) in &opp[i * n + j] {
                    if a != j as u8 && b != i as u8 && a != b {
                        cand_pairs.push(if a < b { (a, b) } else { (b, a) });
                    }
                }
                for &(a, b, _) in &opp[j * n + i] {
                    if a != i as u8 && b != j as u8 && a != b {
                        cand_pairs.push(if a < b { (a, b) } else { (b, a) });
                    }
                }
                if cand_pairs.is_empty() {
                    continue;
                }
                cand_pairs.sort_unstable();
                cand_pairs.dedup();
                let mut s_list = Vec::with_capacity(cand_pairs.len());
                for &(a, b) in &cand_pairs {
                    let g =
                        ham.v(a as usize, i, b as usize, j) - ham.v(a as usize, j, b as usize, i);
                    if g.abs() > 1e-10 {
                        s_list.push((a, b, g));
                    }
                }
                s_list.sort_unstable_by(|x, y| y.2.abs().total_cmp(&x.2.abs()));
                same[i * n + j] = s_list;
            }
        }
        Self {
            same,
            opp,
            single_adj,
            norb: n,
        }
    }
}

// ===== INCREMENTAL (n-1)-MASK EXCITATION-INDEXED SoA CSR FOR HCI =====

pub(super) struct HciMatrix {
    pub(super) dets: Vec<Det>,
    diag: Vec<f64>,
    /// Per-row SoA sparse storage (flattened into contiguous CSR for matvec).
    row_col: Vec<Vec<u32>>,
    row_val: Vec<Vec<f64>>,
    /// Exact Slater-Condon coupling indices (eliminates O(N_det^2) all-pairs scans!):
    by_alpha: FxHashMap<u64, Vec<u32>>,
    by_beta: FxHashMap<u64, Vec<u32>>,
    alpha_n1: FxHashMap<u64, Vec<u32>>,
    seen: Vec<u32>,
    stamp: u32,
}

impl HciMatrix {
    pub(super) fn new(ham: &Hamiltonian, hf_det: Det) -> Self {
        let mut mat = Self {
            dets: Vec::new(),
            diag: Vec::new(),
            row_col: Vec::new(),
            row_val: Vec::new(),
            by_alpha: FxHashMap::default(),
            by_beta: FxHashMap::default(),
            alpha_n1: FxHashMap::default(),
            seen: Vec::new(),
            stamp: 0,
        };
        mat.push_dets(ham, &[hf_det]);
        mat
    }

    pub(super) fn push_dets(&mut self, ham: &Hamiltonian, added: &[Det]) {
        let old_len = self.dets.len();
        let new_len = old_len + added.len();
        self.dets.reserve(added.len());
        self.diag.reserve(added.len());
        self.row_col.resize_with(new_len, Vec::new);
        self.row_val.resize_with(new_len, Vec::new);
        self.seen.resize(new_len, 0);

        let mut cands: Vec<u32> = Vec::new();
        for &dj in added {
            let j = self.dets.len();
            let d_val = ham.diag(dj);
            self.dets.push(dj);
            self.diag.push(d_val);
            self.row_col[j].push(j as u32);
            self.row_val[j].push(d_val);

            self.stamp = self.stamp.wrapping_add(1);
            if self.stamp == 0 {
                self.seen.fill(0);
                self.stamp = 1;
            }
            let st = self.stamp;
            cands.clear();

            // 1. Same alpha (da == 0, db in {1, 2})
            if let Some(bucket) = self.by_alpha.get(&dj.alpha) {
                for &i in bucket {
                    if self.seen[i as usize] != st {
                        self.seen[i as usize] = st;
                        cands.push(i);
                    }
                }
            }
            // 2. Same beta (da in {1, 2}, db == 0)
            if let Some(bucket) = self.by_beta.get(&dj.beta) {
                for &i in bucket {
                    if self.seen[i as usize] != st {
                        self.seen[i as usize] = st;
                        cands.push(i);
                    }
                }
            }
            // 3. Shared (n_alpha - 1) mask (covers all da == 1, db in {0, 1})
            let mut bits = dj.alpha;
            while bits != 0 {
                let b = bits.trailing_zeros();
                bits &= bits - 1;
                let sub = dj.alpha ^ (1u64 << b);
                if let Some(bucket) = self.alpha_n1.get(&sub) {
                    for &i in bucket {
                        if self.seen[i as usize] != st {
                            self.seen[i as usize] = st;
                            cands.push(i);
                        }
                    }
                }
            }

            for &i_u in &cands {
                let i = i_u as usize;
                let di = self.dets[i];
                let diff = (di.alpha ^ dj.alpha).count_ones() + (di.beta ^ dj.beta).count_ones();
                if diff <= 4 {
                    let h = ham.element(di, dj);
                    if h.abs() > 1e-13 {
                        self.row_col[i].push(j as u32);
                        self.row_val[i].push(h);
                        self.row_col[j].push(i_u);
                        self.row_val[j].push(h);
                    }
                }
            }

            // Register `j` into buckets for subsequent determinants.
            self.by_alpha.entry(dj.alpha).or_default().push(j as u32);
            self.by_beta.entry(dj.beta).or_default().push(j as u32);
            let mut bits = dj.alpha;
            while bits != 0 {
                let b = bits.trailing_zeros();
                bits &= bits - 1;
                let sub = dj.alpha ^ (1u64 << b);
                self.alpha_n1.entry(sub).or_default().push(j as u32);
            }
        }
    }

    pub(super) fn solve(&self, warm_start: Option<&[f64]>) -> (f64, Vec<f64>, bool) {
        let m = self.dets.len();
        if m == 1 {
            return (self.diag[0], vec![1.0], true);
        }
        if m <= 64 {
            let mut mat = DMatrix::zeros(m, m);
            for i in 0..m {
                for (&c, &v) in self.row_col[i].iter().zip(&self.row_val[i]) {
                    mat[(i, c as usize)] = v;
                }
            }
            let eig = mat.symmetric_eigen();
            let (k, e) = eig.eigenvalues.argmin();
            let v: Vec<f64> = (0..m).map(|i| eig.eigenvectors[(i, k)]).collect();
            return (e, v, true);
        }

        // Flatten into contiguous SoA CSR (12 bytes/nnz, zero struct padding, L1/L2 linear scan).
        let nnz: usize = self.row_col.iter().map(Vec::len).sum();
        let mut ptr = Vec::with_capacity(m + 1);
        let mut col = Vec::with_capacity(nnz);
        let mut val = Vec::with_capacity(nnz);
        ptr.push(0);
        for i in 0..m {
            col.extend_from_slice(&self.row_col[i]);
            val.extend_from_slice(&self.row_val[i]);
            ptr.push(col.len());
        }

        davidson_solve(
            m,
            &self.diag,
            warm_start,
            DavidsonOpts::default(),
            |x, out| {
                for i in 0..m {
                    let s = ptr[i];
                    let e = ptr[i + 1];
                    let mut acc = 0.0;
                    for p in s..e {
                        acc += val[p] * x[col[p] as usize];
                    }
                    out[i] = acc;
                }
            },
        )
    }
}

/// Generate significant connected determinants using **signed** Heat-Bath tables
/// (zero redundant `ham.element()` calls on double excitations!).
pub(super) fn generate_connected(
    ham: &Hamiltonian,
    tables: &HeatBathTables,
    det: Det,
    weight: f64,
    eps: f64,
    mut emit: impl FnMut(Det, f64),
) {
    let n = tables.norb;
    let abs_w = weight.abs();
    if abs_w < 1e-12 {
        return;
    }

    let mut occ_a = [0usize; 64];
    let mut na = 0;
    let mut a_bits = det.alpha;
    while a_bits != 0 {
        occ_a[na] = a_bits.trailing_zeros() as usize;
        na += 1;
        a_bits &= a_bits - 1;
    }
    let mut occ_b = [0usize; 64];
    let mut nb = 0;
    let mut b_bits = det.beta;
    while b_bits != 0 {
        occ_b[nb] = b_bits.trailing_zeros() as usize;
        nb += 1;
        b_bits &= b_bits - 1;
    }

    // Singles (alpha & beta) via sparse active single-excitation targets!
    for &i in &occ_a[..na] {
        for &a_u8 in &tables.single_adj[i] {
            let a = a_u8 as usize;
            if (det.alpha >> a) & 1 == 0 {
                let h = ham.single_alpha(det, i, a);
                if (h * abs_w).abs() >= eps {
                    let cand = Det {
                        alpha: (det.alpha ^ (1u64 << i)) | (1u64 << a),
                        beta: det.beta,
                    };
                    emit(cand, h * weight);
                }
            }
        }
    }
    for &i in &occ_b[..nb] {
        for &a_u8 in &tables.single_adj[i] {
            let a = a_u8 as usize;
            if (det.beta >> a) & 1 == 0 {
                let h = ham.single_beta(det, i, a);
                if (h * abs_w).abs() >= eps {
                    let cand = Det {
                        alpha: det.alpha,
                        beta: (det.beta ^ (1u64 << i)) | (1u64 << a),
                    };
                    emit(cand, h * weight);
                }
            }
        }
    }

    // Same-spin alpha-alpha doubles: signed `g` straight from HeatBathTables!
    for x in 0..na {
        let i = occ_a[x];
        for &j in &occ_a[(x + 1)..na] {
            for &(a, b, g) in &tables.same[i * n + j] {
                if g.abs() * abs_w < eps {
                    break;
                }
                let (au, bu) = (a as usize, b as usize);
                if ((det.alpha >> au) & 1) == 0 && ((det.alpha >> bu) & 1) == 0 {
                    let ph = double_phase(det.alpha, i as u32, j as u32, a as u32, b as u32) as f64;
                    let cand = Det {
                        alpha: (det.alpha ^ (1u64 << i) ^ (1u64 << j))
                            | (1u64 << au)
                            | (1u64 << bu),
                        beta: det.beta,
                    };
                    emit(cand, (ph * g) * weight);
                }
            }
        }
    }
    // Same-spin beta-beta doubles.
    for x in 0..nb {
        let i = occ_b[x];
        for &j in &occ_b[(x + 1)..nb] {
            for &(a, b, g) in &tables.same[i * n + j] {
                if g.abs() * abs_w < eps {
                    break;
                }
                let (au, bu) = (a as usize, b as usize);
                if ((det.beta >> au) & 1) == 0 && ((det.beta >> bu) & 1) == 0 {
                    let ph = double_phase(det.beta, i as u32, j as u32, a as u32, b as u32) as f64;
                    let cand = Det {
                        alpha: det.alpha,
                        beta: (det.beta ^ (1u64 << i) ^ (1u64 << j)) | (1u64 << au) | (1u64 << bu),
                    };
                    emit(cand, (ph * g) * weight);
                }
            }
        }
    }
    // Opposite-spin alpha-beta doubles.
    for &i in &occ_a[..na] {
        for &j in &occ_b[..nb] {
            for &(a, b, g) in &tables.opp[i * n + j] {
                if g.abs() * abs_w < eps {
                    break;
                }
                let (au, bu) = (a as usize, b as usize);
                if ((det.alpha >> au) & 1) == 0 && ((det.beta >> bu) & 1) == 0 {
                    let ph = (single_phase(det.alpha, i as u32, a as u32)
                        * single_phase(det.beta, j as u32, b as u32))
                        as f64;
                    let cand = Det {
                        alpha: (det.alpha ^ (1u64 << i)) | (1u64 << au),
                        beta: (det.beta ^ (1u64 << j)) | (1u64 << bu),
                    };
                    emit(cand, (ph * g) * weight);
                }
            }
        }
    }
}
