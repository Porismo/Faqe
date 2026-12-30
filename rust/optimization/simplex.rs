//! Two-Phase Bounded-Variable Revised Simplex (Dantzig 1955 / Wagner 1958) with
//! basis dimension `m`, sparse-row LU + product-form eta-file updates, and Harris (1973)
//! two-pass stable ratio test.
//! See docs/algorithms/ilp.md and docs/performance-doctrine.md.
use super::ilp::Canonical;

const SIMPLEX_ROW_LIMIT: usize = 512;
const MAX_ETAS: usize = 48;

pub(super) enum LpOutcome {
    Optimal { x: Vec<f64>, prices: Vec<f64> },
    Infeasible { farkas: Vec<f64> },
    Fallback,
}

// =========== BOUNDED-VARIABLE REVISED SIMPLEX (DANTZIG 1955 / WAGNER 1958) ===========
// Basis size is `m` (NOT `m + n`), with implicit `0 <= x_j <= 1` bound-flip pivots,
// partial-pivoting LU + sparse product-form eta-file updates (Forrest-Tomlin / Bartels-Golub
// lineage), and Harris (1973) two-pass stable ratio test.

#[derive(Copy, Clone, PartialEq, Eq)]
enum VarState {
    Basic(usize),
    Lower,
    Upper,
}

struct Eta {
    p: usize,
    piv: f64,
    col: Vec<(usize, f64)>,
}

struct BasisLu {
    m: usize,
    /// Packed `L` (strictly lower, unit diagonal) and `U` (upper) in row-major `m x m`.
    lu: Vec<f64>,
    /// Row permutation applied before factorization: `P B = L U`.
    perm: Vec<usize>,
    /// Sparse nonzero row lists for `O(nnz(L+U))` FTRAN and BTRAN.
    l_ptr: Vec<usize>,
    l_col: Vec<u32>,
    l_val: Vec<f64>,
    u_ptr: Vec<usize>,
    u_col: Vec<u32>,
    u_val: Vec<f64>,
    u_diag: Vec<f64>,
    etas: Vec<Eta>,
    tmp: Vec<f64>,
}

impl BasisLu {
    fn new(m: usize) -> Self {
        Self {
            m,
            lu: vec![0.0; m * m],
            perm: (0..m).collect(),
            l_ptr: vec![0; m + 1],
            l_col: Vec::new(),
            l_val: Vec::new(),
            u_ptr: vec![0; m + 1],
            u_col: Vec::new(),
            u_val: Vec::new(),
            u_diag: vec![1.0; m],
            etas: Vec::with_capacity(MAX_ETAS),
            tmp: vec![0.0; m],
        }
    }

    fn factorize(&mut self, c: &Canonical, basis: &[usize], art_row: &[usize]) -> bool {
        let m = self.m;
        self.lu.fill(0.0);
        for (col_pos, &var) in basis.iter().enumerate() {
            if var < c.n {
                for (&ri, &a) in c.col_rows(var).iter().zip(c.col_vals(var)) {
                    self.lu[ri as usize * m + col_pos] = a as f64;
                }
            } else if var < c.n + m {
                let row = var - c.n;
                self.lu[row * m + col_pos] = 1.0;
            } else {
                let row = art_row[var - c.n - m];
                self.lu[row * m + col_pos] = -1.0;
            }
        }
        for (i, slot) in self.perm.iter_mut().enumerate().take(m) {
            *slot = i;
        }
        for k in 0..m {
            let mut piv_row = k;
            let mut piv_abs = self.lu[k * m + k].abs();
            for r in (k + 1)..m {
                let v = self.lu[r * m + k].abs();
                if v > piv_abs {
                    piv_abs = v;
                    piv_row = r;
                }
            }
            if piv_abs < 1e-12 {
                return false;
            }
            if piv_row != k {
                self.perm.swap(k, piv_row);
                for col in 0..m {
                    self.lu.swap(k * m + col, piv_row * m + col);
                }
            }
            let inv_piv = 1.0 / self.lu[k * m + k];
            for r in (k + 1)..m {
                let mult = self.lu[r * m + k] * inv_piv;
                if mult.abs() <= 1e-15 {
                    self.lu[r * m + k] = 0.0;
                    continue;
                }
                self.lu[r * m + k] = mult;
                let k_off = k * m;
                let r_off = r * m;
                for col in (k + 1)..m {
                    self.lu[r_off + col] -= mult * self.lu[k_off + col];
                }
            }
        }
        // Extract sparse CSR lists for L and strictly-upper U so FTRAN/BTRAN are O(nnz).
        self.l_col.clear();
        self.l_val.clear();
        self.u_col.clear();
        self.u_val.clear();
        self.l_ptr[0] = 0;
        self.u_ptr[0] = 0;
        for i in 0..m {
            let off = i * m;
            for k in 0..i {
                let v = self.lu[off + k];
                if v != 0.0 {
                    self.l_col.push(k as u32);
                    self.l_val.push(v);
                }
            }
            self.l_ptr[i + 1] = self.l_col.len();
            self.u_diag[i] = 1.0 / self.lu[off + i];
            for k in (i + 1)..m {
                let v = self.lu[off + k];
                if v.abs() > 1e-15 {
                    self.u_col.push(k as u32);
                    self.u_val.push(v);
                }
            }
            self.u_ptr[i + 1] = self.u_col.len();
        }
        self.etas.clear();
        true
    }

    /// Solve `B x = rhs` in `O(nnz(L+U) + nnz(etas))`.
    fn ftran(&mut self, rhs: &[f64], x: &mut [f64]) {
        let m = self.m;
        for i in 0..m {
            x[i] = rhs[self.perm[i]];
        }
        for i in 1..m {
            let s0 = self.l_ptr[i];
            let s1 = self.l_ptr[i + 1];
            if s0 < s1 {
                let mut s = x[i];
                for p in s0..s1 {
                    s -= self.l_val[p] * x[self.l_col[p] as usize];
                }
                x[i] = s;
            }
        }
        for i in (0..m).rev() {
            let s0 = self.u_ptr[i];
            let s1 = self.u_ptr[i + 1];
            let mut s = x[i];
            for p in s0..s1 {
                s -= self.u_val[p] * x[self.u_col[p] as usize];
            }
            x[i] = s * self.u_diag[i];
        }
        for eta in &self.etas {
            let t = x[eta.p] / eta.piv;
            if t.abs() > 1e-15 {
                for &(r, v) in &eta.col {
                    x[r] -= t * v;
                }
            }
            x[eta.p] = t;
        }
    }

    /// Solve `B^T y = c_b` in `O(nnz(L+U) + nnz(etas))`.
    fn btran(&mut self, c_b: &[f64], y: &mut [f64]) {
        let m = self.m;
        self.tmp[..m].copy_from_slice(&c_b[..m]);
        for eta in self.etas.iter().rev() {
            let mut s = self.tmp[eta.p];
            for &(r, v) in &eta.col {
                s -= v * self.tmp[r];
            }
            self.tmp[eta.p] = s / eta.piv;
        }
        for i in 0..m {
            let w_i = self.tmp[i] * self.u_diag[i];
            self.tmp[i] = w_i;
            if w_i.abs() > 1e-15 {
                let s0 = self.u_ptr[i];
                let s1 = self.u_ptr[i + 1];
                for p in s0..s1 {
                    self.tmp[self.u_col[p] as usize] -= self.u_val[p] * w_i;
                }
            }
        }
        for i in (0..m).rev() {
            let z_i = self.tmp[i];
            if z_i.abs() > 1e-15 {
                let s0 = self.l_ptr[i];
                let s1 = self.l_ptr[i + 1];
                for p in s0..s1 {
                    self.tmp[self.l_col[p] as usize] -= self.l_val[p] * z_i;
                }
            }
        }
        for i in 0..m {
            y[self.perm[i]] = self.tmp[i];
        }
    }

    fn push_eta(&mut self, p: usize, d: &[f64]) {
        let piv = d[p];
        let mut col = Vec::new();
        for (r, &v) in d.iter().enumerate() {
            if r != p && v.abs() > 1e-14 {
                col.push((r, v));
            }
        }
        self.etas.push(Eta { p, piv, col });
    }
}

/// Pure-Rust Bounded-Variable Revised Simplex for `max c^T x` s.t. `A x + s = b`,
/// `0 <= x <= 1`, `s >= 0`. Scales cleanly up to `m <= 512, n <= 512`.
pub(super) fn simplex_lp(c: &Canonical) -> LpOutcome {
    let n = c.n;
    let m = c.m;
    if m == 0 || m > SIMPLEX_ROW_LIMIT {
        return LpOutcome::Fallback;
    }

    let neg_rows: Vec<usize> = (0..m).filter(|&i| c.rhs[i] < 0).collect();
    let k = neg_rows.len();
    let total_vars = n + m + k;

    let mut basis = vec![0usize; m];
    let mut status = vec![VarState::Lower; total_vars];
    let mut x_b = vec![0.0f64; m];
    let mut art_idx = 0usize;
    for i in 0..m {
        if c.rhs[i] >= 0 {
            let s_var = n + i;
            basis[i] = s_var;
            status[s_var] = VarState::Basic(i);
            x_b[i] = c.rhs[i] as f64;
        } else {
            let a_var = n + m + art_idx;
            basis[i] = a_var;
            status[a_var] = VarState::Basic(i);
            x_b[i] = -(c.rhs[i] as f64);
            art_idx += 1;
        }
    }

    let mut lu = BasisLu::new(m);
    if !lu.factorize(c, &basis, &neg_rows) {
        return LpOutcome::Fallback;
    }

    let recompute_xb =
        |lu: &mut BasisLu, basis: &[usize], status: &[VarState], x_b: &mut [f64]| -> bool {
            if !lu.factorize(c, basis, &neg_rows) {
                return false;
            }
            let mut rhs = vec![0.0f64; m];
            for i in 0..m {
                rhs[i] = c.rhs[i] as f64;
            }
            for (j, &st) in status.iter().enumerate().take(n) {
                if st == VarState::Upper {
                    for (&ri, &a) in c.col_rows(j).iter().zip(c.col_vals(j)) {
                        rhs[ri as usize] -= a as f64;
                    }
                }
            }
            lu.ftran(&rhs, x_b);
            true
        };

    let run_phase = |phase: u8,
                     lu: &mut BasisLu,
                     basis: &mut [usize],
                     status: &mut [VarState],
                     x_b: &mut [f64],
                     y_out: &mut [f64]|
     -> bool {
        let active_vars = if phase == 1 { total_vars } else { n + m };
        let max_iters = (30 * (m + n)).clamp(2000, 30_000);
        let mut c_b = vec![0.0f64; m];
        let mut a_col = vec![0.0f64; m];
        let mut d = vec![0.0f64; m];
        let mut bland = false;
        let mut stalled = 0usize;
        let rc_tol = 1e-8;
        let piv_tol = 1e-8;
        let feas_tol = 1e-9;

        let obj_of = |var: usize| -> f64 {
            if phase == 1 {
                if var >= n + m {
                    -1.0
                } else {
                    0.0
                }
            } else if var < n {
                c.obj[var] as f64
            } else {
                0.0
            }
        };
        let upper_of = |var: usize| -> f64 {
            if var < n {
                1.0
            } else if phase == 2 && var >= n + m {
                0.0
            } else {
                f64::INFINITY
            }
        };

        for iter in 0..max_iters {
            if iter > 6 * (m + n) {
                bland = true;
            }
            for r in 0..m {
                c_b[r] = obj_of(basis[r]);
            }
            lu.btran(&c_b, y_out);

            // Pricing: find entering nonbasic variable and direction (+1 from Lower, -1 from Upper).
            let mut enter: Option<(usize, f64, f64)> = None; // (var, dir, score)
            for var in 0..active_vars {
                let st = status[var];
                if matches!(st, VarState::Basic(_)) {
                    continue;
                }
                let rc = if var < n {
                    let mut dot = 0.0;
                    for (&ri, &a) in c.col_rows(var).iter().zip(c.col_vals(var)) {
                        dot += y_out[ri as usize] * (a as f64);
                    }
                    obj_of(var) - dot
                } else if var < n + m {
                    -y_out[var - n]
                } else {
                    -1.0 + y_out[neg_rows[var - n - m]]
                };
                let (dir, gain) = match st {
                    VarState::Lower if rc > rc_tol => (1.0, rc),
                    VarState::Upper if rc < -rc_tol => (-1.0, -rc),
                    _ => continue,
                };
                if bland {
                    enter = Some((var, dir, gain));
                    break;
                }
                if enter.is_none_or(|(_, _, best)| gain > best) {
                    enter = Some((var, dir, gain));
                }
            }

            let Some((e_var, dir, _)) = enter else {
                // Verify optimality on clean refactorization if etas accumulated.
                if !lu.etas.is_empty() {
                    if !recompute_xb(lu, basis, status, x_b) {
                        return false;
                    }
                    for r in 0..m {
                        c_b[r] = obj_of(basis[r]);
                    }
                    lu.btran(&c_b, y_out);
                    // Re-check if any reduced cost violates tolerance after clean refactorization.
                    let still_opt = (0..active_vars).all(|var| {
                        let st = status[var];
                        if matches!(st, VarState::Basic(_)) {
                            return true;
                        }
                        let rc = if var < n {
                            let mut dot = 0.0;
                            for (&ri, &a) in c.col_rows(var).iter().zip(c.col_vals(var)) {
                                dot += y_out[ri as usize] * (a as f64);
                            }
                            obj_of(var) - dot
                        } else if var < n + m {
                            -y_out[var - n]
                        } else {
                            -1.0 + y_out[neg_rows[var - n - m]]
                        };
                        match st {
                            VarState::Lower => rc <= 1e-7,
                            VarState::Upper => rc >= -1e-7,
                            VarState::Basic(_) => true,
                        }
                    });
                    if !still_opt {
                        continue;
                    }
                }
                return true;
            };

            // FTRAN: d = B^{-1} A_{e_var}, effective movement w = dir * d.
            a_col.fill(0.0);
            if e_var < n {
                for (&ri, &a) in c.col_rows(e_var).iter().zip(c.col_vals(e_var)) {
                    a_col[ri as usize] = a as f64;
                }
            } else if e_var < n + m {
                a_col[e_var - n] = 1.0;
            } else {
                a_col[neg_rows[e_var - n - m]] = -1.0;
            }
            lu.ftran(&a_col, &mut d);

            // Harris (1973) two-pass bounded-variable ratio test.
            let enter_ub = upper_of(e_var);
            let mut max_step = enter_ub;
            for r in 0..m {
                let w = dir * d[r];
                if w > piv_tol {
                    let ratio = (x_b[r].max(0.0) + feas_tol) / w;
                    if ratio < max_step {
                        max_step = ratio;
                    }
                } else if w < -piv_tol {
                    let ub = upper_of(basis[r]);
                    if ub.is_finite() {
                        let ratio = ((ub - x_b[r]).max(0.0) + feas_tol) / (-w);
                        if ratio < max_step {
                            max_step = ratio;
                        }
                    }
                }
            }

            // Pass 2: pick leaving row within `max_step` having largest pivot (or lowest index under Bland).
            let mut leave: Option<(usize, VarState, f64, f64)> = None; // (row, exit_state, true_step, |w|)
            for r in 0..m {
                let w = dir * d[r];
                let (cand_state, true_step) = if w > piv_tol {
                    (VarState::Lower, x_b[r].max(0.0) / w)
                } else if w < -piv_tol {
                    let ub = upper_of(basis[r]);
                    if ub.is_finite() {
                        (VarState::Upper, (ub - x_b[r]).max(0.0) / (-w))
                    } else {
                        continue;
                    }
                } else {
                    continue;
                };
                if true_step <= max_step + 1e-12 {
                    let better = match leave {
                        None => true,
                        Some((br, _, bstep, babs)) => {
                            if bland {
                                true_step < bstep - 1e-12
                                    || ((true_step - bstep).abs() <= 1e-12 && basis[r] < basis[br])
                            } else {
                                w.abs() > babs
                            }
                        }
                    };
                    if better {
                        leave = Some((r, cand_state, true_step, w.abs()));
                    }
                }
            }

            // Bound flip on entering structural variable (zero basis change!).
            if enter_ub.is_finite() && leave.is_none_or(|(_, _, step, _)| enter_ub <= step + 1e-12)
            {
                let step = enter_ub;
                for r in 0..m {
                    x_b[r] -= step * dir * d[r];
                }
                status[e_var] = if dir > 0.0 {
                    VarState::Upper
                } else {
                    VarState::Lower
                };
                stalled = 0;
                continue;
            }

            let Some((p, exit_state, step, _)) = leave else {
                return false;
            };
            if step <= 1e-12 {
                stalled += 1;
                if stalled >= 40 {
                    bland = true;
                }
            } else {
                stalled = 0;
            }

            let old_basic = basis[p];
            let new_val = if dir > 0.0 { step } else { enter_ub - step };
            for r in 0..m {
                x_b[r] -= step * dir * d[r];
            }
            x_b[p] = new_val;
            status[old_basic] = exit_state;
            status[e_var] = VarState::Basic(p);
            basis[p] = e_var;

            if lu.etas.len() >= MAX_ETAS || d[p].abs() < 1e-6 {
                if !recompute_xb(lu, basis, status, x_b) {
                    return false;
                }
            } else {
                lu.push_eta(p, &d);
            }
        }
        false
    };

    let mut y = vec![0.0f64; m];
    if k > 0 {
        if !run_phase(1, &mut lu, &mut basis, &mut status, &mut x_b, &mut y) {
            return LpOutcome::Fallback;
        }
        let art_sum: f64 = basis
            .iter()
            .enumerate()
            .filter(|&(_, &v)| v >= n + m)
            .map(|(r, _)| x_b[r].max(0.0))
            .sum();
        if art_sum > 1e-6 {
            let farkas: Vec<f64> = y.iter().map(|&yi| yi.max(0.0)).collect();
            return LpOutcome::Infeasible { farkas };
        }
    }

    if !run_phase(2, &mut lu, &mut basis, &mut status, &mut x_b, &mut y) {
        return LpOutcome::Fallback;
    }

    let mut x = vec![0.0f64; n];
    for (j, &st) in status.iter().enumerate().take(n) {
        match st {
            VarState::Basic(r) => x[j] = x_b[r].clamp(0.0, 1.0),
            VarState::Upper => x[j] = 1.0,
            VarState::Lower => x[j] = 0.0,
        }
    }
    let prices: Vec<f64> = y.iter().map(|&yi| yi.max(0.0)).collect();
    LpOutcome::Optimal { x, prices }
}
