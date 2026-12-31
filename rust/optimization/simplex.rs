//! Two-Phase Bounded-Variable Revised Simplex (Dantzig 1955 / Wagner 1958) with
//! basis dimension `m`, sparse-row LU + product-form eta-file updates, and Harris (1973)
//! two-pass stable ratio test.
//! See docs/algorithms/ilp.md and https://github.com/Porismo/Perf-Canon.
use super::ilp::Canonical;

const SIMPLEX_ROW_LIMIT: usize = 512;
const MAX_ETAS: usize = 48;

pub(super) enum LpOutcome {
    Optimal { x: Vec<f64>, prices: Vec<f64> },
    Infeasible { farkas: Vec<f64> },
    Fallback,
}

#[derive(Copy, Clone, PartialEq, Eq)]
pub(super) enum SubLpOutcome {
    Optimal,
    Infeasible,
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
    Fixed,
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
    /// Flat pooled eta-file storage (zero per-pivot heap allocations).
    eta_p: Vec<usize>,
    eta_piv: Vec<f64>,
    eta_ptr: Vec<usize>,
    eta_row: Vec<usize>,
    eta_val: Vec<f64>,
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
            eta_p: Vec::with_capacity(MAX_ETAS),
            eta_piv: Vec::with_capacity(MAX_ETAS),
            eta_ptr: Vec::with_capacity(MAX_ETAS + 1),
            eta_row: Vec::with_capacity(MAX_ETAS * m.min(16)),
            eta_val: Vec::with_capacity(MAX_ETAS * m.min(16)),
            tmp: vec![0.0; m],
        }
    }

    #[inline]
    fn clear_etas(&mut self) {
        self.eta_p.clear();
        self.eta_piv.clear();
        self.eta_ptr.clear();
        self.eta_ptr.push(0);
        self.eta_row.clear();
        self.eta_val.clear();
    }

    #[inline]
    fn eta_len(&self) -> usize {
        self.eta_p.len()
    }

    /// O(m) exact initialization when the starting basis consists purely of slack (`+1`)
    /// and artificial (`-1`) columns, avoiding O(m^3) LU factorization on a diagonal matrix.
    fn set_initial_diagonal(&mut self, rhs_i128: &[i128]) {
        let m = self.m;
        self.l_col.clear();
        self.l_val.clear();
        self.u_col.clear();
        self.u_val.clear();
        self.l_ptr[0] = 0;
        self.u_ptr[0] = 0;
        for i in 0..m {
            self.perm[i] = i;
            self.l_ptr[i + 1] = 0;
            self.u_ptr[i + 1] = 0;
            self.u_diag[i] = if rhs_i128[i] >= 0 { 1.0 } else { -1.0 };
        }
        self.clear_etas();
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
        self.clear_etas();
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
        let n_etas = self.eta_p.len();
        for e in 0..n_etas {
            let ep = self.eta_p[e];
            let t = x[ep] / self.eta_piv[e];
            if t.abs() > 1e-15 {
                let s0 = self.eta_ptr[e];
                let s1 = self.eta_ptr[e + 1];
                for idx in s0..s1 {
                    x[self.eta_row[idx]] -= t * self.eta_val[idx];
                }
            }
            x[ep] = t;
        }
    }

    /// Solve `B^T y = c_b` in `O(nnz(L+U) + nnz(etas))`.
    fn btran(&mut self, c_b: &[f64], y: &mut [f64]) {
        let m = self.m;
        self.tmp[..m].copy_from_slice(&c_b[..m]);
        for e in (0..self.eta_p.len()).rev() {
            let ep = self.eta_p[e];
            let mut s = self.tmp[ep];
            let s0 = self.eta_ptr[e];
            let s1 = self.eta_ptr[e + 1];
            for idx in s0..s1 {
                s -= self.eta_val[idx] * self.tmp[self.eta_row[idx]];
            }
            self.tmp[ep] = s / self.eta_piv[e];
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
        self.eta_p.push(p);
        self.eta_piv.push(d[p]);
        for (r, &v) in d.iter().enumerate() {
            if r != p && v.abs() > 1e-14 {
                self.eta_row.push(r);
                self.eta_val.push(v);
            }
        }
        self.eta_ptr.push(self.eta_row.len());
    }
}

/// Reusable zero-allocation Bounded-Variable Revised Simplex workspace supporting both
/// root LPs and branch-and-bound subproblem LPs with arbitrary fixed binary variables.
pub(super) struct SimplexWorkspace {
    lu: BasisLu,
    rhs_i128: Vec<i128>,
    rhs_eff: Vec<f64>,
    neg_rows: Vec<usize>,
    basis: Vec<usize>,
    status: Vec<VarState>,
    x_b: Vec<f64>,
    c_b: Vec<f64>,
    a_col: Vec<f64>,
    d: Vec<f64>,
    rhs_tmp: Vec<f64>,
}

impl SimplexWorkspace {
    pub(super) fn new(n: usize, m: usize) -> Self {
        Self {
            lu: BasisLu::new(m),
            rhs_i128: vec![0; m],
            rhs_eff: vec![0.0; m],
            neg_rows: Vec::with_capacity(m),
            basis: vec![0; m],
            status: Vec::with_capacity(n + 2 * m),
            x_b: vec![0.0; m],
            c_b: vec![0.0; m],
            a_col: vec![0.0; m],
            d: vec![0.0; m],
            rhs_tmp: vec![0.0; m],
        }
    }

    /// Solve the LP relaxation on `c` restricted by `fixed` (`0`/`1` = fixed, `2` = free in `[0,1]`).
    /// On `Optimal`, writes primal `x_out[..n]` and dual `y_out[..m]`.
    /// On `Infeasible`, writes non-negative Farkas ray into `y_out[..m]`.
    pub(super) fn solve_subproblem(
        &mut self,
        c: &Canonical,
        fixed: Option<&[u8]>,
        x_out: &mut [f64],
        y_out: &mut [f64],
    ) -> SubLpOutcome {
        let n = c.n;
        let m = c.m;
        if m == 0 || m > SIMPLEX_ROW_LIMIT {
            return SubLpOutcome::Fallback;
        }

        for i in 0..m {
            self.rhs_i128[i] = i128::from(c.rhs[i]);
        }
        if let Some(fx) = fixed {
            for (j, &f) in fx.iter().enumerate().take(n) {
                if f == 1 {
                    for (&ri, &a) in c.col_rows(j).iter().zip(c.col_vals(j)) {
                        self.rhs_i128[ri as usize] -= i128::from(a);
                    }
                }
            }
        }

        self.neg_rows.clear();
        for i in 0..m {
            let r = self.rhs_i128[i];
            self.rhs_eff[i] = r as f64;
            if r < 0 {
                self.neg_rows.push(i);
            }
        }
        let k = self.neg_rows.len();
        let total_vars = n + m + k;

        self.status.clear();
        self.status.resize(total_vars, VarState::Lower);
        if let Some(fx) = fixed {
            for (j, &f) in fx.iter().enumerate().take(n) {
                if f < 2 {
                    self.status[j] = VarState::Fixed;
                }
            }
        }

        let mut art_idx = 0usize;
        for i in 0..m {
            if self.rhs_i128[i] >= 0 {
                let s_var = n + i;
                self.basis[i] = s_var;
                self.status[s_var] = VarState::Basic(i);
                self.x_b[i] = self.rhs_eff[i];
            } else {
                let a_var = n + m + art_idx;
                self.basis[i] = a_var;
                self.status[a_var] = VarState::Basic(i);
                self.x_b[i] = -self.rhs_eff[i];
                art_idx += 1;
            }
        }

        self.lu.set_initial_diagonal(&self.rhs_i128);

        y_out[..m].fill(0.0);
        if k > 0 {
            if !self.run_phase(c, 1, total_vars, y_out) {
                return SubLpOutcome::Fallback;
            }
            let art_sum: f64 = self
                .basis
                .iter()
                .enumerate()
                .filter(|&(_, &v)| v >= n + m)
                .map(|(r, _)| self.x_b[r].max(0.0))
                .sum();
            if art_sum > 1e-6 {
                for yi in y_out.iter_mut().take(m) {
                    *yi = yi.max(0.0);
                }
                return SubLpOutcome::Infeasible;
            }
        }

        if !self.run_phase(c, 2, n + m, y_out) {
            return SubLpOutcome::Fallback;
        }

        for j in 0..n {
            x_out[j] = match self.status[j] {
                VarState::Fixed => f64::from(fixed.map_or(0, |fx| fx[j])),
                VarState::Basic(r) => self.x_b[r].clamp(0.0, 1.0),
                VarState::Upper => 1.0,
                VarState::Lower => 0.0,
            };
        }
        for yi in y_out.iter_mut().take(m) {
            *yi = yi.max(0.0);
        }
        SubLpOutcome::Optimal
    }

    fn recompute_xb(&mut self, c: &Canonical) -> bool {
        let n = c.n;
        let m = c.m;
        if !self.lu.factorize(c, &self.basis, &self.neg_rows) {
            return false;
        }
        self.rhs_tmp[..m].copy_from_slice(&self.rhs_eff[..m]);
        for (j, &st) in self.status.iter().enumerate().take(n) {
            if st == VarState::Upper {
                for (&ri, &a) in c.col_rows(j).iter().zip(c.col_vals(j)) {
                    self.rhs_tmp[ri as usize] -= a as f64;
                }
            }
        }
        self.lu.ftran(&self.rhs_tmp, &mut self.x_b);
        true
    }

    fn run_phase(
        &mut self,
        c: &Canonical,
        phase: u8,
        active_vars: usize,
        y_out: &mut [f64],
    ) -> bool {
        let n = c.n;
        let m = c.m;
        let max_iters = (30 * (m + n)).clamp(2000, 30_000);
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
                self.c_b[r] = obj_of(self.basis[r]);
            }
            self.lu.btran(&self.c_b, y_out);

            let mut enter: Option<(usize, f64, f64)> = None;
            for var in 0..active_vars {
                let st = self.status[var];
                if matches!(st, VarState::Basic(_) | VarState::Fixed) {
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
                    -1.0 + y_out[self.neg_rows[var - n - m]]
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
                if self.lu.eta_len() > 24 {
                    if !self.recompute_xb(c) {
                        return false;
                    }
                    for r in 0..m {
                        self.c_b[r] = obj_of(self.basis[r]);
                    }
                    self.lu.btran(&self.c_b, y_out);
                    let still_opt = (0..active_vars).all(|var| {
                        let st = self.status[var];
                        if matches!(st, VarState::Basic(_) | VarState::Fixed) {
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
                            -1.0 + y_out[self.neg_rows[var - n - m]]
                        };
                        match st {
                            VarState::Lower => rc <= 1e-7,
                            VarState::Upper => rc >= -1e-7,
                            VarState::Basic(_) | VarState::Fixed => true,
                        }
                    });
                    if !still_opt {
                        continue;
                    }
                }
                return true;
            };

            self.a_col.fill(0.0);
            if e_var < n {
                for (&ri, &a) in c.col_rows(e_var).iter().zip(c.col_vals(e_var)) {
                    self.a_col[ri as usize] = a as f64;
                }
            } else if e_var < n + m {
                self.a_col[e_var - n] = 1.0;
            } else {
                self.a_col[self.neg_rows[e_var - n - m]] = -1.0;
            }
            self.lu.ftran(&self.a_col, &mut self.d);

            // Harris (1973) two-pass bounded-variable ratio test.
            let enter_ub = upper_of(e_var);
            let mut max_step = enter_ub;
            for r in 0..m {
                let w = dir * self.d[r];
                if w > piv_tol {
                    let ratio = (self.x_b[r].max(0.0) + feas_tol) / w;
                    if ratio < max_step {
                        max_step = ratio;
                    }
                } else if w < -piv_tol {
                    let ub = upper_of(self.basis[r]);
                    if ub.is_finite() {
                        let ratio = ((ub - self.x_b[r]).max(0.0) + feas_tol) / (-w);
                        if ratio < max_step {
                            max_step = ratio;
                        }
                    }
                }
            }

            let mut leave: Option<(usize, VarState, f64, f64)> = None;
            for r in 0..m {
                let w = dir * self.d[r];
                let (cand_state, true_step) = if w > piv_tol {
                    (VarState::Lower, self.x_b[r].max(0.0) / w)
                } else if w < -piv_tol {
                    let ub = upper_of(self.basis[r]);
                    if ub.is_finite() {
                        (VarState::Upper, (ub - self.x_b[r]).max(0.0) / (-w))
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
                                    || ((true_step - bstep).abs() <= 1e-12
                                        && self.basis[r] < self.basis[br])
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

            if enter_ub.is_finite() && leave.is_none_or(|(_, _, step, _)| enter_ub <= step + 1e-12)
            {
                let step = enter_ub;
                for r in 0..m {
                    self.x_b[r] -= step * dir * self.d[r];
                }
                self.status[e_var] = if dir > 0.0 {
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

            let old_basic = self.basis[p];
            let new_val = if dir > 0.0 { step } else { enter_ub - step };
            for r in 0..m {
                self.x_b[r] -= step * dir * self.d[r];
            }
            self.x_b[p] = new_val;
            self.status[old_basic] = exit_state;
            self.status[e_var] = VarState::Basic(p);
            self.basis[p] = e_var;

            if self.lu.eta_len() >= MAX_ETAS || self.d[p].abs() < 1e-6 {
                if !self.recompute_xb(c) {
                    return false;
                }
            } else {
                self.lu.push_eta(p, &self.d);
            }
        }
        false
    }
}

/// Pure-Rust Bounded-Variable Revised Simplex for `max c^T x` s.t. `A x + s = b`,
/// `0 <= x <= 1`, `s >= 0`. Scales cleanly up to `m <= 512, n <= 512`.
pub(super) fn simplex_lp(c: &Canonical) -> LpOutcome {
    if c.m == 0 || c.m > SIMPLEX_ROW_LIMIT {
        return LpOutcome::Fallback;
    }
    let mut ws = SimplexWorkspace::new(c.n, c.m);
    let mut x = vec![0.0; c.n];
    let mut y = vec![0.0; c.m];
    match ws.solve_subproblem(c, None, &mut x, &mut y) {
        SubLpOutcome::Optimal => LpOutcome::Optimal { x, prices: y },
        SubLpOutcome::Infeasible => LpOutcome::Infeasible { farkas: y },
        SubLpOutcome::Fallback => LpOutcome::Fallback,
    }
}
