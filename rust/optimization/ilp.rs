//! Universal 0-1 Integer Linear Programming solver with pure-Rust Bounded-Variable
//! Revised Simplex (Dantzig 1955 / Wagner 1958, eta-file basis updates & Harris 1973
//! two-pass ratio test), Farkas infeasibility certificates, Bradley-Hammer-Wolsey (1974)
//! threshold-polytope coefficient tightening, Crowder-Johnson-Padberg (1983) reduced-cost
//! fixing, and zero-allocation incremental sparse `i128` branch-and-bound.
//! See docs/algorithms/ilp.md and docs/performance-doctrine.md.
use crate::kernels::ilp::{branch_bound, dual_gain, reduced_cost_fix, row_limits, tighten_coeff};
use crate::random::Pcg;
use anyhow::{bail, ensure, Result};
use serde::Deserialize;
use serde_json::{json, Value};
use std::cmp::Reverse;

const MAX_VARS: usize = 512;
const MAX_CONSTRAINTS: usize = 512;
const MAX_COEFF: i64 = 1_000_000_000_000;
const VISITS: usize = 1 << 22;
const SIMPLEX_ROW_LIMIT: usize = 512;
const MAX_ETAS: usize = 48;

#[derive(Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Constraint {
    pub coeffs: Vec<(usize, i64)>,
    pub op: String,
    pub rhs: i64,
}

/// Flat CSR + CSC sparse canonical `A x <= b` (`0 <= x_j <= 1`, maximize `obj^T x`).
#[derive(Clone)]
pub(crate) struct Canonical {
    pub(crate) n: usize,
    pub(crate) m: usize,
    pub(crate) minimize: bool,
    pub(crate) obj: Vec<i64>,
    pub(crate) rhs: Vec<i64>,
    /// Flat CSR rows.
    pub(crate) row_ptr: Vec<usize>,
    pub(crate) row_col: Vec<u32>,
    pub(crate) row_val: Vec<i64>,
    /// Flat CSC columns.
    pub(crate) col_ptr: Vec<usize>,
    pub(crate) col_row: Vec<u32>,
    pub(crate) col_val: Vec<i64>,
}

impl Canonical {
    #[inline]
    fn col_rows(&self, j: usize) -> &[u32] {
        &self.col_row[self.col_ptr[j]..self.col_ptr[j + 1]]
    }

    #[inline]
    fn col_vals(&self, j: usize) -> &[i64] {
        &self.col_val[self.col_ptr[j]..self.col_ptr[j + 1]]
    }

    #[inline]
    fn row_cols(&self, i: usize) -> &[u32] {
        &self.row_col[self.row_ptr[i]..self.row_ptr[i + 1]]
    }

    #[inline]
    fn row_vals(&self, i: usize) -> &[i64] {
        &self.row_val[self.row_ptr[i]..self.row_ptr[i + 1]]
    }
}

pub(crate) fn canonicalize(
    n: usize,
    objective: &[i64],
    constraints: &[Constraint],
    sense: &str,
) -> Result<Canonical> {
    ensure!((1..=MAX_VARS).contains(&n), "invalid variable count");
    ensure!(objective.len() == n, "objective length must equal n");
    ensure!(constraints.len() <= MAX_CONSTRAINTS, "too many constraints");
    let minimize = match sense {
        "max" => false,
        "min" => true,
        _ => bail!("sense must be max or min"),
    };
    let sign = if minimize { -1i64 } else { 1i64 };
    for &c in objective {
        ensure!(c.abs() <= MAX_COEFF, "objective coefficient out of range");
    }
    let obj: Vec<i64> = objective.iter().map(|&c| c * sign).collect();

    let mut row_ptr: Vec<usize> = Vec::with_capacity(constraints.len() * 2 + 1);
    let mut row_col: Vec<u32> = Vec::new();
    let mut row_val: Vec<i64> = Vec::new();
    let mut rhs: Vec<i64> = Vec::with_capacity(constraints.len() * 2);
    let mut col_deg = vec![0usize; n];
    row_ptr.push(0);

    let mut scratch: Vec<(usize, i64)> = Vec::new();
    for con in constraints {
        ensure!(con.rhs.abs() <= MAX_COEFF, "constraint rhs out of range");
        scratch.clear();
        for &(j, a) in &con.coeffs {
            ensure!(j < n && a.abs() <= MAX_COEFF, "invalid constraint entry");
            if a != 0 {
                scratch.push((j, a));
            }
        }
        scratch.sort_unstable_by_key(|&(j, _)| j);
        let mut merged: Vec<(u32, i64)> = Vec::with_capacity(scratch.len());
        let mut k = 0;
        while k < scratch.len() {
            let j = scratch[k].0;
            let mut sum = i128::from(scratch[k].1);
            k += 1;
            while k < scratch.len() && scratch[k].0 == j {
                sum += i128::from(scratch[k].1);
                k += 1;
            }
            ensure!(
                sum.abs() <= i128::from(MAX_COEFF),
                "merged constraint coefficient out of range"
            );
            if sum != 0 {
                merged.push((j as u32, sum as i64));
            }
        }

        let mut push_row = |negate: bool, b: i64| {
            for &(j, a) in &merged {
                row_col.push(j);
                row_val.push(if negate { -a } else { a });
                col_deg[j as usize] += 1;
            }
            row_ptr.push(row_col.len());
            rhs.push(b);
        };
        match con.op.as_str() {
            "<=" => push_row(false, con.rhs),
            ">=" => push_row(true, -con.rhs),
            "==" => {
                push_row(false, con.rhs);
                push_row(true, -con.rhs);
            }
            _ => bail!("constraint op must be <=, >= or =="),
        }
    }

    let m = rhs.len();
    let mut col_ptr = vec![0usize; n + 1];
    for j in 0..n {
        col_ptr[j + 1] = col_ptr[j] + col_deg[j];
    }
    let nnz = col_ptr[n];
    let mut col_row = vec![0u32; nnz];
    let mut col_val = vec![0i64; nnz];
    let mut cur = col_ptr[..n].to_vec();
    for i in 0..m {
        for (&j, &a) in row_col[row_ptr[i]..row_ptr[i + 1]]
            .iter()
            .zip(&row_val[row_ptr[i]..row_ptr[i + 1]])
        {
            let ju = j as usize;
            let pos = cur[ju];
            col_row[pos] = i as u32;
            col_val[pos] = a;
            cur[ju] += 1;
        }
    }

    Ok(Canonical {
        n,
        m,
        minimize,
        obj,
        rhs,
        row_ptr,
        row_col,
        row_val,
        col_ptr,
        col_row,
        col_val,
    })
}

pub(crate) fn evaluate_raw(objective: &[i64], x: &[u8]) -> i128 {
    objective
        .iter()
        .zip(x)
        .map(|(&c, &b)| i128::from(c) * i128::from(b))
        .sum()
}

pub(crate) fn is_feasible(c: &Canonical, x: &[u8]) -> bool {
    for i in 0..c.m {
        let lhs: i128 = c
            .row_cols(i)
            .iter()
            .zip(c.row_vals(i))
            .map(|(&j, &a)| i128::from(a) * i128::from(x[j as usize]))
            .sum();
        if lhs > i128::from(c.rhs[i]) {
            return false;
        }
    }
    true
}

/// Choose the largest dyadic precision `shift` in `[0, 30]` such that every price scales
/// below `2^51`, making `p_json = p_int / 2^shift` bit-for-bit exact in `f64` and `i128` safe.
fn snap_prices(raw: &[f64]) -> (u32, Vec<i128>, Vec<f64>) {
    let max_p = raw
        .iter()
        .copied()
        .filter(|p| p.is_finite() && *p > 0.0)
        .fold(0.0f64, f64::max);
    let mut shift = 30u32;
    let limit = (1u64 << 51) as f64;
    while shift > 0 && max_p * ((1u64 << shift) as f64) > limit {
        shift -= 1;
    }
    let scale = (1u64 << shift) as f64;
    let mut ints = Vec::with_capacity(raw.len());
    let mut clean = Vec::with_capacity(raw.len());
    for &p in raw {
        let clamped = if p.is_finite() && p > 0.0 {
            p.min(limit / scale)
        } else {
            0.0
        };
        let q = (clamped * scale).round() as i128;
        ints.push(q);
        clean.push(q as f64 / scale);
    }
    (shift, ints, clean)
}

fn exact_dual_eval(
    c: &Canonical,
    shift: u32,
    prices: &[i128],
    obj_zero: bool,
) -> (i128, Vec<i128>, i128) {
    let p_dot_b: i128 = prices
        .iter()
        .zip(&c.rhs)
        .map(|(&p, &b)| p * i128::from(b))
        .sum();
    let gains: Vec<i128> = (0..c.n)
        .map(|j| {
            let obj = if obj_zero {
                0
            } else {
                i128::from(c.obj[j]) << shift
            };
            dual_gain(obj, prices, c.col_rows(j), c.col_vals(j))
        })
        .collect();
    let free = vec![2u8; c.n];
    let bound = branch_bound(p_dot_b, &gains, &free);
    (p_dot_b, gains, bound)
}

enum LpOutcome {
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
fn simplex_lp(c: &Canonical) -> LpOutcome {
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

/// Subgradient Lagrangian dual optimizer fallback with hoisted `p[i] = y[i] / scale_row[i]`.
fn subgradient_dual(c: &Canonical, reach: Option<f64>, obj_zero: bool) -> Vec<f64> {
    let m = c.m;
    if m == 0 {
        return vec![];
    }
    let inv_scale: Vec<f64> = (0..m)
        .map(|i| {
            let norm: f64 = c.row_vals(i).iter().map(|&a| (a as f64).abs()).sum();
            1.0 / norm.max((c.rhs[i] as f64).abs()).max(1.0)
        })
        .collect();
    let mut y = vec![0.0f64; m];
    let mut p_buf = vec![0.0f64; m];
    let mut best_y = y.clone();
    let mut best_val = f64::INFINITY;
    let total_nz = c.row_col.len().max(1);
    let max_iters = (3000).min(10_000_000 / total_nz).max(100);
    let mut slope = vec![0.0f64; m];
    let mut step = 1.5;
    let mut stale = 0usize;

    for iter in 0..max_iters {
        let mut bound = 0.0;
        for i in 0..m {
            let p = y[i] * inv_scale[i];
            p_buf[i] = p;
            bound += p * c.rhs[i] as f64;
            slope[i] = c.rhs[i] as f64 * inv_scale[i];
        }
        for j in 0..c.n {
            let mut g = if obj_zero { 0.0 } else { c.obj[j] as f64 };
            let rows = c.col_rows(j);
            let vals = c.col_vals(j);
            for (&ri, &a) in rows.iter().zip(vals) {
                g -= p_buf[ri as usize] * a as f64;
            }
            if g > 0.0 {
                bound += g;
                for (&ri, &a) in rows.iter().zip(vals) {
                    let i = ri as usize;
                    slope[i] -= a as f64 * inv_scale[i];
                }
            }
        }
        if bound < best_val - 1e-12 * (1.0 + best_val.abs()) {
            best_val = bound;
            best_y.clone_from(&y);
            stale = 0;
        } else {
            stale += 1;
        }
        if obj_zero && bound < -1e-5 {
            break;
        }
        let norm2: f64 = slope.iter().map(|s| s * s).sum();
        if norm2 == 0.0 || step < 1e-7 {
            break;
        }
        if let Some(r) = reach {
            if best_val < r + 0.99 {
                break;
            }
        }
        if stale == 20 {
            step *= 0.65;
            stale = 0;
            y.clone_from(&best_y);
            continue;
        }
        let target = if obj_zero {
            -1.0
        } else {
            reach.unwrap_or_else(|| best_val - 1.0 / ((iter + 1) as f64).sqrt())
        };
        let gap = (bound - target).max(1e-6);
        let alpha = step * gap / norm2;
        for i in 0..m {
            y[i] = (y[i] - alpha * slope[i]).max(0.0);
        }
        if obj_zero {
            let l1: f64 = y.iter().sum();
            if l1 > 100.0 {
                for v in &mut y {
                    *v *= 100.0 / l1;
                }
            }
        }
    }
    best_y
        .iter()
        .zip(&inv_scale)
        .map(|(&yi, &inv)| yi * inv)
        .collect()
}

/// Search for a feasible binary incumbent via LP rounding, greedy repair, and local search,
/// exiting immediately if an incumbent matches `dual_floor` (zero-gap optimality).
fn find_incumbent(
    c: &Canonical,
    lp_x: Option<&[f64]>,
    gains: &[i128],
    dual_floor: i128,
    seed: u64,
) -> Option<Vec<u8>> {
    let n = c.n;
    let m = c.m;
    let mut best: Option<(i128, Vec<u8>)> = None;
    let mut rng = Pcg::new(seed);
    let mut lhs = vec![0i128; m];

    let mut try_repair = |mut x: Vec<u8>| -> bool {
        for (i, slot) in lhs.iter_mut().enumerate().take(m) {
            *slot = c
                .row_cols(i)
                .iter()
                .zip(c.row_vals(i))
                .map(|(&j, &a)| i128::from(a) * i128::from(x[j as usize]))
                .sum();
        }
        let mut viol: i128 = lhs
            .iter()
            .zip(&c.rhs)
            .map(|(&l, &b)| (l - i128::from(b)).max(0))
            .sum();
        for _ in 0..(4 * n).max(32) {
            if viol == 0 {
                break;
            }
            let mut best_move: Option<(i128, i128, usize)> = None;
            for j in 0..n {
                let delta_x = if x[j] == 0 { 1i128 } else { -1i128 };
                let mut dv = 0i128;
                for (&ri, &a) in c.col_rows(j).iter().zip(c.col_vals(j)) {
                    let i = ri as usize;
                    let b = i128::from(c.rhs[i]);
                    let old_v = (lhs[i] - b).max(0);
                    let new_v = (lhs[i] + delta_x * i128::from(a) - b).max(0);
                    dv += new_v - old_v;
                }
                if dv < 0 {
                    let dobj = delta_x * i128::from(c.obj[j]);
                    let better = match best_move {
                        None => true,
                        Some((bdv, bdo, _)) => dv < bdv || (dv == bdv && dobj > bdo),
                    };
                    if better {
                        best_move = Some((dv, dobj, j));
                    }
                }
            }
            let Some((dv, _, j)) = best_move else {
                break;
            };
            let delta_x = if x[j] == 0 { 1i128 } else { -1i128 };
            x[j] ^= 1;
            for (&ri, &a) in c.col_rows(j).iter().zip(c.col_vals(j)) {
                lhs[ri as usize] += delta_x * i128::from(a);
            }
            viol += dv;
        }
        if viol == 0 {
            loop {
                let mut improved = false;
                for j in 0..n {
                    let delta_x = if x[j] == 0 { 1i128 } else { -1i128 };
                    let dobj = delta_x * i128::from(c.obj[j]);
                    if dobj <= 0 {
                        continue;
                    }
                    let ok = c.col_rows(j).iter().zip(c.col_vals(j)).all(|(&ri, &a)| {
                        lhs[ri as usize] + delta_x * i128::from(a) <= i128::from(c.rhs[ri as usize])
                    });
                    if ok {
                        x[j] ^= 1;
                        for (&ri, &a) in c.col_rows(j).iter().zip(c.col_vals(j)) {
                            lhs[ri as usize] += delta_x * i128::from(a);
                        }
                        improved = true;
                    }
                }
                if !improved {
                    break;
                }
            }
            let val = evaluate_raw(&c.obj, &x);
            if best.as_ref().is_none_or(|&(bv, _)| val > bv) {
                best = Some((val, x));
            }
            if val >= dual_floor {
                return true;
            }
        }
        false
    };

    if let Some(lx) = lp_x {
        for thresh in [0.5, 0.25, 0.75, 0.1, 0.9] {
            if try_repair(lx.iter().map(|&v| u8::from(v >= thresh)).collect()) {
                return best.map(|(_, x)| x);
            }
        }
    }
    if try_repair((0..n).map(|j| u8::from(gains[j] > 0)).collect())
        || try_repair((0..n).map(|j| u8::from(c.obj[j] > 0)).collect())
        || try_repair(vec![0; n])
        || try_repair(vec![1; n])
    {
        return best.map(|(_, x)| x);
    }
    if let Some(lx) = lp_x {
        for _ in 0..24 {
            if try_repair(lx.iter().map(|&v| u8::from(rng.uniform() < v)).collect()) {
                break;
            }
        }
    } else {
        for _ in 0..24 {
            if try_repair((0..n).map(|_| u8::from(rng.uniform() < 0.5)).collect()) {
                break;
            }
        }
    }
    best.map(|(_, x)| x)
}

/// Tightened working CSR + CSC for `BranchSearch`, built by applying Bradley-Hammer-Wolsey
/// (1974) exact threshold-polytope coefficient reduction to every row until quiescence.
struct TightRows {
    m: usize,
    rhs: Vec<i128>,
    row_ptr: Vec<usize>,
    row_col: Vec<u32>,
    row_val: Vec<i128>,
    col_ptr: Vec<usize>,
    col_row: Vec<u32>,
    col_val: Vec<i128>,
}

impl TightRows {
    fn from_canonical(c: &Canonical) -> Self {
        let mut rhs = Vec::with_capacity(c.m);
        let mut row_ptr = Vec::with_capacity(c.m + 1);
        let mut row_col = Vec::with_capacity(c.row_col.len());
        let mut row_val = Vec::with_capacity(c.row_val.len());
        let mut col_deg = vec![0usize; c.n];
        row_ptr.push(0);

        let mut coeffs_buf: Vec<(u32, i128)> = Vec::new();
        for i in 0..c.m {
            coeffs_buf.clear();
            let mut r = i128::from(c.rhs[i]);
            let mut max_lhs = 0i128;
            for (&j, &a) in c.row_cols(i).iter().zip(c.row_vals(i)) {
                let a128 = i128::from(a);
                if a128 > 0 {
                    max_lhs += a128;
                }
                coeffs_buf.push((j, a128));
            }
            // Drop trivially satisfied rows (max_lhs <= rhs) from propagation work.
            if max_lhs <= r {
                continue;
            }
            // Fixed-point Bradley-Hammer-Wolsey coefficient reduction via Kani-verified kernel.
            for _pass in 0..4 {
                let mut changed = false;
                for &mut (_, ref mut a) in &mut coeffs_buf {
                    let old_a = *a;
                    let (na, nr) = tighten_coeff(old_a, max_lhs, r);
                    if na != old_a || nr != r {
                        if old_a > 0 {
                            max_lhs -= old_a - na;
                        }
                        *a = na;
                        r = nr;
                        changed = true;
                    }
                }
                if !changed || max_lhs <= r {
                    break;
                }
            }
            for &(j, a) in &coeffs_buf {
                if a != 0 {
                    row_col.push(j);
                    row_val.push(a);
                    col_deg[j as usize] += 1;
                }
            }
            row_ptr.push(row_col.len());
            rhs.push(r);
        }

        let m = rhs.len();
        let mut col_ptr = vec![0usize; c.n + 1];
        for j in 0..c.n {
            col_ptr[j + 1] = col_ptr[j] + col_deg[j];
        }
        let nnz = col_ptr[c.n];
        let mut col_row = vec![0u32; nnz];
        let mut col_val = vec![0i128; nnz];
        let mut cur = col_ptr[..c.n].to_vec();
        for i in 0..m {
            for (&j, &a) in row_col[row_ptr[i]..row_ptr[i + 1]]
                .iter()
                .zip(&row_val[row_ptr[i]..row_ptr[i + 1]])
            {
                let ju = j as usize;
                let pos = cur[ju];
                col_row[pos] = i as u32;
                col_val[pos] = a;
                cur[ju] += 1;
            }
        }
        Self {
            m,
            rhs,
            row_ptr,
            row_col,
            row_val,
            col_ptr,
            col_row,
            col_val,
        }
    }
}

/// Zero-allocation incremental sparse branch-and-bound:
/// - Incremental `min_lhs[i]` + dirty-row queue (`O(deg)` per fix instead of `O(m*n)`)
/// - `O(1)` incremental Lagrangian `cur_bound`
/// - Crowder-Johnson-Padberg (1983) reduced-cost fixing with early break on sorted `order`
/// - Single reusable `trail` with `undo_to(mark)` (zero per-node heap allocations).
struct BranchSearch<'a> {
    c: &'a Canonical,
    tight: TightRows,
    shift: u32,
    gains: &'a [i128],
    order: Vec<usize>,
    fixed: Vec<u8>,
    min_lhs: Vec<i128>,
    cur_bound: i128,
    trail: Vec<usize>,
    dirty: Vec<usize>,
    in_dirty: Vec<bool>,
    incumbent: Option<(i128, Vec<u8>)>,
    visits: usize,
}

impl<'a> BranchSearch<'a> {
    fn new(
        c: &'a Canonical,
        shift: u32,
        p_dot_b: i128,
        gains: &'a [i128],
        order: Vec<usize>,
        incumbent: Option<(i128, Vec<u8>)>,
    ) -> Self {
        let tight = TightRows::from_canonical(c);
        let m = tight.m;
        let mut min_lhs = vec![0i128; m];
        for i in 0..m {
            let s = tight.row_ptr[i];
            let e = tight.row_ptr[i + 1];
            let mut lo = 0i128;
            for &a in &tight.row_val[s..e] {
                if a < 0 {
                    lo += a;
                }
            }
            min_lhs[i] = lo;
        }
        let fixed = vec![2u8; c.n];
        let cur_bound = branch_bound(p_dot_b, gains, &fixed);
        Self {
            c,
            tight,
            shift,
            gains,
            order,
            fixed,
            min_lhs,
            cur_bound,
            trail: Vec::with_capacity(c.n),
            dirty: Vec::with_capacity(m),
            in_dirty: vec![false; m],
            incumbent,
            visits: 0,
        }
    }

    /// Assign free variable `j` to `val` (`0` or `1`), updating `cur_bound` and `min_lhs`
    /// incrementally in `O(deg(j))`. Returns `false` immediately on row infeasibility.
    #[inline]
    fn fix_var(&mut self, j: usize, val: u8) -> bool {
        debug_assert_eq!(self.fixed[j], 2);
        self.fixed[j] = val;
        self.trail.push(j);
        let g = self.gains[j];
        if val == 0 {
            if g > 0 {
                self.cur_bound -= g;
            }
        } else if g < 0 {
            self.cur_bound += g;
        }
        let s = self.tight.col_ptr[j];
        let e = self.tight.col_ptr[j + 1];
        let mut ok = true;
        for k in s..e {
            let i = self.tight.col_row[k] as usize;
            let a = self.tight.col_val[k];
            let delta = if val == 1 && a > 0 {
                a
            } else if val == 0 && a < 0 {
                -a
            } else {
                0
            };
            if delta != 0 {
                self.min_lhs[i] += delta;
                if self.min_lhs[i] > self.tight.rhs[i] {
                    ok = false;
                }
                if !self.in_dirty[i] {
                    self.in_dirty[i] = true;
                    self.dirty.push(i);
                }
            }
        }
        ok
    }

    #[inline]
    fn clear_dirty(&mut self) {
        for &i in &self.dirty {
            self.in_dirty[i] = false;
        }
        self.dirty.clear();
    }

    fn undo_to(&mut self, mark: usize) {
        while self.trail.len() > mark {
            let j = self.trail.pop().unwrap();
            let val = self.fixed[j];
            self.fixed[j] = 2;
            let g = self.gains[j];
            if val == 0 {
                if g > 0 {
                    self.cur_bound += g;
                }
            } else if g < 0 {
                self.cur_bound -= g;
            }
            let s = self.tight.col_ptr[j];
            let e = self.tight.col_ptr[j + 1];
            for k in s..e {
                let i = self.tight.col_row[k] as usize;
                let a = self.tight.col_val[k];
                if val == 1 && a > 0 {
                    self.min_lhs[i] -= a;
                } else if val == 0 && a < 0 {
                    self.min_lhs[i] += a;
                }
            }
        }
    }

    /// Propagate dirty rows + Crowder-Johnson-Padberg reduced-cost fixing to fixed point.
    fn propagate(&mut self, start_depth: usize) -> bool {
        let mut head = 0usize;
        loop {
            while head < self.dirty.len() {
                let i = self.dirty[head];
                head += 1;
                self.in_dirty[i] = false;
                let rhs = self.tight.rhs[i];
                let lo = self.min_lhs[i];
                if lo > rhs {
                    for &r in &self.dirty[head..] {
                        self.in_dirty[r] = false;
                    }
                    self.dirty.clear();
                    return false;
                }
                let slack = rhs - lo;
                let s = self.tight.row_ptr[i];
                let e = self.tight.row_ptr[i + 1];
                for k in s..e {
                    let j = self.tight.row_col[k] as usize;
                    if self.fixed[j] == 2 {
                        let a = self.tight.row_val[k];
                        if a.abs() > slack {
                            let forced = u8::from(a < 0);
                            if !self.fix_var(j, forced) {
                                for &r in &self.dirty[head..] {
                                    self.in_dirty[r] = false;
                                }
                                self.dirty.clear();
                                return false;
                            }
                        }
                    }
                }
            }
            self.dirty.clear();
            head = 0;

            // Crowder-Johnson-Padberg reduced-cost fixing (order is sorted by |gains[j]| desc!).
            let Some((best_val, _)) = self.incumbent else {
                return true;
            };
            let target = (best_val + 1) << self.shift;
            if self.cur_bound < target {
                return false;
            }
            let gap = self.cur_bound - target;
            let mut fixed_any = false;
            for idx in start_depth..self.order.len() {
                let j = self.order[idx];
                let g = self.gains[j];
                if g.abs() <= gap {
                    break;
                }
                if self.fixed[j] == 2 {
                    let forced = reduced_cost_fix(self.cur_bound, g, target);
                    if forced < 2 {
                        if !self.fix_var(j, forced) {
                            self.clear_dirty();
                            return false;
                        }
                        if self.cur_bound < target {
                            self.clear_dirty();
                            return false;
                        }
                        fixed_any = true;
                    }
                }
            }
            if !fixed_any {
                return true;
            }
        }
    }

    fn seed_all_rows_dirty(&mut self) -> bool {
        for i in 0..self.tight.m {
            if self.min_lhs[i] > self.tight.rhs[i] {
                return false;
            }
            if !self.in_dirty[i] {
                self.in_dirty[i] = true;
                self.dirty.push(i);
            }
        }
        true
    }

    fn dfs(&mut self, depth: usize) -> bool {
        self.visits += 1;
        if self.visits > VISITS {
            return false;
        }
        if let Some((best_val, _)) = self.incumbent {
            if self.cur_bound < (best_val + 1) << self.shift {
                return true;
            }
        }
        let mut next = depth;
        while next < self.order.len() && self.fixed[self.order[next]] != 2 {
            next += 1;
        }
        if next == self.order.len() {
            if is_feasible(self.c, &self.fixed) {
                let val = evaluate_raw(&self.c.obj, &self.fixed);
                if self.incumbent.as_ref().is_none_or(|&(bv, _)| val > bv) {
                    self.incumbent = Some((val, self.fixed.clone()));
                }
            }
            return true;
        }
        let var = self.order[next];
        let pref = u8::from(self.gains[var] > 0);
        for val in [pref, 1 - pref] {
            let mark = self.trail.len();
            let ok = self.fix_var(var, val) && self.propagate(next + 1);
            if !ok {
                self.clear_dirty();
            }
            let done = if ok { self.dfs(next + 1) } else { true };
            self.undo_to(mark);
            if !done {
                return false;
            }
        }
        true
    }
}

/// Quick root check using the Kani-verified `row_limits` kernel to catch trivially infeasible
/// rows before Simplex even starts.
fn has_trivial_infeasible_row(c: &Canonical) -> bool {
    let free = vec![2u8; c.n];
    for i in 0..c.m {
        let vals = c.row_vals(i);
        let (lo, _) = row_limits(vals, &free[..vals.len()]);
        if lo > i128::from(c.rhs[i]) {
            return true;
        }
    }
    false
}

pub fn solve(
    n: usize,
    objective: &[i64],
    constraints: &[Constraint],
    sense: &str,
    seed: u64,
) -> Result<Value> {
    let c = canonicalize(n, objective, constraints, sense)?;
    let m = c.m;

    // 1. Solve LP relaxation via Bounded-Variable Revised Simplex (up to m=512, n=512).
    let (lp_x, raw_prices, farkas_candidate) = if has_trivial_infeasible_row(&c) {
        // Construct exact unit-vector Farkas certificate for the violated row in O(m)!
        let free = vec![2u8; c.n];
        let mut farkas = vec![0.0; m];
        for i in 0..m {
            let vals = c.row_vals(i);
            let (lo, _) = row_limits(vals, &free[..vals.len()]);
            if lo > i128::from(c.rhs[i]) {
                farkas[i] = 1.0;
                break;
            }
        }
        (None, vec![0.0; m], Some(farkas))
    } else {
        match simplex_lp(&c) {
            LpOutcome::Infeasible { farkas } => (None, vec![0.0; m], Some(farkas)),
            LpOutcome::Optimal { x, prices } => (Some(x), prices, None),
            LpOutcome::Fallback => {
                let prices = subgradient_dual(&c, None, false);
                (None, prices, None)
            }
        }
    };

    // 2. Verify any Farkas infeasibility candidate in exact i128 arithmetic.
    if let Some(farkas_raw) = farkas_candidate {
        let (f_shift, f_ints, f_clean) = snap_prices(&farkas_raw);
        let (_, _, f_bound) = exact_dual_eval(&c, f_shift, &f_ints, true);
        if f_bound < 0 {
            return Ok(json!({
                "sense": sense,
                "status": "infeasible",
                "best": null,
                "bound": null,
                "answer": null,
                "proof": {"farkas": f_clean},
            }));
        }
    }

    // 3. Snap LP duals and find a feasible primal incumbent.
    let (mut shift, p_ints, mut p_clean) = snap_prices(&raw_prices);
    let (mut p_dot_b, mut gains, mut dual_scaled) = exact_dual_eval(&c, shift, &p_ints, false);
    let mut dual_floor_canon = dual_scaled.div_euclid(1i128 << shift);

    let mut incumbent = find_incumbent(&c, lp_x.as_deref(), &gains, dual_floor_canon, seed);

    // If LP wasn't solved via simplex, refine duals with reach = incumbent (or search Farkas).
    if lp_x.is_none() && m > 0 {
        if incumbent.is_none() {
            let f_raw = subgradient_dual(&c, None, true);
            let (f_shift, f_ints, f_clean) = snap_prices(&f_raw);
            let (_, _, f_bound) = exact_dual_eval(&c, f_shift, &f_ints, true);
            if f_bound < 0 {
                return Ok(json!({
                    "sense": sense,
                    "status": "infeasible",
                    "best": null,
                    "bound": null,
                    "answer": null,
                    "proof": {"farkas": f_clean},
                }));
            }
        }
        let reach = incumbent.as_ref().map(|x| evaluate_raw(&c.obj, x) as f64);
        let refined = subgradient_dual(&c, reach, false);
        let (r_shift, r_ints, r_clean) = snap_prices(&refined);
        let (r_pb, r_gains, r_bound) = exact_dual_eval(&c, r_shift, &r_ints, false);
        let new_floor = r_bound.div_euclid(1i128 << r_shift);
        if new_floor < dual_floor_canon {
            shift = r_shift;
            p_clean = r_clean;
            p_dot_b = r_pb;
            gains = r_gains;
            dual_scaled = r_bound;
            dual_floor_canon = new_floor;
            if let Some(x2) =
                find_incumbent(&c, None, &gains, dual_floor_canon, seed.wrapping_add(1))
            {
                let v2 = evaluate_raw(&c.obj, &x2);
                if incumbent
                    .as_ref()
                    .is_none_or(|x1| v2 > evaluate_raw(&c.obj, x1))
                {
                    incumbent = Some(x2);
                }
            }
        }
    }

    // Zero-node LP optimality certificate when incumbent matches floor of LP dual bound!
    let _ = dual_scaled;
    if let Some(ref x) = incumbent {
        let best_canon = evaluate_raw(&c.obj, x);
        if best_canon == dual_floor_canon {
            let best_raw = evaluate_raw(objective, x);
            return Ok(json!({
                "sense": sense,
                "status": "optimal",
                "best": best_raw,
                "bound": best_raw,
                "answer": x,
                "proof": {"bound_prices": p_clean},
            }));
        }
    }

    // 4. Zero-allocation incremental sparse i128 branch-and-bound.
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by_key(|&j| Reverse((gains[j].abs(), c.col_rows(j).len())));
    let mut search = BranchSearch::new(
        &c,
        shift,
        p_dot_b,
        &gains,
        order,
        incumbent.map(|x| (evaluate_raw(&c.obj, &x), x)),
    );
    let root_ok = search.seed_all_rows_dirty() && search.propagate(0);
    let complete = if root_ok { search.dfs(0) } else { true };

    let bound_raw = if c.minimize {
        -dual_floor_canon
    } else {
        dual_floor_canon
    };

    if complete {
        match search.incumbent {
            Some((_, x)) => {
                let best_raw = evaluate_raw(objective, &x);
                Ok(json!({
                    "sense": sense,
                    "status": "optimal",
                    "best": best_raw,
                    "bound": best_raw,
                    "answer": x,
                    "proof": {"prices": p_clean},
                }))
            }
            None => Ok(json!({
                "sense": sense,
                "status": "infeasible",
                "best": null,
                "bound": null,
                "answer": null,
                "proof": {"prices": p_clean},
            })),
        }
    } else {
        match search.incumbent {
            Some((_, x)) => {
                let best_raw = evaluate_raw(objective, &x);
                Ok(json!({
                    "sense": sense,
                    "status": "feasible",
                    "best": best_raw,
                    "bound": bound_raw,
                    "answer": x,
                    "proof": {"bound_prices": p_clean},
                }))
            }
            None => Ok(json!({
                "sense": sense,
                "status": "unknown",
                "best": null,
                "bound": bound_raw,
                "answer": null,
                "proof": {"bound_prices": p_clean},
            })),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ilp_signed_equalities_and_min() {
        let constraints = vec![
            Constraint {
                coeffs: vec![(0, 1), (1, 1), (2, 1), (3, 1)],
                op: "==".into(),
                rhs: 2,
            },
            Constraint {
                coeffs: vec![(0, 1), (1, -1)],
                op: "<=".into(),
                rhs: 0,
            },
            Constraint {
                coeffs: vec![(2, 1), (3, 1)],
                op: ">=".into(),
                rhs: 1,
            },
        ];
        let out = solve(4, &[3, -2, 5, 1], &constraints, "min", 0).unwrap();
        assert_eq!(out["status"], "optimal");
        assert_eq!(out["best"], -1);
        assert_eq!(out["bound"], -1);
        assert_eq!(out["answer"], json!([0, 1, 0, 1]));
    }

    #[test]
    fn ilp_farkas_infeasible() {
        let constraints = vec![
            Constraint {
                coeffs: vec![(0, 1), (1, 1)],
                op: ">=".into(),
                rhs: 2,
            },
            Constraint {
                coeffs: vec![(0, 1), (1, 1)],
                op: "<=".into(),
                rhs: 1,
            },
        ];
        let out = solve(2, &[1, 1], &constraints, "max", 0).unwrap();
        assert_eq!(out["status"], "infeasible");
        assert!(out["proof"]["farkas"].is_array());
    }

    #[test]
    fn ilp_large_bounded_variable_simplex() {
        // n=240, m=48 (exceeds old SIMPLEX_LIMIT=180!): solved directly by Bounded-Variable Revised Simplex!
        let n = 240;
        let obj: Vec<i64> = (0..n).map(|i| 5 + ((i * 17) % 31) as i64).collect();
        let mut constraints = Vec::new();
        for g in 0..48 {
            let coeffs: Vec<(usize, i64)> = (0..5).map(|k| (g * 5 + k, 1)).collect();
            constraints.push(Constraint {
                coeffs,
                op: "<=".into(),
                rhs: 2,
            });
        }
        let out = solve(n, &obj, &constraints, "max", 0).unwrap();
        assert_eq!(out["status"], "optimal");
        assert_eq!(out["best"], out["bound"]);
        assert!(out["proof"]["bound_prices"].is_array());
    }

    #[test]
    fn ilp_integer_infeasible_lp_feasible() {
        let constraints = vec![Constraint {
            coeffs: vec![(0, 2)],
            op: "==".into(),
            rhs: 1,
        }];
        let out = solve(1, &[5], &constraints, "max", 0).unwrap();
        assert_eq!(out["status"], "infeasible");
        assert!(out["proof"]["prices"].is_array());
    }
}
